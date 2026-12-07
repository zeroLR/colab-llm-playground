"""MCP App server for monitoring and controlling Google Colab runtimes."""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

APP_URI = "ui://colab-monitor/app.html"
PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HTML_PATH = PLUGIN_ROOT / "ui" / "dist" / "app.html"

PANE_META = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Colab Monitor"},
            {"type": "global", "title": "Colab Monitor"},
        ]
    },
}
APP_ONLY_META = {"ui": {"visibility": ["app"]}}

mcp = MCPServer("colab-monitor")
_colab_lock = threading.Lock()


def _fresh_state():
    """Return a fresh colab_cli State object reading current disk + keyring."""
    from colab_cli.common import State

    return State()


def _build_colab_url(colab_domain: str, endpoint: str) -> str:
    """Build the browser URL that attaches the Colab web UI to an existing VM.

    Mirrors ``colab url`` (colab_cli/commands/utility.py): only the server
    endpoint is required, so it also works for orphaned assignments.
    """
    from urllib.parse import quote

    host = (colab_domain or "https://colab.research.google.com").rstrip("/")
    backend_path = f"/tun/m/{endpoint}"
    return (
        f"{host}/notebooks/empty.ipynb"
        f"?dbu={quote(backend_path, safe='')}"
        f"#datalabBackendUrl={host}{backend_path}"
    )


def _build_ssh_command(st: Any, name: str) -> str:
    """Build the ``colab ssh`` command for a locally tracked session.

    Keeps a non-default global ``--auth`` flag (e.g. ``adc`` on headless
    hosts), matching how colab_cli re-invokes itself as a ProxyCommand.
    """
    import shlex

    from colab_cli.auth import AuthProvider

    parts = ["colab"]
    provider = getattr(st, "auth_provider", AuthProvider.OAUTH2)
    if provider is not AuthProvider.OAUTH2:
        parts.append(f"--auth={provider.value}")
    parts += ["ssh", "-s", shlex.quote(name)]
    return " ".join(parts)


def _fetch_snapshot_sync(
    action_message: str | None = None,
    action_type: str = "info",
) -> dict[str, Any]:
    """Query Google Colab backend for live balance, burn rate, and sessions."""
    from colab_cli.client import TUN_ENDPOINT, shape_display_label

    # Redirect stdout so colab_cli's typer.echo never pollutes MCP stdio JSON-RPC.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        st = _fresh_state()
        client = st.client

        # 1. Fetch compute-unit balance, rate, and eligible GPUs/TPUs
        balance = 0.0
        rate = 0.0
        assignments_count = 0
        eligible_gpus: list[str] = []
        ineligible_gpus: list[str] = []
        eligible_tpus: list[str] = []
        usage_error: str | None = None

        try:
            url = urljoin(client.colab_domain, f"{TUN_ENDPOINT}/ccu-info")
            raw_ccu = client._issue_request(url, schema=dict) or {}
            balance = float(raw_ccu.get("currentBalance", 0.0))
            rate = float(raw_ccu.get("consumptionRateHourly", 0.0))
            assignments_count = int(raw_ccu.get("assignmentsCount", 0))
            eligible_gpus = list(raw_ccu.get("eligibleGpus", []))
            ineligible_gpus = list(raw_ccu.get("ineligibleGpus", []))
            eligible_tpus = list(raw_ccu.get("eligibleTpus", []))
        except Exception:
            try:
                info = client.get_consumption_user_info()
                balance = float(info.paid_compute_units_balance)
                rate = float(info.consumption_rate_hourly)
                assignments_count = int(info.assignments_count)
            except Exception as exc:
                usage_error = str(exc)

        # 2. Fetch live server assignments and sync with local sessions.json
        local_sessions, assignments = st.sync_sessions()
        by_endpoint = {s.endpoint: s for s in local_sessions.values()}

        sessions_list: list[dict[str, Any]] = []
        for a in assignments:
            local = by_endpoint.get(a.endpoint)
            accel_val = (
                a.accelerator.value
                if hasattr(a.accelerator, "value")
                else str(a.accelerator)
            )
            hardware = "CPU" if accel_val == "NONE" else accel_val
            variant_name = (
                a.variant.name if hasattr(a.variant, "name") else str(a.variant)
            )
            shape_raw = (
                a.machine_shape.name
                if hasattr(a.machine_shape, "name")
                else str(a.machine_shape)
            )
            shape_label = shape_display_label(shape_raw)

            status_str = "ORPHAN"
            last_exec_str = None
            name = None
            is_orphan = local is None
            if local is not None:
                name = local.name
                status_str = f"BUSY ({local.running})" if local.running else "IDLE"
                if local.last_execution:
                    exec_file, exec_cell, exec_time = local.last_execution
                    basename = os.path.basename(exec_file) if exec_file else ""
                    last_exec_str = f"{basename} @ {exec_time}" if basename else str(exec_time)

            sessions_list.append(
                {
                    "name": name or "?",
                    "target": name or a.endpoint,
                    "endpoint": a.endpoint,
                    "hardware": hardware,
                    "variant": variant_name,
                    "shape": shape_label,
                    "status": status_str,
                    "is_orphan": is_orphan,
                    "last_execution": last_exec_str,
                    "colab_url": _build_colab_url(client.colab_domain, a.endpoint),
                    "ssh_command": _build_ssh_command(st, name) if name else None,
                }
            )

        estimated_hours_left = (balance / rate) if rate > 0 else None

        return {
            "balance": round(balance, 2),
            "usage_rate_hourly": round(rate, 2),
            "assignments_count": max(assignments_count, len(sessions_list)),
            "estimated_hours_left": (
                round(estimated_hours_left, 1)
                if estimated_hours_left is not None
                else None
            ),
            "eligible_gpus": eligible_gpus,
            "ineligible_gpus": ineligible_gpus,
            "eligible_tpus": eligible_tpus,
            "sessions": sessions_list,
            "usage_error": usage_error,
            "action_message": action_message,
            "action_type": action_type,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }


def _stop_session_sync(target: str) -> dict[str, Any]:
    """Terminate a single Colab session by local name or server endpoint."""
    from colab_cli.runtime import ColabRuntime

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        st = _fresh_state()
        local = st.store.get(target)
        if local is not None:
            try:
                ColabRuntime(
                    local.url, local.token, kernel_id=local.kernel_id
                ).stop(shutdown_kernel=True)
            except Exception:
                pass
            st.client.unassign(local.endpoint)
            st.store.remove(local.name)
            st.history.log_event(
                local.name, "session_terminated", {"reason": "monitor_dashboard"}
            )
            msg = f"已關閉機器 {local.name} ({local.accelerator})"
            return _fetch_snapshot_sync(action_message=msg, action_type="success")

        # Fall back to matching raw server endpoint (supports orphaned sessions)
        assignments = st.client.list_assignments()
        match = next((a for a in assignments if a.endpoint == target), None)
        if match is None:
            return _fetch_snapshot_sync(
                action_message=f"找不到機器 '{target}'（可能已經關閉）",
                action_type="warning",
            )

        st.client.unassign(match.endpoint)
        for local_name, local_s in list(st.store.list().items()):
            if local_s.endpoint == match.endpoint:
                st.store.remove(local_name)
        st.history.log_event(
            match.endpoint, "session_terminated", {"reason": "monitor_dashboard"}
        )
        msg = f"已關閉機器 {match.endpoint}"
        return _fetch_snapshot_sync(action_message=msg, action_type="success")


def _stop_all_sessions_sync() -> dict[str, Any]:
    """Terminate every active Colab runtime on the account (including orphans)."""
    from colab_cli.runtime import ColabRuntime

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        st = _fresh_state()
        local_sessions, assignments = st.sync_sessions()
        by_endpoint = {s.endpoint: s for s in local_sessions.values()}

        if not assignments:
            return _fetch_snapshot_sync(
                action_message="目前沒有運行中的 Colab 機器",
                action_type="info",
            )

        stopped = 0
        for a in assignments:
            local = by_endpoint.get(a.endpoint)
            if local is not None:
                try:
                    ColabRuntime(
                        local.url, local.token, kernel_id=local.kernel_id
                    ).stop(shutdown_kernel=True)
                except Exception:
                    pass
                st.store.remove(local.name)
            st.client.unassign(a.endpoint)
            st.history.log_event(
                local.name if local else a.endpoint,
                "session_terminated",
                {"reason": "monitor_dashboard_stop_all"},
            )
            stopped += 1

        return _fetch_snapshot_sync(
            action_message=f"已全部關閉 {stopped} 台 Colab 機器，停止扣點",
            action_type="success",
        )


def _start_session_sync(
    gpu: str = "T4",
    name: str = "",
    high_mem: bool = False,
) -> dict[str, Any]:
    """Allocate a new Colab runtime and record it in the local session store."""
    from colab_cli.client import (
        Accelerator,
        ColabRequestError,
        PostAssignmentResponse,
        TooManyAssignmentsError,
        Variant,
        resolve_assign_shape,
    )
    from colab_cli.commands.session import GPU_ACCELERATORS, TPU_ACCELERATORS
    from colab_cli.state import SessionState
    from colab_cli.utils import get_status_code

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        st = _fresh_state()
        accel_key = (gpu or "T4").strip().lower()
        if accel_key in ("cpu", "none", ""):
            variant = Variant.DEFAULT
            accelerator = Accelerator.NONE
            label = "CPU"
        elif accel_key in GPU_ACCELERATORS:
            variant = Variant.GPU
            accelerator = GPU_ACCELERATORS[accel_key]
            label = accelerator.value
        elif accel_key in TPU_ACCELERATORS:
            variant = Variant.TPU
            accelerator = TPU_ACCELERATORS[accel_key]
            label = accelerator.value
        else:
            return _fetch_snapshot_sync(
                action_message=f"不支援的硬體類型: {gpu}",
                action_type="error",
            )

        shape = resolve_assign_shape(accelerator, high_mem=high_mem)
        session_name = name.strip() or f"colab-{accel_key}-{uuid.uuid4().hex[:4]}"

        try:
            res = st.client.assign(
                uuid.uuid4(), variant=variant, accelerator=accelerator, shape=shape
            )
        except TooManyAssignmentsError:
            return _fetch_snapshot_sync(
                action_message="啟動失敗：已達同時運行機器上限或配額限制，請先關閉其他機器",
                action_type="error",
            )
        except ColabRequestError as exc:
            code = get_status_code(exc)
            if code in (502, 503, 504):
                return _fetch_snapshot_sync(
                    action_message=f"啟動 {label} 失敗（HTTP {code}）：目前 Google 該機型暫無空餘配額，請改試 T4 / A100 或稍後重試",
                    action_type="error",
                )
            if code == 400:
                return _fetch_snapshot_sync(
                    action_message=f"帳號無權限使用 {label}（HTTP 400），請改選其他 GPU",
                    action_type="error",
                )
            return _fetch_snapshot_sync(
                action_message=f"啟動 {label} 失敗：{exc}",
                action_type="error",
            )
        except Exception as exc:
            return _fetch_snapshot_sync(
                action_message=f"啟動 {label} 發生錯誤：{exc}",
                action_type="error",
            )

        if isinstance(res, PostAssignmentResponse):
            token = res.runtime_proxy_info.token
            url = res.runtime_proxy_info.url
            endpoint = res.endpoint
            expires_at = res.runtime_proxy_info.expires_at()
        else:
            token = (
                res.runtime_proxy_info.token
                if hasattr(res, "runtime_proxy_info")
                else getattr(res, "runtime_proxy_token", "")
            )
            url = res.runtime_proxy_info.url if hasattr(res, "runtime_proxy_info") else ""
            endpoint = res.endpoint
            expires_at = (
                res.runtime_proxy_info.expires_at()
                if hasattr(res, "runtime_proxy_info")
                else None
            )

        s = SessionState(
            name=session_name,
            token=token,
            url=url,
            endpoint=endpoint,
            token_expires_at=expires_at,
            variant=variant.value,
            accelerator=accelerator.value,
            machine_shape=shape.name,
        )
        st.store.add(s)
        st.history.log_event(
            session_name,
            "session_created",
            {
                "endpoint": endpoint,
                "variant": variant.value,
                "accelerator": accelerator.value,
                "machine_shape": s.machine_shape,
            },
        )
        return _fetch_snapshot_sync(
            action_message=f"已啟動 {session_name}（{label}）",
            action_type="success",
        )


def _restart_kernel_sync(name: str) -> dict[str, Any]:
    """Restart the Python kernel inside an active tracked session (frees VRAM)."""
    from colab_cli.runtime import ColabRuntime

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        st = _fresh_state()
        local = st.get_session(name, ignore_missing_session=True)
        if local is None:
            return _fetch_snapshot_sync(
                action_message=f"無法重啟 '{name}'：僅支援重啟本機已追蹤的 session",
                action_type="warning",
            )

        def on_started(kid):
            local.kernel_id = kid
            st.store.add(local)

        def on_sess_started(sid):
            local.session_id = sid
            st.store.add(local)

        runtime = ColabRuntime(
            local.url,
            local.token,
            kernel_id=local.kernel_id,
            session_id=local.session_id,
            on_kernel_started=on_started,
            on_session_started=on_sess_started,
        )
        try:
            runtime.restart()
        finally:
            runtime.stop()

        return _fetch_snapshot_sync(
            action_message=f"已重啟 {name} 的 Python kernel（VRAM 已釋放）",
            action_type="success",
        )


def _format_summary(snapshot: dict[str, Any]) -> str:
    """Create a concise human-readable text summary for the model/conversation."""
    lines = [
        f"Colab Compute Units: {snapshot['balance']:.2f} CU | Rate: {snapshot['usage_rate_hourly']:.2f} CU/hr | Active VMs: {len(snapshot['sessions'])}"
    ]
    if snapshot.get("action_message"):
        lines.append(f"Action: {snapshot['action_message']}")
    for s in snapshot["sessions"]:
        lines.append(
            f"- [{s['name']}] {s['hardware']} ({s['shape']}) | {s['status']} | {s['endpoint']}"
        )
    if not snapshot["sessions"]:
        lines.append("- No active Colab sessions.")
    return "\n".join(lines)


def _format_connection_error(exc: Exception) -> str:
    """Turn verbose network/DNS exceptions into concise user-friendly messages."""
    raw = str(exc)
    lower = raw.lower()
    if (
        "nameresolutionerror" in lower
        or "nodename nor servname provided" in lower
        or "temporary failure in name resolution" in lower
        or "getaddrinfo failed" in lower
    ):
        return "無法解析 Google Colab 網域（DNS / 網路暫時中斷），網路恢復後將自動重新連線"
    if "connecttimeout" in lower or "readtimeout" in lower or "timed out" in lower:
        return "連線至 Google Colab 逾時，請稍後重試"
    if (
        "connectionerror" in lower
        or "newconnectionerror" in lower
        or "maxretryerror" in lower
        or "remotedisconnected" in lower
    ):
        return "暫時無法連線至 Google Colab，請檢查網路狀態"
    return f"無法連線至 Colab：{raw}"


async def _run_locked(fn, *args, **kwargs) -> CallToolResult:
    def _wrapped():
        import builtins

        with _colab_lock:
            orig_input = builtins.input

            def _no_stdin_input(*_a, **_kw):
                raise RuntimeError(
                    "尚未登入 Colab CLI 或授權已過期，請先在終端機執行 `colab sessions` 完成 Google OAuth 登入"
                )

            builtins.input = _no_stdin_input
            try:
                return fn(*args, **kwargs)
            finally:
                builtins.input = orig_input

    try:
        snapshot = await asyncio.to_thread(_wrapped)
        return CallToolResult(
            content=[TextContent(type="text", text=_format_summary(snapshot))],
            structured_content=snapshot,
        )
    except Exception as exc:
        msg = _format_connection_error(exc)
        return CallToolResult(
            content=[TextContent(type="text", text=msg)],
            is_error=True,
        )


@mcp.resource(
    APP_URI,
    name="Colab GPU Monitor UI",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False}},
)
def app_html() -> str:
    html_path = Path(os.environ.get("COLAB_MONITOR_APP_HTML", str(DEFAULT_HTML_PATH)))
    return html_path.read_text(encoding="utf-8")


@mcp.tool(
    name="open_colab_monitor",
    title="Colab Monitor",
    description="Open the interactive Google Colab GPU Monitor dashboard showing live compute unit balance, hourly burn rate, active VMs, and one-click shutdown controls.",
    meta=PANE_META,
)
async def open_colab_monitor() -> CallToolResult:
    return await _run_locked(_fetch_snapshot_sync)


@mcp.tool(
    name="refresh_status",
    title="Refresh Colab Status",
    description="Fetch fresh Google Colab compute unit balance, hourly usage rate, and active session list.",
    meta=APP_ONLY_META,
)
async def refresh_status() -> CallToolResult:
    return await _run_locked(_fetch_snapshot_sync)


@mcp.tool(
    name="stop_session",
    title="Stop Colab Session",
    description="Shut down a specific Google Colab runtime by session name or server endpoint to stop consuming compute units.",
)
async def stop_session(target: str) -> CallToolResult:
    return await _run_locked(_stop_session_sync, target)


@mcp.tool(
    name="stop_all_sessions",
    title="Stop All Colab Sessions",
    description="Shut down all active Google Colab runtimes (including untracked/orphaned assignments) immediately.",
)
async def stop_all_sessions() -> CallToolResult:
    return await _run_locked(_stop_all_sessions_sync)


@mcp.tool(
    name="start_session",
    title="Start Colab Session",
    description="Provision a new Google Colab runtime (T4, L4, A100, G4, or CPU).",
)
async def start_session(
    gpu: str = "T4", name: str = "", high_mem: bool = False
) -> CallToolResult:
    return await _run_locked(_start_session_sync, gpu, name, high_mem)


@mcp.tool(
    name="restart_session_kernel",
    title="Restart Colab Kernel",
    description="Restart the Python kernel inside an active Colab session to clear GPU VRAM without terminating the VM.",
    meta=APP_ONLY_META,
)
async def restart_session_kernel(name: str) -> CallToolResult:
    return await _run_locked(_restart_kernel_sync, name)


if __name__ == "__main__":
    mcp.run(transport="stdio")
