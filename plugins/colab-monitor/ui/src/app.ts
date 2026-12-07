import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";

interface SessionItem {
  name: string;
  target: string;
  endpoint: string;
  hardware: string;
  variant: string;
  shape: string;
  status: string;
  is_orphan: boolean;
  last_execution: string | null;
  colab_url?: string | null;
  ssh_command?: string | null;
}

interface Snapshot {
  balance: number;
  usage_rate_hourly: number;
  assignments_count: number;
  estimated_hours_left: number | null;
  eligible_gpus: string[];
  ineligible_gpus: string[];
  eligible_tpus: string[];
  sessions: SessionItem[];
  usage_error: string | null;
  action_message: string | null;
  action_type: "info" | "success" | "warning" | "error";
  updated_at: string;
}

const app = new App({ name: "Colab GPU Monitor", version: "1.0.0" }, {});

let snapshot: Snapshot | null = null;
let busyLabel: string | null = null;
let confirmStopTarget: string | null = null;
let confirmStopAll = false;
let banner: { text: string; type: string } | null = null;
let autoRefreshSec = 0;
let autoRefreshTimer: number | null = null;
let selectedGpu = "T4";
let customSessionName = "";

const root = document.getElementById("root")!;

function esc(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatTime(iso: string): string {
  try {
    return new Date(iso).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return iso;
  }
}

function applySnapshot(data: unknown): void {
  if (!data || typeof data !== "object") return;
  const s = data as Snapshot;
  if (typeof s.balance !== "number" || !Array.isArray(s.sessions)) return;
  snapshot = s;
  confirmStopTarget = null;
  confirmStopAll = false;
  if (s.action_message) {
    banner = { text: s.action_message, type: s.action_type || "info" };
  } else if (banner && banner.type === "error") {
    banner = null;
  }
  render();
}

function setAutoRefresh(seconds: number): void {
  autoRefreshSec = seconds;
  if (autoRefreshTimer !== null) {
    window.clearInterval(autoRefreshTimer);
    autoRefreshTimer = null;
  }
  if (seconds > 0) {
    autoRefreshTimer = window.setInterval(() => {
      if (!busyLabel) {
        void callTool("refresh_status", {}, null);
      }
    }, seconds * 1000);
  }
  render();
}

async function callTool(
  name: string,
  args: Record<string, unknown>,
  loadingText: string | null
): Promise<void> {
  if (busyLabel) return;
  busyLabel = loadingText ?? "更新中...";
  render();
  try {
    const res = await app.callServerTool({ name, arguments: args });
    if (res && res.isError) {
      const msg =
        Array.isArray(res.content) && res.content[0] && "text" in res.content[0]
          ? String(res.content[0].text)
          : "執行失敗";
      banner = { text: msg, type: "error" };
    } else if (res && res.structuredContent) {
      applySnapshot(res.structuredContent);
    }
  } catch (err) {
    banner = {
      text: `操作失敗：${err instanceof Error ? err.message : String(err)}`,
      type: "error",
    };
  } finally {
    busyLabel = null;
    render();
  }
}

async function copyText(text: string, label: string): Promise<void> {
  let ok = false;
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      ok = true;
    }
  } catch {
    ok = false;
  }
  if (!ok) {
    // Sandboxed MCP App iframes may deny the async Clipboard API.
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      ok = document.execCommand("copy");
    } catch {
      ok = false;
    }
    document.body.removeChild(ta);
  }
  banner = ok
    ? { text: `已複製${label}：${text}`, type: "success" }
    : { text: `無法存取剪貼簿，請手動複製${label}：${text}`, type: "warning" };
  render();
}

async function openExternal(url: string): Promise<void> {
  try {
    const res = await app.openLink({ url });
    if (!res || !res.isError) return;
  } catch {
    // Fall through to window.open / copy fallback.
  }
  const win = window.open(url, "_blank");
  if (win) {
    win.opener = null;
  } else {
    await copyText(url, " Colab 連結");
  }
}

function render(): void {
  const isBusy = busyLabel !== null;
  const activeCount = snapshot ? snapshot.sessions.length : 0;
  const rate = snapshot ? snapshot.usage_rate_hourly : 0;
  const isBurning = activeCount > 0 || rate > 0;
  const gpuOptions =
    snapshot && snapshot.eligible_gpus.length > 0
      ? [...snapshot.eligible_gpus, "CPU"]
      : ["T4", "L4", "A100", "G4", "CPU"];

  if (!gpuOptions.includes(selectedGpu)) {
    selectedGpu = gpuOptions[0];
  }

  const statusText = !snapshot
    ? "正在讀取 Colab 狀態..."
    : isBurning
      ? `運行中 · 每小時消耗 ${rate.toFixed(2)} CU`
      : "全部已關機 · 目前不扣點";

  const bannerHtml = banner
    ? `
      <div class="banner ${esc(banner.type)}">
        <span class="banner-text">${esc(banner.text)}</span>
        <button class="banner-close" data-action="close-banner" title="關閉">×</button>
      </div>
    `
    : "";

  const kpiHtml = snapshot
    ? `
      <div class="kpi-grid">
        <div class="card">
          <div class="kpi-label">剩餘運算單位</div>
          <div class="kpi-value">
            <span>${snapshot.balance.toFixed(2)}</span>
            <span class="kpi-unit">CU</span>
          </div>
          <div class="kpi-sub">
            ${snapshot.usage_error ? `查詢異常：${esc(snapshot.usage_error)}` : "Google Colab 帳戶餘額"}
          </div>
        </div>

        <div class="card">
          <div class="kpi-label">目前消耗速率</div>
          <div class="kpi-value ${isBurning ? "burning" : "safe"}">
            <span>${rate.toFixed(2)}</span>
            <span class="kpi-unit">CU / hr</span>
          </div>
          <div class="kpi-sub">
            ${
              snapshot.estimated_hours_left !== null
                ? `依目前速率預計可用 ~${snapshot.estimated_hours_left.toFixed(1)} 小時`
                : "目前無計費機器，安全省點中"
            }
          </div>
        </div>

        <div class="card">
          <div class="kpi-label">活躍機器數</div>
          <div class="kpi-value">
            <span>${activeCount}</span>
            <span class="kpi-unit">台</span>
          </div>
          <div class="gpu-chips">
            ${(snapshot.eligible_gpus.length > 0 ? snapshot.eligible_gpus : ["T4", "L4", "A100"])
              .map((g) => `<span class="chip">${esc(g)}</span>`)
              .join("")}
          </div>
        </div>
      </div>
    `
    : banner?.type === "error" && !isBusy
      ? `
        <div class="card" style="text-align:center; padding:24px;">
          <span>暫時無法取得 Colab 狀態，請點擊右上角「重新整理」重試。</span>
        </div>
      `
      : `
        <div class="card" style="text-align:center; padding:24px;">
          <span class="spinner"></span>
          <span style="margin-left:8px;">正在連線 Google Colab 取得即時狀態...</span>
        </div>
      `;

  const stopAllControls =
    activeCount > 0
      ? confirmStopAll
        ? `
          <div class="session-actions">
            <button class="btn btn-danger-solid" data-action="confirm-stop-all" ${isBusy ? "disabled" : ""}>
              確認關閉全部 (${activeCount})
            </button>
            <button class="btn" data-action="cancel-stop-all" ${isBusy ? "disabled" : ""}>取消</button>
          </div>
        `
        : `
          <button class="btn btn-danger" data-action="ask-stop-all" ${isBusy ? "disabled" : ""}>
            全部關機
          </button>
        `
      : "";

  const sessionsHtml = !snapshot
    ? ""
    : activeCount === 0
      ? `
        <div class="empty-state">
          <div class="empty-title">目前沒有運行中的 Colab 機器</div>
          <div class="empty-sub">不會消耗任何運算單位。需要時可從下方快速啟動新的 GPU。</div>
        </div>
      `
      : `
        <div class="session-list">
          ${snapshot.sessions
            .map((s) => {
              const isConfirming = confirmStopTarget === s.target;
              const statusClass = s.is_orphan
                ? "orphan"
                : s.status.startsWith("BUSY")
                  ? "busy"
                  : "";
              const displayName = s.is_orphan ? "未追蹤節點 (Orphan)" : s.name;
              const stopControls = isConfirming
                ? `
                  <button class="btn btn-danger-solid" data-action="confirm-stop" data-target="${esc(s.target)}" ${isBusy ? "disabled" : ""}>
                    確認關機
                  </button>
                  <button class="btn" data-action="cancel-stop" ${isBusy ? "disabled" : ""}>取消</button>
                `
                : `
                  ${
                    s.colab_url
                      ? `<button class="btn" data-action="open-url" data-url="${esc(s.colab_url)}" title="在瀏覽器以 Colab 網頁連到這台機器（等同 colab url）">開啟 Colab</button>`
                      : ""
                  }
                  ${
                    s.ssh_command
                      ? `<button class="btn" data-action="copy-ssh" data-cmd="${esc(s.ssh_command)}" title="${esc(s.ssh_command)}">複製 SSH</button>`
                      : ""
                  }
                  ${
                    !s.is_orphan
                      ? `<button class="btn" data-action="restart-kernel" data-name="${esc(s.name)}" ${isBusy ? "disabled" : ""} title="清空 VRAM 但保留機器">重啟 Kernel</button>`
                      : ""
                  }
                  <button class="btn btn-danger" data-action="ask-stop" data-target="${esc(s.target)}" ${isBusy ? "disabled" : ""}>
                    關機
                  </button>
                `;

              return `
                <div class="session-card">
                  <div class="session-info">
                    <div class="session-top">
                      <span class="session-name">${esc(displayName)}</span>
                      <span class="hw-badge">${esc(s.hardware)}</span>
                      <span class="status-badge ${statusClass}">${esc(s.status)}</span>
                      <span class="chip">${esc(s.shape)}</span>
                    </div>
                    <div class="session-meta" title="${esc(s.endpoint)}">${esc(s.endpoint)}</div>
                    ${
                      s.last_execution
                        ? `<div class="session-exec">最後執行：${esc(s.last_execution)}</div>`
                        : ""
                    }
                  </div>
                  <div class="session-actions">
                    ${stopControls}
                  </div>
                </div>
              `;
            })
            .join("")}
        </div>
      `;

  root.innerHTML = `
    <div class="app">
      <div class="header">
        <div class="brand">
          <div class="brand-icon">CO</div>
          <div>
            <h1 class="brand-title">Colab GPU Monitor</h1>
            <div class="brand-sub">
              <span class="pulse-dot ${isBurning ? "burning" : "safe"}"></span>
              <span>${esc(statusText)}</span>
            </div>
          </div>
        </div>
        <div class="header-controls">
          <select class="select" id="auto-refresh-select" title="自動刷新頻率">
            <option value="0" ${autoRefreshSec === 0 ? "selected" : ""}>自動刷新：關</option>
            <option value="15" ${autoRefreshSec === 15 ? "selected" : ""}>每 15 秒</option>
            <option value="30" ${autoRefreshSec === 30 ? "selected" : ""}>每 30 秒</option>
            <option value="60" ${autoRefreshSec === 60 ? "selected" : ""}>每 60 秒</option>
          </select>
          <button class="btn" data-action="refresh" ${isBusy ? "disabled" : ""}>
            ${isBusy ? `<span class="spinner"></span> ${esc(busyLabel!)}` : "重新整理"}
          </button>
        </div>
      </div>

      ${bannerHtml}
      ${kpiHtml}

      <div>
        <div class="section-head">
          <h2 class="section-title">
            活躍機器列表
            <span class="count-pill">${activeCount}</span>
          </h2>
          ${stopAllControls}
        </div>
        ${sessionsHtml}
      </div>

      <div>
        <div class="section-head">
          <h2 class="section-title">快速啟動新機器</h2>
        </div>
        <div class="card launch-card">
          <select class="select" id="gpu-select" ${isBusy ? "disabled" : ""}>
            ${gpuOptions
              .map(
                (g) =>
                  `<option value="${esc(g)}" ${selectedGpu === g ? "selected" : ""}>${esc(g)}</option>`
              )
              .join("")}
          </select>
          <input
            class="input"
            id="session-name-input"
            type="text"
            placeholder="自訂名稱（選填，如 llm-t4）"
            value="${esc(customSessionName)}"
            ${isBusy ? "disabled" : ""}
          />
          <button class="btn btn-primary" data-action="start-session" ${isBusy ? "disabled" : ""}>
            啟動機器
          </button>
        </div>
      </div>

      <div class="footer">
        <span>最後更新：${snapshot ? formatTime(snapshot.updated_at) : "--:--:--"}</span>
        <span>閒置 VM 會持續扣點，用完請點擊關機</span>
      </div>
    </div>
  `;

  bindEvents();
}

function bindEvents(): void {
  const autoSelect = document.getElementById("auto-refresh-select") as HTMLSelectElement | null;
  if (autoSelect) {
    autoSelect.onchange = () => setAutoRefresh(Number(autoSelect.value));
  }

  const gpuSelect = document.getElementById("gpu-select") as HTMLSelectElement | null;
  if (gpuSelect) {
    gpuSelect.onchange = () => {
      selectedGpu = gpuSelect.value;
    };
  }

  const nameInput = document.getElementById("session-name-input") as HTMLInputElement | null;
  if (nameInput) {
    nameInput.oninput = () => {
      customSessionName = nameInput.value;
    };
  }

  root.querySelectorAll<HTMLElement>("[data-action]").forEach((el) => {
    el.onclick = () => {
      const action = el.dataset.action;
      if (action === "close-banner") {
        banner = null;
        render();
      } else if (action === "refresh") {
        void callTool("refresh_status", {}, "重新整理中...");
      } else if (action === "ask-stop") {
        confirmStopTarget = el.dataset.target || null;
        confirmStopAll = false;
        render();
      } else if (action === "cancel-stop") {
        confirmStopTarget = null;
        render();
      } else if (action === "confirm-stop") {
        const target = el.dataset.target || "";
        if (target) {
          void callTool("stop_session", { target }, "關機中...");
        }
      } else if (action === "ask-stop-all") {
        confirmStopAll = true;
        confirmStopTarget = null;
        render();
      } else if (action === "cancel-stop-all") {
        confirmStopAll = false;
        render();
      } else if (action === "confirm-stop-all") {
        void callTool("stop_all_sessions", {}, "全部關機中...");
      } else if (action === "restart-kernel") {
        const name = el.dataset.name || "";
        if (name) {
          void callTool("restart_session_kernel", { name }, "重啟 Kernel 中...");
        }
      } else if (action === "open-url") {
        const url = el.dataset.url || "";
        if (url) {
          void openExternal(url);
        }
      } else if (action === "copy-ssh") {
        const cmd = el.dataset.cmd || "";
        if (cmd) {
          void copyText(cmd, " SSH 指令");
        }
      } else if (action === "start-session") {
        void callTool(
          "start_session",
          { gpu: selectedGpu, name: customSessionName.trim() },
          `啟動 ${selectedGpu} 中...`
        );
      }
    };
  });
}

// Register handlers BEFORE connecting so no host notifications are missed.
app.ontoolinput = () => {
  if (!snapshot) {
    render();
  }
};

app.ontoolresult = (result) => {
  if (result && result.isError) {
    const msg =
      Array.isArray(result.content) && result.content[0] && "text" in result.content[0]
        ? String(result.content[0].text)
        : "執行失敗";
    banner = { text: msg, type: "error" };
    render();
  } else if (result && result.structuredContent) {
    applySnapshot(result.structuredContent);
  }
};

app.onhostcontextchanged = (ctx) => {
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
};

async function init(): Promise<void> {
  render();
  await app.connect();
  const ctx = app.getHostContext();
  if (ctx?.theme) applyDocumentTheme(ctx.theme);
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);

  // If no initial tool result arrived shortly after connect, fetch live state.
  window.setTimeout(() => {
    if (!snapshot && !busyLabel) {
      void callTool("refresh_status", {}, "讀取中...");
    }
  }, 400);
}

void init();
