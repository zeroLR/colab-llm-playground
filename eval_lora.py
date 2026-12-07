"""Evaluate base vs LoRA-tuned Qwen3-8B on strict JSON structured extraction.

Runs deterministic greedy decoding (temperature=0, thinking=False) over
`eval.jsonl` and scores pure-JSON compliance, valid-JSON rate, exact 6-field
schema match, and field-level extraction accuracy.

Usage:
    # 1. Evaluate base model only (before training)
    colab exec -s lora-t4 --timeout 900 --env MODE=base -f eval_lora.py

    # 2. Evaluate LoRA adapter only (after training)
    colab exec -s lora-t4 --timeout 900 --env MODE=lora -f eval_lora.py

    # 3. Evaluate BOTH back-to-back (loads base model once, then attaches LoRA)
    colab exec -s lora-t4 --timeout 1200 --env MODE=both -f eval_lora.py

Optional env overrides (popped per call):
    MODE          base | lora | both (default: both)
    RUN_NAME      LoRA folder name under Colab-AI/lora/ (default: qwen3-8b-ticket-json-lora)
    EVAL_PATH     Path to eval.jsonl (auto-detects Drive or /content)
    MODEL_ID      Base model ID (default: unsloth/Qwen3-8B-unsloth-bnb-4bit)
    LIMIT         Evaluate only first N examples for quick smoke test (default: 0 = all)
    MAX_NEW_TOKENS Max generation tokens per sample (default: 256)
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
DRIVE_ROOT = DRIVE_MYDRIVE / "Colab-AI"
DRIVE_LLM_DIR = DRIVE_ROOT / "models" / "llm"
DRIVE_DATASET_DIR = DRIVE_ROOT / "datasets"
DRIVE_LORA_DIR = DRIVE_ROOT / "lora"
DRIVE_EVAL_OUT_DIR = DRIVE_ROOT / "outputs" / "lora_eval"

MODE = os.environ.pop("MODE", "both").strip().lower()
RUN_NAME = os.environ.pop("RUN_NAME", "qwen3-8b-ticket-json-lora")
EVAL_PATH_ENV = os.environ.pop("EVAL_PATH", "")
MODEL_ID = os.environ.pop("MODEL_ID", "unsloth/Qwen3-8B-unsloth-bnb-4bit")
LIMIT = int(os.environ.pop("LIMIT", "0"))
MAX_NEW_TOKENS = int(os.environ.pop("MAX_NEW_TOKENS", "256"))
EVAL_BATCH_SIZE = int(os.environ.pop("EVAL_BATCH_SIZE", "6"))
HF_TOKEN = os.environ.get("HF_TOKEN") or False

VALID_CATEGORIES = {"bug", "feature", "support", "billing", "other"}
VALID_PRIORITIES = {"low", "medium", "high", "urgent"}
REQUIRED_KEYS = {"category", "priority", "title", "assignee", "due_date", "action_items"}


def resolve_eval_path(explicit: str) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            DRIVE_DATASET_DIR / "ticket_json" / "eval.jsonl",
            Path("/content/datasets/ticket_json/eval.jsonl"),
            Path("/content/eval.jsonl"),
        ]
    )
    for p in candidates:
        if p.is_file():
            return p
    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Eval dataset not found. Searched:\n  - {searched}")


def resolve_adapter_path(run_name: str) -> Path:
    candidates = [
        DRIVE_LORA_DIR / run_name,
        Path("/content/outputs/lora") / run_name,
        Path("/content"),
    ]
    for p in candidates:
        if (p / "adapter_config.json").is_file():
            return p
    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"LoRA adapter '{run_name}' not found. Run train_lora.py first. Searched:\n  - {searched}"
    )


def resolve_base_model_source(model_id: str) -> tuple[str, bool]:
    slug = model_id.replace("/", "--")
    drive_dir = DRIVE_LLM_DIR / slug
    if (drive_dir / ".colab_ai_ready").is_file() and (drive_dir / "config.json").is_file():
        print(f"Base model Cache HIT on Google Drive: {drive_dir}")
        return str(drive_dir), True
    print(f"Base model not cached on Drive; loading from Hugging Face: {model_id}")
    return model_id, False


def score_prediction(raw_output: str, gold: dict) -> dict:
    stripped = raw_output.strip()
    pure_json = (
        stripped.startswith("{")
        and stripped.endswith("}")
        and "```" not in stripped
    )

    parsed = None
    valid_json = False
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            parsed = obj
            valid_json = True
    except Exception:
        pass

    schema_exact = False
    category_match = False
    priority_match = False
    assignee_match = False
    due_presence_match = False

    if parsed is not None:
        keys_ok = set(parsed.keys()) == REQUIRED_KEYS
        cat_ok = parsed.get("category") in VALID_CATEGORIES
        prio_ok = parsed.get("priority") in VALID_PRIORITIES
        title_ok = isinstance(parsed.get("title"), str) and len(parsed["title"].strip()) > 0
        assignee_ok = parsed.get("assignee") is None or (
            isinstance(parsed.get("assignee"), str) and len(parsed["assignee"].strip()) > 0
        )
        due_ok = parsed.get("due_date") is None or (
            isinstance(parsed.get("due_date"), str) and len(parsed["due_date"].strip()) > 0
        )
        items = parsed.get("action_items")
        items_ok = (
            isinstance(items, list)
            and len(items) >= 1
            and all(isinstance(x, str) and len(x.strip()) > 0 for x in items)
        )
        schema_exact = all([keys_ok, cat_ok, prio_ok, title_ok, assignee_ok, due_ok, items_ok])

        category_match = parsed.get("category") == gold["category"]
        priority_match = parsed.get("priority") == gold["priority"]
        assignee_match = parsed.get("assignee") == gold["assignee"]
        due_presence_match = (parsed.get("due_date") is None) == (gold["due_date"] is None)

    return {
        "pure_json": pure_json,
        "valid_json": valid_json,
        "schema_exact": schema_exact,
        "category_match": category_match,
        "priority_match": priority_match,
        "assignee_match": assignee_match,
        "due_presence_match": due_presence_match,
    }


def run_eval_pass(model, tokenizer, samples: list[dict], label: str) -> dict:
    model.eval()
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = []
    golds = []
    users = []
    for row in samples:
        msgs = row["messages"][:2]
        users.append(msgs[1]["content"])
        golds.append(json.loads(row["messages"][2]["content"]))
        try:
            prompt_text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        prompts.append(prompt_text)

    results = []
    total_tokens = 0
    t0 = time.perf_counter()

    bs = max(1, EVAL_BATCH_SIZE)
    for start in range(0, len(samples), bs):
        end = min(start + bs, len(samples))
        batch_prompts = prompts[start:end]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        padded_input_len = inputs["input_ids"].shape[1]

        t_batch = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        dt = time.perf_counter() - t_batch
        per_item_dt = dt / max(end - start, 1)

        for offset in range(end - start):
            idx = start + offset + 1
            new_tokens = output_ids[offset][padded_input_len:]
            # Strip trailing pad tokens from token count
            if tokenizer.pad_token_id is not None:
                non_pad = (new_tokens != tokenizer.pad_token_id).sum().item()
            else:
                non_pad = len(new_tokens)
            total_tokens += int(non_pad)
            raw_out = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            gold = golds[start + offset]
            scores = score_prediction(raw_out, gold)
            results.append(
                {
                    "index": idx,
                    "user": users[start + offset],
                    "gold": gold,
                    "raw_output": raw_out,
                    "latency_sec": round(per_item_dt, 2),
                    "tokens": int(non_pad),
                    "scores": scores,
                }
            )
        print(f"[{label}] {end}/{len(samples)} done ({dt:.1f}s for batch)...", flush=True)

    tokenizer.padding_side = orig_padding_side
    elapsed = time.perf_counter() - t0
    n = len(results)
    metric_keys = (
        "pure_json",
        "valid_json",
        "schema_exact",
        "category_match",
        "priority_match",
        "assignee_match",
        "due_presence_match",
    )
    summary = {
        "label": label,
        "num_samples": n,
        "elapsed_sec": round(elapsed, 1),
        "avg_tok_per_sec": round(total_tokens / max(elapsed, 1e-6), 1),
        "rates": {
            k: round(100.0 * sum(1 for r in results if r["scores"][k]) / max(n, 1), 1)
            for k in metric_keys
        },
    }
    return {"summary": summary, "samples": results}


def save_report(report: dict, tag: str) -> None:
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    local_dir = Path("/content/outputs/lora_eval")
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / f"{tag}.json").write_text(payload, encoding="utf-8")

    if DRIVE_MYDRIVE.is_dir():
        DRIVE_EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
        (DRIVE_EVAL_OUT_DIR / f"{tag}.json").write_text(payload, encoding="utf-8")


def print_comparison(base_sum: dict | None, lora_sum: dict | None) -> None:
    rows = [
        ("純 JSON 率（無 ```/廢話）", "pure_json"),
        ("JSON 直接可解析率", "valid_json"),
        ("6 欄位 Schema 完全吻合率", "schema_exact"),
        ("category 分類準確率", "category_match"),
        ("priority 優先度準確率", "priority_match"),
        ("assignee 負責人準確率", "assignee_match"),
        ("due_date 有無判斷準確率", "due_presence_match"),
    ]
    print("\n=== Structured JSON Evaluation Summary ===")
    header = f"{'指標':<26} | {'Base (微調前)':>14} | {'LoRA (微調後)':>14}"
    print(header)
    print("-" * len(header))
    for title, key in rows:
        b = f"{base_sum['rates'][key]:.1f}%" if base_sum else "-"
        l = f"{lora_sum['rates'][key]:.1f}%" if lora_sum else "-"
        print(f"{title:<26} | {b:>14} | {l:>14}")
    b_spd = f"{base_sum['avg_tok_per_sec']} tok/s" if base_sum else "-"
    l_spd = f"{lora_sum['avg_tok_per_sec']} tok/s" if lora_sum else "-"
    print(f"{'平均生成速度':<26} | {b_spd:>14} | {l_spd:>14}")


def main() -> None:
    if MODE not in ("base", "lora", "both"):
        raise ValueError(f"Unsupported MODE={MODE!r}; use 'base', 'lora', or 'both'.")

    # Free any resident kernel model before loading cleanly
    for var_name in ("MODEL", "PIPE", "TTS_MODEL", "STT_PIPE"):
        if var_name in globals() and globals()[var_name] is not None:
            del globals()[var_name]
            globals()[var_name] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_path = resolve_eval_path(EVAL_PATH_ENV)
    with eval_path.open("r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    if LIMIT > 0:
        samples = samples[:LIMIT]
    print(f"Loaded {len(samples)} eval examples from {eval_path}")

    adapter_path = resolve_adapter_path(RUN_NAME) if MODE in ("lora", "both") else None
    model_source, is_local = resolve_base_model_source(MODEL_ID)

    tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        token=HF_TOKEN,
        local_files_only=is_local,
    )
    compute_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    device_map = {"": 0} if torch.cuda.is_available() else "cpu"
    base_model = AutoModelForCausalLM.from_pretrained(
        model_source,
        device_map=device_map,
        dtype=compute_dtype,
        token=HF_TOKEN,
        local_files_only=is_local,
    )

    base_report = None
    lora_report = None

    if MODE in ("base", "both"):
        base_report = run_eval_pass(base_model, tokenizer, samples, label="base")
        save_report(base_report, "base")

    if MODE in ("lora", "both"):
        from peft import PeftModel

        print(f"Attaching LoRA adapter from: {adapter_path}")
        lora_model = PeftModel.from_pretrained(base_model, str(adapter_path))
        lora_report = run_eval_pass(lora_model, tokenizer, samples, label=RUN_NAME)
        save_report(lora_report, RUN_NAME)
        del lora_model

    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print_comparison(
        base_report["summary"] if base_report else None,
        lora_report["summary"] if lora_report else None,
    )

    # Print first 3 side-by-side raw outputs for quick visual inspection
    if base_report and lora_report:
        print("\n=== Sample Outputs (First 3) ===")
        for i in range(min(3, len(samples))):
            b_item = base_report["samples"][i]
            l_item = lora_report["samples"][i]
            print(f"\n--- Example #{i + 1} ---")
            print(f"Input: {b_item['user']}")
            print(f"[Base] {b_item['raw_output'][:260]}")
            print(f"[LoRA] {l_item['raw_output'][:260]}")


if __name__ == "__main__":
    main()
