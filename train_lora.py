"""Fine-tune Qwen3-8B with Unsloth QLoRA for strict JSON structured extraction.

Loads the pre-cached 4-bit base model from Google Drive (no re-download), trains
a LoRA adapter with response-only loss masking, and saves the adapter cleanly
(no symlinks) to:
    /content/drive/MyDrive/Colab-AI/lora/<RUN_NAME>/

Usage:
    colab install -s lora-t4 unsloth
    colab restart-kernel -s lora-t4
    colab exec -s lora-t4 --timeout 1800 -f train_lora.py

Optional env overrides (popped per call so kernel env stays clean):
    RUN_NAME      Output adapter folder name (default: qwen3-8b-ticket-json-lora)
    DATASET_PATH  Path to train.jsonl (auto-detects Drive or /content)
    MODEL_ID      Base model ID (default: unsloth/Qwen3-8B-unsloth-bnb-4bit)
    EPOCHS        Number of training epochs (default: 3)
    LR            Learning rate (default: 2e-4)
    LORA_R        LoRA rank (default: 16)
    MAX_SEQ_LEN   Max sequence length (default: 1024)
"""

from __future__ import annotations

import gc
import inspect
import json
import os
import shutil
import time
from pathlib import Path

# Unsloth must be imported before transformers / trl / peft.
import unsloth  # noqa: F401
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
DRIVE_ROOT = DRIVE_MYDRIVE / "Colab-AI"
DRIVE_LLM_DIR = DRIVE_ROOT / "models" / "llm"
DRIVE_DATASET_DIR = DRIVE_ROOT / "datasets"
DRIVE_LORA_DIR = DRIVE_ROOT / "lora"

MODEL_ID = os.environ.pop("MODEL_ID", "unsloth/Qwen3-8B-unsloth-bnb-4bit")
RUN_NAME = os.environ.pop("RUN_NAME", "qwen3-8b-ticket-json-lora")
DATASET_PATH_ENV = os.environ.pop("DATASET_PATH", "")
EPOCHS = float(os.environ.pop("EPOCHS", "3"))
LR = float(os.environ.pop("LR", "2e-4"))
LORA_R = int(os.environ.pop("LORA_R", "16"))
MAX_SEQ_LEN = int(os.environ.pop("MAX_SEQ_LEN", "1024"))
BATCH_SIZE = int(os.environ.pop("BATCH_SIZE", "2"))
GRAD_ACCUM = int(os.environ.pop("GRAD_ACCUM", "4"))
SEED = int(os.environ.pop("SEED", "42"))
HF_TOKEN = os.environ.get("HF_TOKEN") or False

# Free any model previously resident in the persistent kernel to prevent OOM
for var_name in ("MODEL", "PIPE", "TTS_MODEL", "STT_PIPE"):
    if var_name in globals() and globals()[var_name] is not None:
        print(f"Unloading previous {var_name} from VRAM...")
        del globals()[var_name]
        globals()[var_name] = None
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


def resolve_dataset_path(explicit: str) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            DRIVE_DATASET_DIR / "ticket_json" / "train.jsonl",
            Path("/content/datasets/ticket_json/train.jsonl"),
            Path("/content/train.jsonl"),
        ]
    )
    for p in candidates:
        if p.is_file():
            return p
    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Training dataset not found. Searched:\n  - {searched}\n"
        "Upload train.jsonl to Drive (Colab-AI/datasets/ticket_json/train.jsonl) "
        "or pass --env DATASET_PATH=/content/train.jsonl."
    )


def resolve_base_model_source(model_id: str) -> tuple[str, bool]:
    slug = model_id.replace("/", "--")
    drive_dir = DRIVE_LLM_DIR / slug
    if (drive_dir / ".colab_ai_ready").is_file() and (drive_dir / "config.json").is_file():
        print(f"Base model Cache HIT on Google Drive: {drive_dir}")
        return str(drive_dir), True
    print(f"Base model not cached on Drive; loading from Hugging Face: {model_id}")
    return model_id, False


def detect_response_delimiters(tokenizer) -> tuple[str, str] | None:
    """Detect exact user/assistant template markers (handles Qwen3 empty <think> prefix)."""
    dummy = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "__USER_MARKER__"},
    ]
    try:
        rendered = tokenizer.apply_chat_template(
            dummy,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            dummy,
            tokenize=False,
            add_generation_prompt=True,
        )

    user_idx = rendered.find("__USER_MARKER__")
    if user_idx == -1:
        return None

    # Find instruction prefix immediately preceding user content (e.g. "<|im_start|>user\n")
    inst_start = rendered.rfind("<|", 0, user_idx)
    if inst_start == -1:
        return None
    instruction_part = rendered[inst_start:user_idx]

    # Find assistant response prefix after user content (e.g. "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    after_user = rendered[user_idx + len("__USER_MARKER__") :]
    asst_idx = after_user.find("<|im_start|>assistant")
    if asst_idx == -1:
        asst_idx = after_user.find("assistant")
    if asst_idx == -1:
        return None
    response_part = after_user[asst_idx:]
    return instruction_part, response_part


t_start = time.perf_counter()
dataset_path = resolve_dataset_path(DATASET_PATH_ENV)
model_source, is_local = resolve_base_model_source(MODEL_ID)

print(f"Dataset: {dataset_path}")
print(f"Run name: {RUN_NAME} | epochs={EPOCHS} | lr={LR} | r={LORA_R} | max_seq_len={MAX_SEQ_LEN}")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_source,
    max_seq_length=MAX_SEQ_LEN,
    dtype=None,
    load_in_4bit=True,
    token=HF_TOKEN,
    local_files_only=is_local,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_alpha=LORA_R,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=SEED,
)

rows = []
with dataset_path.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        msgs = item["messages"]
        try:
            text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
            )
        rows.append({"text": text})

train_ds = Dataset.from_list(rows)
print(f"Loaded {len(train_ds)} training examples.")

use_bf16 = is_bfloat16_supported()
stage_dir = Path("/tmp/colab_ai_lora_stage") / RUN_NAME
if stage_dir.exists():
    shutil.rmtree(stage_dir)
stage_dir.mkdir(parents=True, exist_ok=True)

sft_cfg_params = set(inspect.signature(SFTConfig.__init__).parameters)
sft_kwargs = {
    "output_dir": str(stage_dir / "checkpoints"),
    "dataset_text_field": "text",
    "per_device_train_batch_size": BATCH_SIZE,
    "gradient_accumulation_steps": GRAD_ACCUM,
    "num_train_epochs": EPOCHS,
    "learning_rate": LR,
    "fp16": not use_bf16,
    "bf16": use_bf16,
    "logging_steps": 5,
    "optim": "adamw_8bit",
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
    "seed": SEED,
    "save_strategy": "no",
    "report_to": "none",
    "dataset_num_proc": 2,
    "packing": False,
}
if "max_seq_length" in sft_cfg_params:
    sft_kwargs["max_seq_length"] = MAX_SEQ_LEN
elif "max_length" in sft_cfg_params:
    sft_kwargs["max_length"] = MAX_SEQ_LEN
if "warmup_ratio" in sft_cfg_params:
    sft_kwargs["warmup_ratio"] = 0.08
elif "warmup_steps" in sft_cfg_params:
    sft_kwargs["warmup_steps"] = 8

sft_args = SFTConfig(**sft_kwargs)

trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)
trainer_kwargs = {
    "model": model,
    "train_dataset": train_ds,
    "args": sft_args,
}
if "processing_class" in trainer_params:
    trainer_kwargs["processing_class"] = tokenizer
else:
    trainer_kwargs["tokenizer"] = tokenizer
if "max_seq_length" in trainer_params and "max_seq_length" not in sft_kwargs:
    trainer_kwargs["max_seq_length"] = MAX_SEQ_LEN
if "dataset_text_field" in trainer_params and "dataset_text_field" not in sft_kwargs:
    trainer_kwargs["dataset_text_field"] = "text"

trainer = SFTTrainer(**trainer_kwargs)

delimiters = detect_response_delimiters(tokenizer)
if delimiters is not None:
    inst_part, resp_part = delimiters
    print(f"Response-only masking enabled: inst={inst_part!r} | resp={resp_part!r}")
    trainer = train_on_responses_only(
        trainer,
        instruction_part=inst_part,
        response_part=resp_part,
    )
else:
    print("Warning: could not auto-detect chat delimiters; training on full sequence.")

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

t_train = time.perf_counter()
train_result = trainer.train()
train_sec = time.perf_counter() - t_train
total_sec = time.perf_counter() - t_start

peak_vram_gb = (
    torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
)
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

# Save LoRA adapter locally first, then copy cleanly to Drive (no symlinks)
adapter_stage = stage_dir / "adapter"
adapter_stage.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(adapter_stage))
tokenizer.save_pretrained(str(adapter_stage))

loss_history = [
    {"step": entry["step"], "loss": round(float(entry["loss"]), 4)}
    for entry in trainer.state.log_history
    if "loss" in entry and "step" in entry
]

metrics = {
    "run_name": RUN_NAME,
    "base_model": MODEL_ID,
    "dataset_path": str(dataset_path),
    "num_examples": len(train_ds),
    "epochs": EPOCHS,
    "learning_rate": LR,
    "lora_r": LORA_R,
    "max_seq_len": MAX_SEQ_LEN,
    "effective_batch_size": BATCH_SIZE * GRAD_ACCUM,
    "global_steps": int(train_result.global_step),
    "train_loss": round(float(train_result.training_loss), 4),
    "train_seconds": round(train_sec, 1),
    "total_seconds": round(total_sec, 1),
    "gpu": gpu_name,
    "peak_vram_gb": round(peak_vram_gb, 2),
    "loss_history": loss_history,
}
(adapter_stage / "train_metrics.json").write_text(
    json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)

local_out = Path("/content/outputs/lora") / RUN_NAME
if local_out.exists():
    shutil.rmtree(local_out)
local_out.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(adapter_stage, local_out, symlinks=False)

saved_dest = str(local_out)
if DRIVE_MYDRIVE.is_dir():
    DRIVE_LORA_DIR.mkdir(parents=True, exist_ok=True)
    drive_out = DRIVE_LORA_DIR / RUN_NAME
    if drive_out.exists():
        shutil.rmtree(drive_out)
    shutil.copytree(adapter_stage, drive_out, symlinks=False)
    (drive_out / ".colab_ai_ready").write_text(
        f"run_name={RUN_NAME}\nbase_model={MODEL_ID}\n", encoding="utf-8"
    )
    saved_dest = str(drive_out)

shutil.rmtree(stage_dir, ignore_errors=True)

# Clean up VRAM so subsequent eval_lora.py starts fresh
del trainer, model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("\n=== LoRA Training Complete ===")
print(f"GPU:        {gpu_name} (Peak VRAM: {peak_vram_gb:.2f} GB)")
print(f"Steps:      {metrics['global_steps']} | Train Loss: {metrics['train_loss']}")
print(f"Time:       train={train_sec:.1f}s | total={total_sec:.1f}s")
print(f"Saved to:   {saved_dest}")
