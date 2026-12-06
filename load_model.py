"""Load a Hugging Face causal LLM into the persistent Colab GPU kernel.

When Google Drive is mounted (`colab drivemount -s <session>`), models are stored
as plain, symlink-free directories under:
    /content/drive/MyDrive/Colab-AI/models/llm/<org--repo>/

Why not HF_HUB_CACHE directly on Google Drive?
    Google Drive FUSE (drivefs) breaks Hugging Face's relative symlinks under
    `hub/models--*/snapshots/*`. Storing real files in `models/llm/<slug>/`
    avoids symlink corruption and makes models easy to browse or delete in Drive.

Usage:
    colab exec -s llm-t4 --timeout 600 -f load_model.py
    colab exec -s llm-t4 --timeout 600 --env MODEL_ID=unsloth/Qwen3-8B-unsloth-bnb-4bit -f load_model.py
    colab exec -s llm-t4 --timeout 600 --env MODEL_ID=Qwen/Qwen3-8B --env LOAD_IN_4BIT=1 -f load_model.py
"""

import gc
import os
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
DRIVE_ROOT = DRIVE_MYDRIVE / "Colab-AI"
DRIVE_LLM_DIR = DRIVE_ROOT / "models" / "llm"
DRIVE_SUBDIRS = [
    DRIVE_ROOT / "models" / "llm",
    DRIVE_ROOT / "models" / "image",
    DRIVE_ROOT / "models" / "audio",
    DRIVE_ROOT / "lora",
    DRIVE_ROOT / "datasets",
    DRIVE_ROOT / "outputs",
]

MODEL_ID = os.environ.get("MODEL_ID", "unsloth/Qwen3-8B-unsloth-bnb-4bit")
LOAD_IN_4BIT = os.environ.pop("LOAD_IN_4BIT", "0") == "1"
LOCAL_FILES_ONLY = os.environ.pop("LOCAL_FILES_ONLY", "0") == "1"
# Avoid Colab UI vault timeout when running headlessly via colab-cli
HF_TOKEN = os.environ.get("HF_TOKEN") or False

# Free any previously loaded model in this persistent kernel
if "MODEL" in globals() and globals()["MODEL"] is not None:
    print(f"Unloading previous model: {globals().get('LOADED_MODEL_ID')}")
    del globals()["MODEL"]
    globals()["MODEL"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

t0 = time.perf_counter()
model_slug = MODEL_ID.replace("/", "--")
load_source = MODEL_ID
used_drive_cache = False

if DRIVE_MYDRIVE.is_dir():
    for d in DRIVE_SUBDIRS:
        d.mkdir(parents=True, exist_ok=True)

    drive_model_dir = DRIVE_LLM_DIR / model_slug
    ready_marker = drive_model_dir / ".colab_ai_ready"

    if ready_marker.is_file() and (drive_model_dir / "config.json").is_file():
        print(f"Cache HIT on Google Drive: {drive_model_dir}")
        load_source = str(drive_model_dir)
        used_drive_cache = True
    else:
        if LOCAL_FILES_ONLY:
            raise FileNotFoundError(
                f"Model not found in Google Drive cache: {drive_model_dir}"
            )
        print(f"Cache MISS. Downloading {MODEL_ID} to fast local staging first...")
        stage_dir = Path("/tmp/colab_ai_stage") / model_slug
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=str(stage_dir),
            token=HF_TOKEN,
        )
        # Remove internal .cache metadata before syncing plain files to Drive
        hf_meta = stage_dir / ".cache"
        if hf_meta.exists():
            shutil.rmtree(hf_meta)

        print(f"Saving clean model files to Google Drive: {drive_model_dir} ...")
        if drive_model_dir.exists():
            shutil.rmtree(drive_model_dir)
        shutil.copytree(stage_dir, drive_model_dir, symlinks=False)
        ready_marker.write_text(f"model_id={MODEL_ID}\n", encoding="utf-8")
        shutil.rmtree(stage_dir, ignore_errors=True)
        print("Saved to Google Drive!")
        load_source = str(drive_model_dir)
        used_drive_cache = True
else:
    print("Tip: run `colab drivemount -s <session>` first to persist models in Google Drive.")

print(f"Loading tokenizer & model from: {load_source} (4-bit={LOAD_IN_4BIT})...")

TOKENIZER = AutoTokenizer.from_pretrained(
    load_source,
    token=HF_TOKEN,
    local_files_only=used_drive_cache or LOCAL_FILES_ONLY,
)

compute_dtype = (
    torch.bfloat16
    if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    else torch.float16
)

model_kwargs = {
    "device_map": "auto",
    "token": HF_TOKEN,
    "local_files_only": used_drive_cache or LOCAL_FILES_ONLY,
}

if LOAD_IN_4BIT:
    from transformers import BitsAndBytesConfig

    model_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
else:
    model_kwargs["dtype"] = compute_dtype

MODEL = AutoModelForCausalLM.from_pretrained(load_source, **model_kwargs)
MODEL.eval()
LOADED_MODEL_ID = MODEL_ID

elapsed = time.perf_counter() - t0
if torch.cuda.is_available():
    alloc_gb = torch.cuda.memory_allocated() / 1024**3
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Ready on {gpu_name} in {elapsed:.1f}s | VRAM: {alloc_gb:.2f} / {total_gb:.1f} GB")
else:
    print(f"Ready on CPU in {elapsed:.1f}s")
