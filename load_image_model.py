"""Load a Diffusers text-to-image model (FLUX / SDXL) into the persistent Colab GPU kernel.

When Google Drive is mounted (`colab drivemount -s <session>`), models are cached
as clean, symlink-free directories under:
    /content/drive/MyDrive/Colab-AI/models/image/<org--repo>/

Usage:
    colab exec -s img-a100 --timeout 900 -f load_image_model.py
    colab exec -s img-t4 --timeout 600 --env IMAGE_MODEL_ID=stabilityai/stable-diffusion-xl-base-1.0 -f load_image_model.py
"""

import gc
import os
import shutil
import time
from pathlib import Path

import torch
from diffusers import AutoPipelineForText2Image, FluxPipeline
from huggingface_hub import snapshot_download

DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
DRIVE_ROOT = DRIVE_MYDRIVE / "Colab-AI"
DRIVE_IMAGE_DIR = DRIVE_ROOT / "models" / "image"
DRIVE_SUBDIRS = [
    DRIVE_ROOT / "models" / "llm",
    DRIVE_ROOT / "models" / "image",
    DRIVE_ROOT / "models" / "audio",
    DRIVE_ROOT / "lora",
    DRIVE_ROOT / "datasets",
    DRIVE_ROOT / "outputs" / "images",
]

MODEL_ID = os.environ.get("IMAGE_MODEL_ID", "black-forest-labs/FLUX.1-schnell")
LOCAL_FILES_ONLY = os.environ.pop("LOCAL_FILES_ONLY", "0") == "1"
HF_TOKEN = os.environ.get("HF_TOKEN") or False

# Free any previously loaded image or LLM pipeline in this persistent kernel
for var_name in ("IMAGE_PIPE", "MODEL"):
    if var_name in globals() and globals()[var_name] is not None:
        print(f"Unloading previous {var_name}...")
        del globals()[var_name]
        globals()[var_name] = None
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

t0 = time.perf_counter()
model_slug = MODEL_ID.replace("/", "--")
load_source = MODEL_ID
used_drive_cache = False

is_flux = "flux" in MODEL_ID.lower()
is_sdxl = "sdxl" in MODEL_ID.lower() or "stable-diffusion-xl" in MODEL_ID.lower()

# Skip duplicate monolithic/legacy weight files that Diffusers does not need
IGNORE_PATTERNS = [
    "flux1-schnell.safetensors",
    "flux1-dev.safetensors",
    "ae.safetensors",
    "sd_xl_base_1.0*.safetensors",
    "*_0.9vae*",
    "*.bin",
    "*.msgpack",
    "*.h5",
    "*.ckpt",
    "*.onnx",
    "*.onnx_data",
]
if is_sdxl:
    # Keep only *.fp16.safetensors weights (cuts SDXL from ~27 GB down to ~7 GB)
    IGNORE_PATTERNS.extend(
        [
            "*/diffusion_pytorch_model.safetensors",
            "*/model.safetensors",
        ]
    )

if DRIVE_MYDRIVE.is_dir():
    for d in DRIVE_SUBDIRS:
        d.mkdir(parents=True, exist_ok=True)

    drive_model_dir = DRIVE_IMAGE_DIR / model_slug
    ready_marker = drive_model_dir / ".colab_ai_ready"

    if ready_marker.is_file() and (drive_model_dir / "model_index.json").is_file():
        print(f"Cache HIT on Google Drive: {drive_model_dir}")
        load_source = str(drive_model_dir)
        used_drive_cache = True
    else:
        if LOCAL_FILES_ONLY:
            raise FileNotFoundError(
                f"Image model not found in Google Drive cache: {drive_model_dir}"
            )
        print(f"Cache MISS. Downloading {MODEL_ID} to fast local staging (skipping duplicate single-file weights)...")
        stage_dir = Path("/tmp/colab_ai_img_stage") / model_slug
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=str(stage_dir),
            token=HF_TOKEN,
            ignore_patterns=IGNORE_PATTERNS,
        )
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

total_vram_gb = (
    torch.cuda.get_device_properties(0).total_memory / 1024**3
    if torch.cuda.is_available()
    else 0.0
)
compute_dtype = (
    torch.bfloat16
    if (not is_sdxl and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    else torch.float16
)

print(f"Loading pipeline from: {load_source} (dtype={compute_dtype})...")
pipe_cls = FluxPipeline if is_flux else AutoPipelineForText2Image
load_kwargs = {
    "torch_dtype": compute_dtype,
    "token": HF_TOKEN,
    "local_files_only": used_drive_cache or LOCAL_FILES_ONLY,
    "use_safetensors": True,
}
if is_sdxl:
    load_kwargs["variant"] = "fp16"

IMAGE_PIPE = pipe_cls.from_pretrained(load_source, **load_kwargs)

if torch.cuda.is_available():
    if is_flux and total_vram_gb < 32.0:
        print(f"VRAM ({total_vram_gb:.1f} GB) < 32 GB: enabling model CPU offload for FLUX...")
        IMAGE_PIPE.enable_model_cpu_offload()
    else:
        IMAGE_PIPE.to("cuda")

LOADED_IMAGE_MODEL_ID = MODEL_ID

elapsed = time.perf_counter() - t0
if torch.cuda.is_available():
    alloc_gb = torch.cuda.memory_allocated() / 1024**3
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Ready on {gpu_name} in {elapsed:.1f}s | VRAM: {alloc_gb:.2f} / {total_vram_gb:.1f} GB")
else:
    print(f"Ready on CPU in {elapsed:.1f}s")
