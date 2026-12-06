"""Generate an image using the resident Diffusers pipeline on Colab GPU.

Saves the output PNG to `/content/outputs/` AND automatically copies it to
`/content/drive/MyDrive/Colab-AI/outputs/images/` when Google Drive is mounted.

Usage:
    colab exec -s img-a100 --env PROMPT="A cyberpunk Taipei night market in rain, neon lights, ultra detailed" -f generate_image.py
    colab exec -s img-a100 --env PROMPT="..." --env WIDTH=1280 --env HEIGHT=768 --env SEED=42 -f generate_image.py
"""

import datetime
import os
import shutil
import time
from pathlib import Path

import torch

if "IMAGE_PIPE" not in globals() or globals()["IMAGE_PIPE"] is None:
    raise RuntimeError("No image model loaded yet. Run load_image_model.py first.")

model_id = globals().get("LOADED_IMAGE_MODEL_ID", "unknown")
is_flux = "flux" in model_id.lower()
is_schnell = "schnell" in model_id.lower()

prompt = os.environ.pop(
    "PROMPT",
    "A cinematic twilight shot of a vibrant Taipei night market with glowing neon signs, warm steam rising from street food stalls, reflections on wet pavement, 35mm film photography, ultra detailed",
)
width = int(os.environ.pop("WIDTH", "1024"))
height = int(os.environ.pop("HEIGHT", "1024"))
default_steps = "4" if is_schnell else "28"
steps = int(os.environ.pop("STEPS", default_steps))
default_cfg = "0.0" if is_schnell else ("3.5" if is_flux else "7.5")
guidance = float(os.environ.pop("GUIDANCE", default_cfg))
seed_str = os.environ.pop("SEED", "")
out_name = os.environ.pop("OUT_NAME", "")

seed = int(seed_str) if seed_str.strip() else int(time.time()) % 1_000_000
gen_device = "cuda" if torch.cuda.is_available() else "cpu"
generator = torch.Generator(device=gen_device).manual_seed(seed)

print(f"Generating with {model_id} | {width}x{height} | steps={steps} | cfg={guidance} | seed={seed}")
print(f"Prompt: {prompt}")

t0 = time.perf_counter()
pipe_kwargs = {
    "prompt": prompt,
    "width": width,
    "height": height,
    "num_inference_steps": steps,
    "guidance_scale": guidance,
    "generator": generator,
}
if is_schnell:
    pipe_kwargs["max_sequence_length"] = 256

image = IMAGE_PIPE(**pipe_kwargs).images[0]
elapsed = time.perf_counter() - t0

ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
filename = out_name.strip() or f"gen_{ts}_s{seed}.png"
if not filename.endswith(".png"):
    filename += ".png"

local_dir = Path("/content/outputs")
local_dir.mkdir(parents=True, exist_ok=True)
local_path = local_dir / filename
image.save(local_path)
print(f"Done in {elapsed:.2f}s!")
print(f"SAVED_LOCAL: {local_path}")

drive_img_dir = Path("/content/drive/MyDrive/Colab-AI/outputs/images")
if Path("/content/drive/MyDrive").is_dir():
    drive_img_dir.mkdir(parents=True, exist_ok=True)
    drive_path = drive_img_dir / filename
    shutil.copy2(local_path, drive_path)
    print(f"SAVED_DRIVE: {drive_path}")
