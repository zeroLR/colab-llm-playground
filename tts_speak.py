"""Synthesize speech with Qwen3-TTS on Colab GPU and cache the model in Google Drive.

Caches weights as a clean symlink-free folder under:
    /content/drive/MyDrive/Colab-AI/models/audio/<org--repo>/

Usage:
    colab install -s img-t4 qwen-tts soundfile
    colab exec -s img-t4 --timeout 600 \
      --env TEXT="哈囉！這是由開源 Qwen3-TTS 在 Colab T4 上即時合成的語音。" \
      --env SPEAKER="Vivian" \
      --env INSTRUCT="用溫暖親切且有活力的語氣說" \
      --env OUT_NAME="qwen3_tts_demo.wav" \
      -f tts_speak.py
"""

import datetime
import gc
import os
import shutil
import time
from pathlib import Path

import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from qwen_tts import Qwen3TTSModel

DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
DRIVE_AUDIO_MODEL_DIR = DRIVE_MYDRIVE / "Colab-AI" / "models" / "audio"
DRIVE_AUDIO_OUT_DIR = DRIVE_MYDRIVE / "Colab-AI" / "outputs" / "audio"

TTS_MODEL_ID = os.environ.get("TTS_MODEL_ID", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
HF_TOKEN = os.environ.get("HF_TOKEN") or False

text = os.environ.pop(
    "TEXT",
    "哈囉！這是完全由開源模型 Qwen3-TTS 在 Google Colab GPU 上即時合成的人聲語音，你還可以隨時用自然語言調整我的情緒和語氣喔！",
)
language = os.environ.pop("TTS_LANG", "Chinese")
speaker = os.environ.pop("SPEAKER", "Vivian")
instruct = os.environ.pop("INSTRUCT", "用溫暖親切、自然有活力的語氣說")
out_name = os.environ.pop("OUT_NAME", "")

# Load TTS model once into the persistent kernel
if globals().get("TTS_MODEL") is None or globals().get("LOADED_TTS_MODEL_ID") != TTS_MODEL_ID:
    for var_name in ("IMAGE_PIPE", "MODEL", "TTS_MODEL"):
        if var_name in globals() and globals()[var_name] is not None:
            print(f"Unloading previous {var_name} to free VRAM...")
            del globals()[var_name]
            globals()[var_name] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t_load = time.perf_counter()
    model_slug = TTS_MODEL_ID.replace("/", "--")
    load_source = TTS_MODEL_ID

    if DRIVE_MYDRIVE.is_dir():
        DRIVE_AUDIO_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        drive_model_dir = DRIVE_AUDIO_MODEL_DIR / model_slug
        ready_marker = drive_model_dir / ".colab_ai_ready"

        if ready_marker.is_file() and (drive_model_dir / "config.json").is_file():
            print(f"Cache HIT on Google Drive: {drive_model_dir}")
            load_source = str(drive_model_dir)
        else:
            print(f"Cache MISS. Downloading {TTS_MODEL_ID} to local staging...")
            stage_dir = Path("/tmp/colab_ai_tts_stage") / model_slug
            if stage_dir.exists():
                shutil.rmtree(stage_dir)
            stage_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=TTS_MODEL_ID,
                local_dir=str(stage_dir),
                token=HF_TOKEN,
            )
            hf_meta = stage_dir / ".cache"
            if hf_meta.exists():
                shutil.rmtree(hf_meta)
            print(f"Saving clean TTS model to Google Drive: {drive_model_dir} ...")
            if drive_model_dir.exists():
                shutil.rmtree(drive_model_dir)
            shutil.copytree(stage_dir, drive_model_dir, symlinks=False)
            ready_marker.write_text(f"model_id={TTS_MODEL_ID}\n", encoding="utf-8")
            shutil.rmtree(stage_dir, ignore_errors=True)
            print("Saved to Google Drive!")
            load_source = str(drive_model_dir)

    # Qwen3-TTS overflows in fp16 on Turing (T4); use bf16 on Ampere+ and fp32 on T4 (~2.5 GB VRAM)
    compute_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
        else torch.float32
    )
    print(f"Loading Qwen3-TTS from: {load_source} (dtype={compute_dtype})...")
    TTS_MODEL = Qwen3TTSModel.from_pretrained(
        load_source,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
        dtype=compute_dtype,
    )
    LOADED_TTS_MODEL_ID = TTS_MODEL_ID
    print(f"TTS model ready in {time.perf_counter() - t_load:.1f}s")

print(f"Synthesizing | speaker={speaker} | lang={language} | instruct={instruct}")
t0 = time.perf_counter()
wavs, sr = TTS_MODEL.generate_custom_voice(
    text=text,
    language=language,
    speaker=speaker,
    instruct=instruct,
)
elapsed = time.perf_counter() - t0
audio = wavs[0]
duration_sec = len(audio) / float(sr)

ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
filename = out_name.strip() or f"tts_{ts}.wav"
if not filename.endswith(".wav"):
    filename += ".wav"

local_dir = Path("/content/outputs")
local_dir.mkdir(parents=True, exist_ok=True)
local_path = local_dir / filename
sf.write(str(local_path), audio, sr)
LAST_AUDIO_PATH = str(local_path)

print(f"Done in {elapsed:.2f}s | audio length: {duration_sec:.2f}s (sample_rate={sr})")
print(f"SAVED_LOCAL: {local_path}")

if DRIVE_MYDRIVE.is_dir():
    DRIVE_AUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    drive_path = DRIVE_AUDIO_OUT_DIR / filename
    shutil.copy2(local_path, drive_path)
    print(f"SAVED_DRIVE: {drive_path}")
