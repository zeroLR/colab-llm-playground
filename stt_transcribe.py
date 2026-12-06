"""Transcribe audio files with Whisper Large-v3-Turbo on Colab GPU (Drive-cached).

Caches weights as a clean symlink-free folder under:
    /content/drive/MyDrive/Colab-AI/models/audio/openai--whisper-large-v3-turbo/

Usage:
    colab exec -s img-t4 --timeout 600 --env AUDIO_PATH=/content/outputs/qwen3_tts_demo.wav -f stt_transcribe.py
"""

import gc
import os
import shutil
import time
from pathlib import Path

import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
DRIVE_AUDIO_MODEL_DIR = DRIVE_MYDRIVE / "Colab-AI" / "models" / "audio"

STT_MODEL_ID = os.environ.get("STT_MODEL_ID", "openai/whisper-large-v3-turbo")
HF_TOKEN = os.environ.get("HF_TOKEN") or False

audio_path = os.environ.pop("AUDIO_PATH", "") or globals().get("LAST_AUDIO_PATH", "")
language = os.environ.pop("STT_LANG", "")
if not audio_path or not Path(audio_path).is_file():
    raise FileNotFoundError(
        f"Audio file not found: {audio_path!r}. Pass --env AUDIO_PATH=/path/to/file.wav"
    )

if globals().get("STT_PIPE") is None or globals().get("LOADED_STT_MODEL_ID") != STT_MODEL_ID:
    t_load = time.perf_counter()
    model_slug = STT_MODEL_ID.replace("/", "--")
    load_source = STT_MODEL_ID
    used_drive = False

    if DRIVE_MYDRIVE.is_dir():
        DRIVE_AUDIO_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        drive_model_dir = DRIVE_AUDIO_MODEL_DIR / model_slug
        ready_marker = drive_model_dir / ".colab_ai_ready"

        if ready_marker.is_file() and (drive_model_dir / "config.json").is_file():
            print(f"Cache HIT on Google Drive: {drive_model_dir}")
            load_source = str(drive_model_dir)
            used_drive = True
        else:
            print(f"Cache MISS. Downloading {STT_MODEL_ID} to local staging...")
            stage_dir = Path("/tmp/colab_ai_stt_stage") / model_slug
            if stage_dir.exists():
                shutil.rmtree(stage_dir)
            stage_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=STT_MODEL_ID,
                local_dir=str(stage_dir),
                token=HF_TOKEN,
                ignore_patterns=["*.bin", "*.msgpack", "*.h5"],
            )
            hf_meta = stage_dir / ".cache"
            if hf_meta.exists():
                shutil.rmtree(hf_meta)
            print(f"Saving clean STT model to Google Drive: {drive_model_dir} ...")
            if drive_model_dir.exists():
                shutil.rmtree(drive_model_dir)
            shutil.copytree(stage_dir, drive_model_dir, symlinks=False)
            ready_marker.write_text(f"model_id={STT_MODEL_ID}\n", encoding="utf-8")
            shutil.rmtree(stage_dir, ignore_errors=True)
            print("Saved to Google Drive!")
            load_source = str(drive_model_dir)
            used_drive = True

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    compute_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    print(f"Loading Whisper from: {load_source} (dtype={compute_dtype})...")

    stt_model = AutoModelForSpeechSeq2Seq.from_pretrained(
        load_source,
        dtype=compute_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        token=HF_TOKEN,
        local_files_only=used_drive,
    ).to(device)
    processor = AutoProcessor.from_pretrained(
        load_source,
        token=HF_TOKEN,
        local_files_only=used_drive,
    )
    STT_PIPE = pipeline(
        "automatic-speech-recognition",
        model=stt_model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        dtype=compute_dtype,
        device=device,
    )
    LOADED_STT_MODEL_ID = STT_MODEL_ID
    gc.collect()
    print(f"STT model ready in {time.perf_counter() - t_load:.1f}s")

# Read waveform via soundfile so ffmpeg is not strictly required for wav/flac
wav_data, sr = sf.read(audio_path, dtype="float32")
if wav_data.ndim > 1:
    wav_data = wav_data.mean(axis=1)
audio_dur = len(wav_data) / float(sr)

generate_kwargs = {}
if language.strip():
    generate_kwargs["language"] = language.strip()

print(f"Transcribing: {audio_path} ({audio_dur:.2f}s @ {sr}Hz)...")
t0 = time.perf_counter()
result = STT_PIPE(
    {"raw": wav_data, "sampling_rate": sr},
    return_timestamps=True,
    generate_kwargs=generate_kwargs,
)
elapsed = time.perf_counter() - t0

print(f"\n=== Transcript ({STT_MODEL_ID}) ===")
print(result["text"].strip())
if result.get("chunks"):
    print("\n--- Timestamps ---")
    for c in result["chunks"]:
        start, end = c.get("timestamp", (None, None))
        print(f"[{start}s -> {end}s] {c.get('text', '').strip()}")
print(f"\n[統計] 音檔 {audio_dur:.2f}s | 辨識耗時 {elapsed:.2f}s ({audio_dur / max(elapsed, 1e-6):.1f}x real-time)")
