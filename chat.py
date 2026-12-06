"""Run inference against the model already resident in the persistent Colab kernel.

Usage:
    colab exec -s llm-l4 --env PROMPT="用三句話解釋什麼是注意力機制" -f chat.py
    colab exec -s llm-l4 --env PROMPT="17 * 23 + 45 = ?" --env THINKING=1 -f chat.py
"""

import os
import time
import torch

if "MODEL" not in globals() or globals()["MODEL"] is None:
    raise RuntimeError("No model loaded in kernel yet. Run load_model.py first.")

prompt = os.environ.get("PROMPT", "你好！請用繁體中文簡短介紹你自己，並說明你目前跑在什麼樣的推論流程中。")
system_prompt = os.environ.get("SYSTEM_PROMPT", "你是一位精簡且專業的繁體中文 AI 助手。")
max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "512"))
temperature = float(os.environ.get("TEMPERATURE", "0.7"))
thinking = os.environ.get("THINKING", "0") == "1"

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": prompt},
]

template_kwargs = {
    "tokenize": False,
    "add_generation_prompt": True,
}
# Qwen3 supports enable_thinking; gracefully fall back for models without that kwarg
try:
    text = TOKENIZER.apply_chat_template(
        messages,
        enable_thinking=thinking,
        **template_kwargs,
    )
except TypeError:
    text = TOKENIZER.apply_chat_template(messages, **template_kwargs)

inputs = TOKENIZER([text], return_tensors="pt").to(MODEL.device)
input_len = inputs["input_ids"].shape[1]

t0 = time.perf_counter()
with torch.inference_mode():
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
    }
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.9

    output_ids = MODEL.generate(**inputs, **gen_kwargs)

elapsed = time.perf_counter() - t0
new_tokens = output_ids[0][input_len:]
response = TOKENIZER.decode(new_tokens, skip_special_tokens=True).strip()
tok_per_sec = len(new_tokens) / max(elapsed, 1e-6)

print(f"=== Model: {LOADED_MODEL_ID} (thinking={thinking}) ===")
print(response)
print(f"\n--- {len(new_tokens)} tokens in {elapsed:.2f}s ({tok_per_sec:.1f} tok/s) ---")
