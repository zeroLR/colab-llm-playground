"""Run a 3-question benchmark suite against the resident model on Colab."""

import time
import torch

if "MODEL" not in globals() or globals()["MODEL"] is None:
    raise RuntimeError("No model loaded in kernel yet. Run load_model.py first.")

TESTS = [
    {
        "title": "測試 1：繁中技術白話解說（一般模式）",
        "prompt": "請用白話文在 4 句話內解釋什麼是 4-bit 量化（NF4），以及為什麼原本 16GB 的 8B 模型量化後只要約 5.7GB VRAM？",
        "thinking": False,
        "max_new_tokens": 256,
        "temperature": 0.6,
    },
    {
        "title": "測試 2：Python 程式碼實作（一般模式）",
        "prompt": "請用 Python 寫一個精簡的 LRUCache 類別（使用 OrderedDict，支援 get 與 put，容量滿時淘汰最久未用），並附上 3 行使用範例。",
        "thinking": False,
        "max_new_tokens": 320,
        "temperature": 0.3,
    },
    {
        "title": "測試 3：邏輯推理（Qwen3 思考模式 thinking=True）",
        "prompt": "有 3 個箱子分別標示「蘋果」、「橘子」、「混合」，但三個標籤全部都貼錯了。你只能從其中一個箱子裡盲抽出一顆水果，請問要從哪一箱抽？請簡潔說明如何推出全部三箱的內容。",
        "thinking": True,
        "max_new_tokens": 640,
        "temperature": 0.6,
    },
]

for idx, test in enumerate(TESTS, 1):
    messages = [
        {"role": "system", "content": "你是一位精簡、準確且善用繁體中文的 AI 助手。"},
        {"role": "user", "content": test["prompt"]},
    ]
    text = TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=test["thinking"],
    )
    inputs = TOKENIZER([text], return_tensors="pt").to(MODEL.device)
    input_len = inputs["input_ids"].shape[1]

    t0 = time.perf_counter()
    with torch.inference_mode():
        output_ids = MODEL.generate(
            **inputs,
            max_new_tokens=test["max_new_tokens"],
            do_sample=True,
            temperature=test["temperature"],
            top_p=0.9,
        )
    elapsed = time.perf_counter() - t0
    new_tokens = output_ids[0][input_len:]
    reply = TOKENIZER.decode(new_tokens, skip_special_tokens=True).strip()
    tps = len(new_tokens) / max(elapsed, 1e-6)

    print(f"\n==================== {test['title']} ====================")
    print(reply)
    print(f"[統計] {len(new_tokens)} tokens | {elapsed:.2f}s | {tps:.1f} tok/s")
