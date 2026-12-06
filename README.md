# Colab CLI Open-Source LLM Playground

![Colab GPU Monitor Plugin Preview](assets/colab-monitor-preview.jpg)

透過官方 `google-colab-cli` 直接從終端機控制遠端 Google Colab GPU（支援 `T4`、`L4`、`A100`、`G4`）執行開源 LLM，並內附 Antigravity 原生 **Colab GPU Monitor** 監控與一鍵關機外掛。

因為同一個 Colab session 內的 Jupyter kernel 狀態會持續保留，**模型只需載入一次到 VRAM**，後續提問直接執行 `chat.py` 即可快速回覆。

## 快速上手

### 1. 開啟 GPU Session
省配額（T4 15GB VRAM，搭配 4-bit 量化）：
```bash
colab new -s llm-t4 --gpu T4
```
或較大 VRAM（L4 24GB / A100 40GB）：
```bash
colab new -s llm-l4 --gpu L4
```

### 2. 掛載 Google Drive（模型下載一次後免重載）
在終端機執行一次掛載，把 Google Drive 掛到 `/content/drive`：
```bash
colab drivemount -s llm-t4
```
掛載完成後，`load_model.py` 會**自動初始化並使用**以下無 symlink 的乾淨 Drive 資料夾結構（直接相容 DriveFS，且在 Google Drive 網頁上一目了然）：
```text
MyDrive/Colab-AI/
├── models/
│   ├── llm/             ← 已下載的 LLM 實體目錄（如 unsloth--Qwen3-8B-unsloth-bnb-4bit/）
│   ├── image/           ← 生圖 Checkpoint
│   └── audio/           ← 語音模型
├── lora/                ← 微調產出的 LoRA 權重
├── datasets/            ← 訓練／測試資料集
└── outputs/             ← 產圖、語音與匯出筆記本
```

### 3. 安裝必要套件（新開 session 執行一次即可）
```bash
colab install -s llm-t4 transformers accelerate bitsandbytes
```

### 4. 載入開源模型到 GPU VRAM
預設使用預量化 4-bit 版 `unsloth/Qwen3-8B-unsloth-bnb-4bit`（佔約 7.0GB Drive 空間、6.97GB VRAM，不需加 `LOAD_IN_4BIT=1`）：
```bash
colab exec -s llm-t4 --timeout 600 -f load_model.py
```

若想載入官方原版 16-bit 模型（於 T4 上現場 4-bit 量化，約佔 16GB Drive 空間）：
```bash
colab exec -s llm-t4 --timeout 600 --env MODEL_ID=Qwen/Qwen3-8B --env LOAD_IN_4BIT=1 -f load_model.py
```

若在 L4 / A100 上可直接原精度（`bfloat16`）載入：
```bash
colab exec -s llm-l4 --timeout 600 --env MODEL_ID=Qwen/Qwen3-8B -f load_model.py
```

若要切換其他模型或使用受限模型（例如 `google/gemma-3-12b-it`、`meta-llama/Llama-3.1-8B-Instruct`），傳入 `--env MODEL_ID=...` 與 `--env HF_TOKEN=hf_xxx` 即可。

### 5. 快速提問（直接重用 VRAM 中的模型）
一般對話模式：
```bash
colab exec -s llm-t4 \
  --env PROMPT="請用繁體中文比較 LoRA 與 Full Fine-tuning 的差異" \
  -f chat.py
```

開啟 Qwen3 思考（Reasoning）模式：
```bash
colab exec -s llm-t4 \
  --env PROMPT="有 3 個箱子分別標示蘋果、橘子、混合，但三個標籤全都是錯的，只能從其中一箱抽出一顆水果，怎麼確定全部箱子的內容？" \
  --env THINKING=1 \
  --env MAX_NEW_TOKENS=1024 \
  -f chat.py
```

### 6. 用完務必關閉 Session（避免持續扣運算單位！）
```bash
colab stop -s llm-t4
```

查看目前活躍 session 與剩餘運算單位：
```bash
colab sessions
colab usage
```

---

## 實測 Benchmark：Google Drive 掛載快取 vs 無快取重載

測試環境：Google Colab **Tesla T4（14.6 GB VRAM）** · PyTorch `2.14.1+cu130` · Qwen3-8B（4-bit）

| 載入模式 | 使用模型 | 網路下載 | 載入耗時 | VRAM 佔用 | 相對加速 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 無 Drive 快取（每次重開機重下 + 現場 4-bit 量化） | `Qwen/Qwen3-8B` | ~16 GB（每次） | `269.4 s` | `5.67 GB` | `1.0x` |
| 首次建立 Drive 快取（下載至暫存 + 同步至 Drive + 載入） | `unsloth/Qwen3-8B-unsloth-bnb-4bit` | ~7.0 GB（僅首次） | `200.5 s` | `6.97 GB` | `1.3x` |
| **掛載 Drive 離線直讀（Cache HIT，`LOCAL_FILES_ONLY=1`）** | `MyDrive/Colab-AI/models/llm/...` | **0 B（免重載）** | **`33.1 s`** | `6.97 GB` | **`8.1x`** |

> **設計說明**：Google Drive FUSE（DriveFS）不支援 POSIX symlink，直接將 `HF_HUB_CACHE` 指到 Drive 會導致 `tokenizer.json` 軟連結失效報錯。`load_model.py` 因此改採無 symlink 的實體檔案目錄（`MyDrive/Colab-AI/models/llm/<org--repo>/`），兼顧離線直讀穩定性與 Drive 空間管理。完整實驗紀錄見 [reports/2026-12-06_colab-cli-gpu-llm-setup-report.md](reports/2026-12-06_colab-cli-gpu-llm-setup-report.md)。

---

## 內附 Antigravity 外掛：`plugins/colab-monitor`

`plugins/colab-monitor/` 包含內嵌於 Antigravity 的 **Colab GPU Monitor MCP App** 原始碼（即時查看運算單位餘額、每小時扣點速率、活躍機器列表與一鍵關機／開機）。

在新電腦上重建並安裝外掛：
```bash
cp -R plugins/colab-monitor ~/.gemini/config/plugins/colab-monitor
uv sync --directory ~/.gemini/config/plugins/colab-monitor/server
npm --prefix ~/.gemini/config/plugins/colab-monitor/ui install
npm --prefix ~/.gemini/config/plugins/colab-monitor/ui run build
mkdir -p ~/.gemini/config/plugins/colab-monitor/skills/colab-operator
colab skill > ~/.gemini/config/plugins/colab-monitor/skills/colab-operator/SKILL.md
```
完成後即可於 Antigravity 右側面板 `+` 選單或左側邊欄開啟 **Colab Monitor**。
