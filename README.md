# Colab CLI Open-Source LLM Playground

![Colab GPU Monitor Plugin Preview](assets/colab-monitor-preview.jpg)

透過官方 `google-colab-cli` 直接從終端機控制遠端 Google Colab GPU（支援 `T4`、`L4`、`A100`、`G4`）執行開源 LLM，並內附 Antigravity 原生 **Colab GPU Monitor** 監控與一鍵關機外掛。

因為同一個 Colab session 內的 Jupyter kernel 狀態會持續保留，**模型只需載入一次到 VRAM**，後續提問直接執行 `chat.py` 即可快速回覆。

## 快速上手

> **在無頭雲端容器執行？** 若使用 **Antigravity Remote Cloud Environment**（無瀏覽器／無 OS Keyring），需改用個人 ADC 憑證搭配 `--auth=adc`，完整設定步驟與初始化腳本請見 [docs/antigravity-remote-cloud-colab-guide.md](docs/antigravity-remote-cloud-colab-guide.md)。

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
│   ├── llm/             ← unsloth--Qwen3-8B-unsloth-bnb-4bit/
│   ├── image/           ← stabilityai--stable-diffusion-xl-base-1.0/
│   └── audio/           ← Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/、openai--whisper-large-v3-turbo/
├── lora/                ← 微調產出的 LoRA 權重
├── datasets/            ← 訓練／測試資料集
└── outputs/             ← 產圖（images/）、語音（audio/）與研究報告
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

## 實測範例與作品總覽

以下皆為在 Google Colab **Tesla T4** 上透過本專案腳本實測產出（並同步快取至 `MyDrive/Colab-AI/`）：

| 類別 | 主題 / 範例 | 使用模型 | 規格與耗時 | 成品連結 |
| :--- | :--- | :--- | :---: | :--- |
| **LLM 推論** | 繁中白話解說 / Python `LRUCache` / 思考模式邏輯推理 | `Qwen/Qwen3-8B`（4-bit） | `~10 tok/s` · `5.67–6.97 GB VRAM` | [實驗報告](reports/2026-12-06_colab-cli-gpu-llm-setup-report.md) · [測試腳本](run_tests.py) |
| **LoRA 微調** | 雜亂繁中訊息 → 嚴格 6 欄位工單 JSON（極簡 1 句 Prompt） | `Qwen3-8B` + Unsloth QLoRA (`r=16`) | 訓練 `4.8m` · 純 JSON `0%→100%` · Schema `93.3%` | [train_lora.py](train_lora.py) · [eval_lora.py](eval_lora.py) · [資料集](datasets/ticket_json/) |
| **AI 生圖** | 雨夜台北夜市（35mm 電影感） | `SDXL 1.0` (`fp16`) | `1024×1024` · `30 steps` · `27.1s` | [taipei_night_market.png](assets/samples/taipei_night_market.png) |
| **AI 生圖** | 凌晨三點胖橘貓工程師迷因圖 | `SDXL 1.0` (`fp16`) | `1024×1024` · `30 steps` · `25.6s` | [cat_meme_3am.png](assets/samples/cat_meme_3am.png) |
| **像素角色** | 1986 紅白機 8-bit 復古像素騎士（原生版） | `SDXL 1.0` (`fp16`) | `1024×1024` · `30 steps` · `25.7s` | [retro_8bit_hero_raw.png](assets/samples/retro_8bit_hero_raw.png) |
| **像素角色** | 1986 紅白機 8-bit 騎士（硬核 `64×64` × 16 色網格） | `SDXL 1.0` + 網格量化 | `64×64` → `1024×1024`（Nearest） | [retro_8bit_hero_nes64.png](assets/samples/retro_8bit_hero_nes64.png) |
| **像素場景** | 中古世紀城堡與哥德教堂（近／中／遠三層景深） | `SDXL 1.0` (`fp16`) | `1280×768` · `32 steps` · `25.9s` | [pixel_medieval_scene_raw.png](assets/samples/pixel_medieval_scene_raw.png) |
| **像素場景** | 中古世紀城堡教堂（純 16-bit 超任 `256×154` × 32 色） | `SDXL 1.0` + 網格量化 | `256×154` → `1280×768`（Nearest） | [pixel_medieval_scene_16bit.png](assets/samples/pixel_medieval_scene_16bit.png) |
| **語音合成 (TTS)** | 中英混合自然人聲（`Vivian` · 溫暖親切） | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `14.88s` 音檔 · Drive 載入 `5.6s` | [qwen3_tts_demo.wav](assets/samples/qwen3_tts_demo.wav) · [tts_speak.py](tts_speak.py) |
| **語音合成 (TTS)** | 中文霸道總裁語氣（`Uncle_Fu` · 「這麼晚了還不睡覺啊，小貓咪。」） | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `4.56s` 音檔 · 耗時 `10.6s` | [ceo_kitten.wav](assets/samples/ceo_kitten.wav) |
| **語音合成 (TTS)** | 中文御姊風語氣（`Serena` · 「讓姊姊來。」） | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `1.36s` 音檔 · 耗時 `3.2s` | [oneesan_let_me.wav](assets/samples/oneesan_let_me.wav) |
| **語音合成 (TTS)** | 日文動漫女主角台詞（`Ono_Anna` · 熱血戲劇張力） | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `8.00s` 音檔 · 耗時 `18.1s` | [anime_jp_heroine.wav](assets/samples/anime_jp_heroine.wav) |
| **語音合成 (TTS)** | 韓劇經典挽留台詞（`Sohee` · 哀切微顫） | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `8.24s` 音檔 · 耗時 `18.8s` | [kdrama_kr_classic.wav](assets/samples/kdrama_kr_classic.wav) |
| **語音辨識 (STT)** | 中英混合語音轉逐字稿＋時間軸 | `openai/whisper-large-v3-turbo` | `14.88s` → `3.15s`（`4.7x` 即時） | [stt_transcribe.py](stt_transcribe.py) |

---

## 開源生圖腳本（SDXL / FLUX）

`load_image_model.py` 同樣支援 Google Drive 無 symlink 快取（存於 `MyDrive/Colab-AI/models/image/<org--repo>/`），會自動跳過重複的單檔／fp32 權重（SDXL 瘦身至約 7GB），並在 A100/L4/T4 上自動調整記憶體策略：

```bash
# 1. 安裝 Diffusers 套件
colab install -s img-t4 diffusers transformers accelerate safetensors

# 2. 載入並快取 SDXL 1.0（T4 僅佔 ~6.6GB VRAM；或省略 IMAGE_MODEL_ID 預設載入 FLUX.1-schnell）
colab exec -s img-t4 --timeout 600 \
  --env IMAGE_MODEL_ID=stabilityai/stable-diffusion-xl-base-1.0 \
  -f load_image_model.py

# 3. 生成圖片（自動同時備份至 MyDrive/Colab-AI/outputs/images/）
colab exec -s img-t4 --timeout 120 \
  --env OUT_NAME=demo.png --env WIDTH=1280 --env HEIGHT=768 --env STEPS=30 \
  --env PROMPT="16-bit retro pixel art medieval castle at dusk" \
  -f generate_image.py

# 4. 下載回本機檢視
colab download -s img-t4 /content/outputs/demo.png ./outputs/demo.png
```

---

## 開源語音腳本（Qwen3-TTS / Whisper Large-v3-Turbo）

`tts_speak.py` 與 `stt_transcribe.py` 同樣支援 Google Drive 無 symlink 快取（存於 `MyDrive/Colab-AI/models/audio/`），重開機後載入 `Qwen3-TTS` 僅需約 `5.6 秒`：

```bash
# 1. 安裝語音套件（qwen-tts 需搭配 transformers==4.57.3）
colab install -s img-t4 qwen-tts soundfile "transformers==4.57.3"
colab restart-kernel -s img-t4

# 2. 文字轉自然人聲（支援自然語言情緒指令，音檔自動備份至 Drive）
colab exec -s img-t4 --timeout 180 \
  --env TEXT="哈囉！這是由開源 Qwen3-TTS 合成的自然語音。" \
  --env SPEAKER="Vivian" \
  --env INSTRUCT="用溫暖親切、有活力的語氣說" \
  --env OUT_NAME="qwen3_tts_demo.wav" \
  -f tts_speak.py

# 3. 語音轉逐字稿＋時間軸（預設接續上一支產出的音檔，或指定 AUDIO_PATH）
colab exec -s img-t4 --timeout 600 \
  --env AUDIO_PATH="/content/outputs/qwen3_tts_demo.wav" \
  -f stt_transcribe.py

# 4. 下載合成音檔回本機試聽
colab download -s img-t4 /content/outputs/qwen3_tts_demo.wav ./outputs/qwen3_tts_demo.wav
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

## Antigravity Remote Cloud Environment（無頭雲端容器）

若希望在無頭 Linux 雲端容器（無 OS Keyring／無本機瀏覽器）直接驅動 Colab GPU，請改用**個人 Google 帳號簽發的 ADC 憑證**並全程加上全域旗標 `--auth=adc`：

1. 本機使用 `gcloud auth application-default login` 簽發含 `colaboratory` 與 `userinfo.email` 等 4 個必要 scope 的個人 ADC 憑證並轉為 Base64。
2. 於雲端環境設定 `COLAB_ADC_JSON_B64`、`GOOGLE_APPLICATION_CREDENTIALS=/home/antigravity/.config/gcloud/application_default_credentials.json`（及選填 `HF_TOKEN`）。
3. 透過 Setup Script 安裝 `google-colab-cli`、還原憑證，並以 `colab --auth=adc whoami` / `usage` 驗證。

完整設定步驟、Setup Script、無人值守防漏關技巧與常見除錯表，請參閱：[Antigravity Remote Cloud Environment 配置指引](docs/antigravity-remote-cloud-colab-guide.md)。

---

## 內附 Antigravity 外掛：`plugins/colab-monitor`

`plugins/colab-monitor/` 包含內嵌於 Antigravity 的 **Colab GPU Monitor MCP App** 原始碼（即時查看運算單位餘額、每小時扣點速率、活躍機器列表與一鍵關機／開機；每台機器另有「開啟 Colab」網頁連線與「複製 SSH」指令按鈕）。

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
