# Google Colab CLI + 遠端 GPU 開源模型與 Google Drive 持久化研究紀錄

- **日期**：2026-12-06（同日增補：生圖／語音實測、成本估算、Monitor 新功能與後續進度追蹤）
- **實驗環境**：macOS（本機控制端）+ Google Colab 遠端 GPU Runtime + Antigravity MCP App
- **工具版本**：`google-colab-cli 0.8.1`、`uv 0.9.21`、Python `3.13.16`（遠端 VM）、PyTorch `2.14.1+cu130`

---

## 1. 研究目標與整體架構

建立一套「**本機終端／Antigravity 直接驅動遠端 Colab GPU**」的開發與實驗工作流，解決傳統瀏覽器操作 Colab 的痛點，並達成三個核心目標：

1. **無頭 CLI 驅動與常駐 VRAM**：透過 `google-colab-cli` 在本機寫程式、遠端 GPU 執行，利用常駐 Jupyter kernel 讓大型模型只需載入 VRAM 一次即可重複秒回推論。
2. **即時成本監控與防忘記關機**：打造原生內嵌於 Antigravity 的 **Colab GPU Monitor MCP App Plugin**，即時監看運算單位餘額、每小時費率與所有活躍 VM（含孤兒節點），支援兩段式確認一鍵關機。
3. **Google Drive 模型持久化**：規劃統一的 `MyDrive/Colab-AI/` 目錄架構，讓重開新機器後無需重下數十 GB 權重，直接離線讀取快取。

---

## 2. Colab 帳號資源與硬體實測

| 項目 | 實測結果 |
| :--- | :--- |
| 帳號可用 GPU | `T4`、`L4`、`A100`、`G4`（`H100` 目前無資格） |
| 帳號可用 TPU | `V5E1`、`V6E1` |
| 實測 T4 規格 | NVIDIA Tesla T4 · `14.6 GB VRAM` (`15360 MiB`) · Driver `580.82.07` |
| 實測 T4 磁碟 | `/content` 可用 `235.6 GB`（暫存型，關機清空） |
| T4 實際費率 | **`1.32` 運算單位 / 小時**（開機即計費，閒置照常扣點，直到手動 `stop` 或被 Google 閒置回收） |
| 資源調度觀察 | 實驗當下 `L4` 連續 3 次回傳 `HTTP 503`（節點暫時滿載）；`T4` 皆於 3–12 秒內穩定取得 |

---

## 3. 開源 LLM 推論實測（Qwen3-8B on Tesla T4）

使用 `transformers` + `accelerate` + `bitsandbytes` 在 T4 上以 4-bit 量化實測 `Qwen/Qwen3-8B`（自動偵測 T4 不支援原生 `bf16`，改採原生加速的 `float16` 計算精度）。

### 3.1 推論品質與速度基準

| 測試項目 | 模式 | 生成 Token 數 | 耗時 | 速度 | 結果觀察 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 1. 繁中技術白話解說（4-bit NF4） | 一般模式 (`thinking=False`) | 71 | 8.51s | `8.3 tok/s` | 語句流暢精簡，但出現輕微事實偏差（將 16-bit 誤述為 8-bit） |
| 2. Python `LRUCache` 類別實作 | 一般模式 (`thinking=False`) | 200 | 19.66s | `10.2 tok/s` | 主程式完全正確，但自寫範例的最後一行預期輸出註解有邊界疏漏 |
| 3. 三箱水果錯標邏輯推理題 | 思考模式 (`thinking=True`) | 453 | 44.79s | `10.1 tok/s` | 在 `<think>` 內完整逐步排除推導，答案與邏輯 **100% 正確** |

> **小結**：8B 等級模型在 T4 上穩定維持約 `10 tok/s`，VRAM 僅佔 `5.67–6.97 GB / 14.6 GB`；遇到需要嚴謹邏輯或邊界檢查的題目，開啟 Qwen3 的 `enable_thinking=True` 能顯著提升正確率。

---

## 4. Google Drive 模型持久化實測與關鍵踩坑紀錄

### 4.1 載入速度對比

| 載入方式 | 模型來源 | 磁碟 / Drive 佔用 | 總耗時 | 備註 |
| :--- | :--- | :---: | :---: | :--- |
| 網路重載原版 + 現場 4-bit 量化 | `Qwen/Qwen3-8B` | 暫存 ~16 GB | `269.4 s` | 每次重開機皆須重載 |
| 首次下載預量化 4-bit 並同步進 Drive | `unsloth/Qwen3-8B-unsloth-bnb-4bit` | Drive ~7.0 GB | `200.5 s` | 含本機下載 + 寫入 Drive + 載入 VRAM |
| **Google Drive 純離線直讀（Cache HIT）** | `MyDrive/Colab-AI/models/llm/...` | Drive ~7.0 GB | **`33.1 s`** | **`LOCAL_FILES_ONLY=1`，0 網路下載，提速 8.1 倍** |

### 4.2 實測發現的 3 個關鍵踩坑與解法

1. **踩坑 1：Google Drive（DriveFS / FUSE）不支援 POSIX Symlink**
   - **現象**：直接把 `HF_HOME` 設在 Google Drive 時，Hugging Face 的 `hub/models--*/snapshots/*` 會建立指往 `../../blobs/` 的相對軟連結；離線重載時 `tokenizer.json` 讀成空檔並拋出 `JSONDecodeError`。
   - **解法**：改採「**兩段式無 Symlink 實體檔案快取**」——首次下載先用 `snapshot_download(..., local_dir=...)` 下載到 Colab 本機高速暫存 `/tmp/colab_ai_stage/`，刪除 `.cache` 後以 `shutil.copytree(..., symlinks=False)` 同步成純實體檔案存進 `MyDrive/Colab-AI/models/llm/<org--repo>/`，並寫入 `.colab_ai_ready` 完成標記。既徹底避開 DriveFS 限制，在 Drive 網頁上也清晰可管理。

2. **踩坑 2：常駐 Kernel 內的 `--env` 環境變數殘留**
   - **現象**：`colab exec --env LOCAL_FILES_ONLY=1` 是在同一個 IPython kernel 中寫入 `os.environ`，下一次沒傳該參數時舊值仍會殘留。
   - **解法**：在 `load_model.py` 中對單次控制旗標改用 `os.environ.pop("LOCAL_FILES_ONLY", "0")` 與 `os.environ.pop("LOAD_IN_4BIT", "0")`，避免狀態污染後續呼叫。

3. **踩坑 3：無頭模式下的 Colab Vault 超時與 30 秒靜默超時**
   - **現象**：未提供 `HF_TOKEN` 時 `huggingface_hub` 會嘗試向 Colab UI Vault 請求密鑰並卡住等待超時；下載大檔時 `colab exec` 預設 30 秒無輸出會拋出 `TimeoutError`。
   - **解法**：無 Token 時顯式傳入 `token=False`；載入大檔指令一律加上 `--timeout 600`。

---

## 5. 多模態管線實測（生圖 / 語音，Tesla T4）

生圖與語音腳本沿用第 4 節的「無 symlink 實體檔案快取」模式，權重分別存入 `Colab-AI/models/image/` 與 `Colab-AI/models/audio/`，產出同步備份至 `Colab-AI/outputs/images/` 與 `outputs/audio/`。

### 5.1 AI 生圖（`load_image_model.py` + `generate_image.py`）

| 主題 | 模型 | 規格 | 耗時 |
| :--- | :--- | :---: | :---: |
| 雨夜台北夜市（35mm 電影感） | `SDXL 1.0` (`fp16`) | `1024×1024` · `30 steps` | `27.1 s` |
| 凌晨三點胖橘貓工程師迷因圖 | `SDXL 1.0` (`fp16`) | `1024×1024` · `30 steps` | `25.6 s` |
| 8-bit 紅白機像素騎士 | `SDXL 1.0` (`fp16`) | `1024×1024` · `30 steps` | `25.7 s` |
| 中古世紀城堡教堂（三層景深） | `SDXL 1.0` (`fp16`) | `1280×768` · `32 steps` | `25.9 s` |

- SDXL 在 T4 上約佔 `6.6 GB VRAM`；載入腳本自動略過重複的單檔 / fp32 權重，Drive 佔用瘦身至約 `7 GB`。
- 硬核像素風另以「生成 → 縮至 `64×64` / `256×154` 網格 → 16 / 32 色量化 → Nearest 放大」後處理，取得真正的 8-bit / 16-bit 像素感。
- **尚未實測**：`load_image_model.py` 預設模型 `FLUX.1-schnell`（Drive 目前僅快取 SDXL）。

### 5.2 語音合成與辨識（`tts_speak.py` / `stt_transcribe.py`）

| 項目 | 模型 | 音檔長度 | 耗時 | 即時倍率 |
| :--- | :--- | :---: | :---: | :---: |
| TTS 中英混合（`Vivian`） | `Qwen3-TTS-12Hz-0.6B-CustomVoice` | `14.88 s` | Drive 載入 `5.6 s` | — |
| TTS 中文霸道總裁（`Uncle_Fu`） | 同上 | `4.56 s` | `10.6 s` | `0.43x` |
| TTS 中文御姊（`Serena`） | 同上 | `1.36 s` | `3.2 s` | `0.43x` |
| TTS 日文動漫（`Ono_Anna`） | 同上 | `8.00 s` | `18.1 s` | `0.44x` |
| TTS 韓劇台詞（`Sohee`） | 同上 | `8.24 s` | `18.8 s` | `0.44x` |
| STT 中英混合逐字稿＋時間軸 | `whisper-large-v3-turbo` | `14.88 s` | `3.15 s` | **`4.7x`** |

> **小結**：Qwen3-TTS 0.6B 在 T4 上約需 `2.3 秒`運算才能產出 `1 秒`語音（尚未達即時），但支援自然語言情緒指令與中日韓多語；Whisper Turbo 則以 `4.7 倍`即時速度完成辨識。

### 5.3 套件版本注意事項

- `qwen-tts` 需搭配 `transformers==4.57.3`，安裝後需 `colab restart-kernel` 才會生效；這會覆蓋同一 session 先前安裝的 `transformers` 版本。
- **建議**：LLM（`load_model.py`）與 TTS 盡量使用不同 session，或切換用途時重新 `colab install` 對應版本並重啟 kernel，避免版本互相污染。

---

## 6. 成本估算（T4 · `1.32 CU / 小時`）

以第 2–5 節的實測耗時換算純 GPU 運算成本（不含開機、安裝套件與閒置時間）：

| 任務 | 實測基準 | 單位成本 | 1 CU 約可完成 |
| :--- | :--- | :---: | :---: |
| LLM 生成（Qwen3-8B 4-bit） | `~10 tok/s` | `~0.037 CU / 1k tokens` | `~27k tokens` |
| LLM 冷載入（網路重下 + 現場量化） | `269.4 s` | `~0.099 CU / 次` | `~10 次` |
| LLM 熱載入（Drive Cache HIT） | `33.1 s` | `~0.012 CU / 次` | `~82 次` |
| SDXL 生圖 `1024×1024` · `30 steps` | `~26 s / 張` | `~0.0095 CU / 張` | `~105 張` |
| Qwen3-TTS 語音合成 | `~2.3 s / 每秒語音` | `~0.051 CU / 每分鐘語音` | `~20 分鐘語音` |
| Whisper Turbo 語音辨識 | `4.7x 即時` | `~0.0047 CU / 每分鐘音檔` | `~3.5 小時音檔` |

> **關鍵觀察**：實際推論成本極低，**真正的成本大宗是「開著沒用」的閒置時間**——閒置 1 小時（`1.32 CU`）就相當於生成約 3.6 萬 tokens 或 140 張 SDXL 圖。因此「用完立刻關機」與「閒置自動提醒／關機」的價值遠高於推論本身的優化。

---

## 7. Google Drive 標準資料夾結構（現況）

所有遠端 AI 資產統一集中於 `MyDrive/Colab-AI/`，方便跨機器共用與空間清理：

```text
MyDrive/
└── Colab-AI/
    ├── models/
    │   ├── llm/
    │   │   └── unsloth--Qwen3-8B-unsloth-bnb-4bit/        # ✅ 已快取
    │   ├── image/
    │   │   └── stabilityai--stable-diffusion-xl-base-1.0/ # ✅ 已快取（FLUX 尚未快取）
    │   └── audio/
    │       ├── Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/     # ✅ 已快取
    │       └── openai--whisper-large-v3-turbo/            # ✅ 已快取
    ├── lora/                                              # ⏳ 空：待 LoRA 微調實驗
    ├── datasets/                                          # ⏳ 空：待評測集 / 訓練資料
    ├── outputs/
    │   ├── images/                                        # 生圖產出備份
    │   ├── audio/                                         # TTS 產出備份
    │   ├── 2026-12-06_colab-cli-gpu-llm-setup-report.md
    │   └── 2026-12-06_antigravity-remote-cloud-colab-guide.md
    └── cache/huggingface/{hub,xet}/                       # ⚠️ 早期將 HF_HOME 設於 Drive 的殘留（見踩坑 1），確認無用後可刪除
```

---

## 8. 本機與 Antigravity 工具鏈整理

### 8.1 Antigravity 原生外掛：`colab-monitor`（MCP App）
- **位置**：`~/.gemini/config/plugins/colab-monitor/`
- **入口**：Antigravity 右側面板 `+` 選單「Colab Monitor」或左側邊欄全頁檢視
- **核心功能**：
  - 直接呼叫 `google-colab-cli` 內部 API 取得即時餘額（CU）、每小時消耗率、預估剩餘時數、可用 GPU 清單與所有活躍 VM（含孤兒節點）
  - 提供單台 **關機**、**全部關機**（兩段式防誤按確認）、**重啟 Kernel**（清 VRAM 不關機）與 **一鍵啟動新 GPU**
  - 每台機器卡片新增 **「開啟 Colab」**（等同 `colab url`，以 Colab 網頁直接連上該 VM，孤兒節點亦可用）與 **「複製 SSH」**（產生 `colab ssh -s <name>` 指令；非預設認證時自動帶上 `--auth=adc`，僅限本機已追蹤的 session）
  - 支援手動更新與 15 / 30 / 60 秒自動定時輪詢
  - 同包內建官方 `colab-operator` skill，未來新對話可直接以自然語言操作 Colab

### 8.2 本機實驗腳本：`colab-llm-playground`
- **位置**：`./colab-llm-playground/`
- `load_model.py`：自動偵測 Drive 掛載與 `Colab-AI/models/llm/` 快取命中，支援 `MODEL_ID`、`LOAD_IN_4BIT`、`LOCAL_FILES_ONLY`、`HF_TOKEN`
- `chat.py`：重用常駐 VRAM 模型快速提問，支援 `PROMPT`、`THINKING`、`MAX_NEW_TOKENS`、`TEMPERATURE`
- `run_tests.py`：3 題標準基準測試腳本
- `load_image_model.py` / `generate_image.py`：SDXL / FLUX 載入（Drive 快取）與生圖，產出自動備份至 `outputs/images/`
- `tts_speak.py` / `stt_transcribe.py`：Qwen3-TTS 語音合成與 Whisper Turbo 逐字稿（Drive 快取），音檔自動備份至 `outputs/audio/`
- `docs/antigravity-remote-cloud-colab-guide.md`：無頭雲端容器以 ADC（`--auth=adc`）驅動 Colab 的設定指引
- `README.md`：日常操作速查手冊

---

## 9. 標準日常操作流程（SOP）

```bash
# 1. 開機（或在 Antigravity 的 Colab Monitor 面板一鍵啟動）
colab new -s llm-t4 --gpu T4

# 2. 掛載 Google Drive（跳出授權頁點允許後按 Enter）
colab drivemount -s llm-t4

# 3. 安裝套件（使用 uv，約 15–20 秒）
colab install -s llm-t4 transformers accelerate bitsandbytes

# 4. 從 Google Drive 快取秒載模型（已快取僅需 ~33 秒）
cd colab-llm-playground
colab exec -s llm-t4 --timeout 600 -f load_model.py

# 5. 提問測試（模型常駐 VRAM，不用重載）
colab exec -s llm-t4 --env PROMPT="你好，請自我介紹" -f chat.py
colab exec -s llm-t4 --env PROMPT="解這題邏輯題..." --env THINKING=1 -f chat.py

# 6. 用完務必關機停止扣點（或在 Colab Monitor 點「關機」）
colab stop -s llm-t4
```

---

## 10. 後續延伸方向與進度追蹤

| # | 方向 | 狀態 | 說明 |
| :---: | :--- | :---: | :--- |
| 1 | 高階 GPU 與高吞吐引擎（`L4` / `A100` + `vLLM` OpenAI-compatible API、原精度 14B–32B） | ⏳ 未開始 | 需等 `L4` / `A100` 配額順暢 |
| 2 | 多模態與生圖管線（Drive 快取 + 輸出至 `outputs/`） | ✅ 大致完成 | SDXL、Qwen3-TTS、Whisper 已完成（見第 5 節）；**FLUX.1-schnell 尚未實測** |
| 3 | Unsloth LoRA 微調（`datasets/` → `lora/`） | ⏳ 未開始 | `datasets/`、`lora/` 目前為空 |
| 4 | 儀表板擴充：「開啟 Colab 網頁」與「複製 SSH 指令」按鈕 | ✅ 已完成 | 見 8.1 |

### 10.1 新增待辦（依本次回顧整理）

1. **小型評測集**：Qwen3-8B 在 3 題基準中即出現事實偏差（16-bit 誤述為 8-bit），建議建立 20–50 題繁中知識 / 程式 / 推理評測集放入 `datasets/`，作為換模型與 LoRA 前後比較的固定基準（需 GPU）。
2. **閒置自動提醒 / 關機**：依第 6 節，閒置成本遠高於推論成本；可在 Colab Monitor 加入「GPU 閒置 N 分鐘或餘額低於門檻時提醒並自動 `stop`」。
3. **語音對話 Demo**：Whisper（聽）→ Qwen3-8B（想）→ Qwen3-TTS（說）三者皆已快取，可串成端到端語音助理（需 GPU；注意 5.3 版本衝突）。
4. **跨 GPU 成本效益比較**：於 `L4` / `A100` 重跑第 3、5 節基準，比較「每 1k tokens / 每張圖」的 CU 成本，找出最划算機型（需 GPU）。
5. **Drive 空間清理**：確認 `Colab-AI/cache/huggingface/` 為早期殘留後刪除。
