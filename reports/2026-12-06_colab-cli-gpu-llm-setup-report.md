# Google Colab CLI + 遠端 GPU 開源模型與 Google Drive 持久化研究紀錄

- **日期**：2026-12-06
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

## 5. Google Drive 標準資料夾結構規劃

所有遠端 AI 資產統一集中於 `MyDrive/Colab-AI/`，方便跨機器共用與空間清理：

```text
MyDrive/
└── Colab-AI/
    ├── models/
    │   ├── llm/
    │   │   └── unsloth--Qwen3-8B-unsloth-bnb-4bit/   # 無 symlink 實體模型目錄（已快取完成）
    │   ├── image/                                    # 預留：FLUX / SDXL 等生圖權重
    │   └── audio/                                    # 預留：Whisper / TTS 語音模型
    ├── lora/                                         # 預留：微調產出之 LoRA / Adapter 權重
    ├── datasets/                                     # 預留：訓練與評測資料集
    └── outputs/                                      # 實驗報告、產圖、語音與匯出筆記本
        └── 2026-12-06_colab-cli-gpu-llm-setup-report.md
```

---

## 6. 本機與 Antigravity 工具鏈整理

### 6.1 Antigravity 原生外掛：`colab-monitor`（MCP App）
- **位置**：`~/.gemini/config/plugins/colab-monitor/`
- **入口**：Antigravity 右側面板 `+` 選單「Colab Monitor」或左側邊欄全頁檢視
- **核心功能**：
  - 直接呼叫 `google-colab-cli` 內部 API 取得即時餘額（CU）、每小時消耗率、預估剩餘時數、可用 GPU 清單與所有活躍 VM（含孤兒節點）
  - 提供單台 **關機**、**全部關機**（兩段式防誤按確認）、**重啟 Kernel**（清 VRAM 不關機）與 **一鍵啟動新 GPU**
  - 支援手動更新與 15 / 30 / 60 秒自動定時輪詢
  - 同包內建官方 `colab-operator` skill，未來新對話可直接以自然語言操作 Colab

### 6.2 本機實驗腳本：`colab-llm-playground`
- **位置**：`./colab-llm-playground/`
- `load_model.py`：自動偵測 Drive 掛載與 `Colab-AI/models/llm/` 快取命中，支援 `MODEL_ID`、`LOAD_IN_4BIT`、`LOCAL_FILES_ONLY`、`HF_TOKEN`
- `chat.py`：重用常駐 VRAM 模型快速提問，支援 `PROMPT`、`THINKING`、`MAX_NEW_TOKENS`、`TEMPERATURE`
- `run_tests.py`：3 題標準基準測試腳本
- `README.md`：日常操作速查手冊

---

## 7. 標準日常操作流程（SOP）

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

## 8. 後續可延伸方向

1. **高階 GPU 與高吞吐引擎**：待 `L4` / `A100` 配額順暢時，測試 `vLLM` 啟動 OpenAI-compatible API 或直接原精度運行 14B–32B 模型。
2. **多模態與生圖管線**：將 FLUX / SDXL 或 Whisper 權重依同樣無 symlink 模式存入 `Colab-AI/models/image/` 與 `audio/`，產出結果直接寫入 `Colab-AI/outputs/`。
3. **Unsloth LoRA 微調實驗**：資料集放 `Colab-AI/datasets/`，微調後的 LoRA checkpoint 存入 `Colab-AI/lora/` 即可跨 session 保存。
4. **儀表板功能擴充**：未來可在 `Colab Monitor` 每台機器卡片補上「一鍵開啟 Colab 網頁 (`colab url`)」與「複製 SSH 指令」按鈕。
