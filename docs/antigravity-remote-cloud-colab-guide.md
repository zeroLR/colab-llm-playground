# Antigravity Remote Cloud Environment 執行 Colab GPU 工作流配置指引

- **適用對象**：在 Antigravity Remote Cloud Environment（無頭 Linux 容器）驅動 Google Colab 遠端 GPU 執行開源模型（LLM / 生圖 / 語音）
- **公開腳本 Repo**：`https://github.com/zeroLR/colab-llm-playground`
- **Google Drive 模型快取根目錄**：`MyDrive/Colab-AI/`

---

## 1. 與本機 Mac 執行的關鍵差異

| 項目 | 本機 Mac | Antigravity Remote Cloud Environment（無頭 Linux） |
| :--- | :--- | :--- |
| **Colab CLI 認證** | `--auth=oauth2`（Token 存於 macOS Keychain） | **無 OS Keyring**，改用 **`--auth=adc`** 搭配 ADC JSON 憑證 |
| **容器使用者** | 本機使用者 | 非 root 使用者 `antigravity`（`HOME=/home/antigravity`） |
| **Repo 拉取** | 本機目錄 / SSH | Repo 已公開，直接 `git clone https://github.com/zeroLR/colab-llm-playground.git`（免額外 GitHub Token，僅 push 時才需認證） |
| **容器生命週期** | 工具長期保留 | 每次新開雲端環境需透過 **Setup Script** 自動裝 `uv`、`google-colab-cli` 並還原憑證 |
| **Google Drive 掛載** | 終端彈出瀏覽器授權 | 互動對話仍可用 `colab --auth=adc drivemount`（印出連結由本機瀏覽器點擊確認）；無人值守排程則改用 `HF_TOKEN` 或 GCS |

---

## 2. 事前準備（僅需在本機執行一次）

> **重要提醒**：Google Colab 的運算單位（Compute Units）與 Pro 配額綁定在**個人 Google 帳號**上，**不可使用 GCP Service Account 金鑰**，必須簽發個人帳號的 ADC 憑證（`type: authorized_user`）。

### 步驟 2.1：在本機安裝 `gcloud` 並簽發 4 個必要 Scope 的 ADC 憑證
```bash
# macOS（如尚未安裝 gcloud）
brew install --cask gcloud-cli

# 簽發同時支援 Colab 後端與使用者身分的 ADC 憑證
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```
> 4 個 scope 缺一不可：`colaboratory` 與 `userinfo.email` 為 `colab.research.google.com` 必驗項目（缺少會回傳 `401`）；`openid` 與 `cloud-platform` 為 `gcloud` 強制要求。

### 步驟 2.2：將 ADC 憑證轉為 Base64 字串（準備存入雲端 Secret）
```bash
base64 -i ~/.config/gcloud/application_default_credentials.json | tr -d '\n'
```
複製輸出的單行 Base64 字串（**切勿提交到任何 Git Repo**）。

---

## 3. Antigravity Remote Cloud Environment 配置

### 3.1 Secrets / 環境變數設定
在雲端環境的 **Settings > Environment**（Secrets / Environment Variables）介面加入以下變數：

| 變數名稱 | 建議值 / 來源 | 說明 |
| :--- | :--- | :--- |
| `COLAB_ADC_JSON_B64` *(Secret)* | 步驟 2.2 產出的 Base64 字串 | 啟動時還原為 ADC 憑證檔 |
| `GOOGLE_APPLICATION_CREDENTIALS` | `/home/antigravity/.config/gcloud/application_default_credentials.json` | 讓 `colab --auth=adc` 自動讀取憑證。**注意**：Antigravity Remote Cloud 容器以非 root 使用者 `antigravity` 執行，切勿填 `/root/...` |
| `HF_TOKEN` *(選填 Secret)* | 免費 Hugging Face Read Token | 加速 HF 下載並解鎖 Gemma / Llama / FLUX 等受限模型 |

### 3.2 容器初始化腳本（Setup / Init Script）
在 Remote Cloud Environment 的初始化腳本（或新開容器時）執行以下內容：

```bash
#!/usr/bin/env bash
set -euo pipefail

# 1. 安裝 uv（若未內建）與 google-colab-cli
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv tool install --upgrade google-colab-cli

# 2. 從 Secret 還原個人 ADC 憑證（權限限制為 600）
if [ -n "${COLAB_ADC_JSON_B64:-}" ]; then
  mkdir -p "$HOME/.config/gcloud"
  printf '%s' "$COLAB_ADC_JSON_B64" | base64 -d > "$HOME/.config/gcloud/application_default_credentials.json"
  chmod 600 "$HOME/.config/gcloud/application_default_credentials.json"
fi

# 3. 取得公開腳本 Repo（若工作區尚未 clone）
if [ ! -d "$HOME/colab-llm-playground" ]; then
  git clone https://github.com/zeroLR/colab-llm-playground.git "$HOME/colab-llm-playground"
fi

# 4. 安裝官方 colab-operator skill（讓雲端 Agent 自動懂所有 colab CLI 操作）
mkdir -p "$HOME/.gemini/config/skills/colab-operator"
colab skill > "$HOME/.gemini/config/skills/colab-operator/SKILL.md"

# 5. 驗證認證與 Scopes 是否生效（唯讀檢查，不開機不扣點）
colab --auth=adc whoami
colab --auth=adc usage
```

### 3.3 選配：在雲端環境同步啟用 Colab GPU Monitor 外掛
若希望在 Remote Cloud Environment 也使用側邊欄監控儀表板：
1. 在 `plugins/colab-monitor/server/server.py` 的 `_fresh_state()` 內支援環境變數切換 ADC：
   ```python
   if os.environ.get("COLAB_CLI_AUTH", "").lower() == "adc":
       st.auth_provider = AuthProvider.ADC
   ```
2. 在雲端環境設定 `COLAB_CLI_AUTH=adc`，並於 Setup Script 補上建置步驟：
   ```bash
   cp -R "$HOME/colab-llm-playground/plugins/colab-monitor" "$HOME/.gemini/config/plugins/colab-monitor"
   uv sync --directory "$HOME/.gemini/config/plugins/colab-monitor/server"
   npm --prefix "$HOME/.gemini/config/plugins/colab-monitor/ui" install
   npm --prefix "$HOME/.gemini/config/plugins/colab-monitor/ui" run build
   ```

---

## 4. 雲端容器日常執行速查（全程帶 `--auth=adc`）

> 提醒：`--auth=adc` 是全域旗標，必須放在子指令（`usage` / `new` / `exec` / `stop`）**前面**。

```bash
export PATH="$HOME/.local/bin:$PATH"

# 檢查帳號身分、餘額與活躍機器
colab --auth=adc whoami
colab --auth=adc usage
colab --auth=adc sessions

# 1. 啟動 GPU 機器（T4 最穩定且省點數，約 1.32 CU/hr；有配額時可改 L4 / A100 / G4）
colab --auth=adc new -s work-t4 --gpu T4

# 2.（選用）掛載 Google Drive（直接複用 MyDrive/Colab-AI/ 已快取模型）
#    執行後終端會印出授權連結 -> 用自己電腦瀏覽器點「允許」-> 回到對話/終端按 Enter
#    若略過此步，腳本會自動透過 HF_TOKEN 直接從 Hugging Face 高速下載
colab --auth=adc drivemount -s work-t4

# 3A. 跑開源 LLM（命中 Drive 快取約 33 秒載入 Qwen3-8B；無 Drive 直載約 100 秒）
colab --auth=adc install -s work-t4 transformers accelerate bitsandbytes
colab --auth=adc exec -s work-t4 --timeout 600 --env "HF_TOKEN=${HF_TOKEN:-}" -f load_model.py
colab --auth=adc exec -s work-t4 --timeout 120 --env PROMPT="你好，簡短自我介紹" -f chat.py

# 3B. 跑開源生圖（命中 Drive 快取直讀 SDXL 1.0 fp16）
colab --auth=adc install -s work-t4 diffusers transformers accelerate safetensors
colab --auth=adc exec -s work-t4 --timeout 600 \
  --env "HF_TOKEN=${HF_TOKEN:-}" \
  --env IMAGE_MODEL_ID=stabilityai/stable-diffusion-xl-base-1.0 \
  -f load_image_model.py
colab --auth=adc exec -s work-t4 --timeout 120 \
  --env OUT_NAME=demo.png --env PROMPT="16-bit retro pixel art medieval castle" \
  -f generate_image.py

# 3C. 跑開源語音（Qwen3-TTS + Whisper Large-v3-Turbo，需 pin transformers==4.57.3）
colab --auth=adc install -s work-t4 qwen-tts soundfile "transformers==4.57.3"
colab --auth=adc restart-kernel -s work-t4
colab --auth=adc exec -s work-t4 --timeout 180 --env OUT_NAME=voice.wav -f tts_speak.py
colab --auth=adc exec -s work-t4 --timeout 600 --env AUDIO_PATH=/content/outputs/voice.wav -f stt_transcribe.py

# 4. 用完務必關機停止扣點！
colab --auth=adc stop -s work-t4
# 或一次關閉全部
colab --auth=adc stop --all
```

> **自動化防漏關技巧**：在非互動腳本中建議加上 `trap 'colab --auth=adc stop -s work-t4 || true' EXIT`，確保無論推論成功或中途報錯都會自動釋放 GPU。

---

## 5. Google Drive 掛載 vs 全自動無人值守策略

`MyDrive/Colab-AI/models/` 可永久快取無 symlink 模型：
- `models/llm/unsloth--Qwen3-8B-unsloth-bnb-4bit/`
- `models/image/stabilityai--stable-diffusion-xl-base-1.0/`
- `models/audio/Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/`
- `models/audio/openai--whisper-large-v3-turbo/`

依任務型態選擇讀取策略：
1. **互動式開發／對話操作**：開機後跑一次 `colab --auth=adc drivemount -s <name>`，在自己電腦點一下授權連結即可秒載 Drive 裡的既有模型，產出也會自動同步回 `MyDrive/Colab-AI/outputs/`。
2. **全自動無人值守任務（例如夜間 `/goal` 或定時排程）**：因 `drivemount` 每次新 VM 皆使用一次性臨時授權（`dfs_ephemeral`），無法完全免點擊；此情境建議：
   - **一次性腳本**：使用 `colab --auth=adc run --gpu T4 script.py`（或搭配 `trap ... EXIT` 自動關機），並傳入 `HF_TOKEN` 直接高速下載預量化模型（實測 T4 載入 `unsloth/Qwen3-8B-unsloth-bnb-4bit` 約 103 秒）。
   - **進階大量快取**：將模型複製至同區域 **Google Cloud Storage (GCS) Bucket**，在 Colab 內用程式化憑證拉取。

---

## 6. 網路需求與常見除錯表

### 雲端容器需放行的對外網域
- `colab.research.google.com`（Session 配置與計算單位查詢）
- `*.colab.dev`（遠端 Jupyter Kernel WebSocket 與檔案傳輸）
- `oauth2.googleapis.com`（ADC Access Token 自動刷新）
- `github.com` / `pypi.org` / `astral.sh`（初始拉取 Repo 與安裝 `uv` / `google-colab-cli`）

### 常見問題速查
| 現象 | 原因 | 解法 |
| :--- | :--- | :--- |
| `401` / `403` 錯誤 | ADC 憑證缺少 `colaboratory` 或 `userinfo.email` scope，或刷新失敗 | 跑 `colab --auth=adc whoami` 檢查 scopes，必要時依步驟 2.1 重簽 ADC 並更新 Secret |
| `FileNotFoundError` / 找不到 ADC 憑證 | `GOOGLE_APPLICATION_CREDENTIALS` 誤填 `/root/...` 而非 `/home/antigravity/...` | 改為 `/home/antigravity/.config/gcloud/application_default_credentials.json` |
| `Warning: Could not save OAuth token to OS keyring` | 忘了加 `--auth=adc`，掉回預設 `oauth2` 流程 | 指令補上 `--auth=adc`（置於子指令前） |
| `HTTP 503 Service Unavailable`（申請 `A100` / `L4` / `G4` 時） | Google 該階 GPU 暫時無空餘配額 | 改用 `--gpu T4`（最穩且秒開）或稍後重試 |
| `colab drivemount` 出現 `ValueError: mount failed` | 點擊瀏覽器授權超過 Colab 內建 120 秒逾時上限 | 先執行 `colab --auth=adc restart-kernel -s <name>`，重跑 `drivemount` 並於 1 分鐘內點完允許 |
| 大型模型下載到一半報 `TimeoutError: no message for 30s` | `colab exec` 預設 30 秒靜默超時 | 加上 `--timeout 600` |
