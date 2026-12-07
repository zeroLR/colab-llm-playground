"""Generate Traditional Chinese structured-extraction dataset for Qwen3 LoRA fine-tuning.

Task:
    Convert messy workplace / customer chat messages into a strict 6-field JSON
    ticket with zero markdown fences and zero conversational filler.

Outputs:
    datasets/ticket_json/train.jsonl  (250 diverse synthetic examples)
    datasets/ticket_json/eval.jsonl   (30 hand-crafted unseen test examples)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

SYSTEM_PROMPT = "將以下訊息抽取為標準工單 JSON。"

VALID_CATEGORIES = ("bug", "feature", "support", "billing", "other")
VALID_PRIORITIES = ("low", "medium", "high", "urgent")
REQUIRED_KEYS = ("category", "priority", "title", "assignee", "due_date", "action_items")


def validate_ticket(obj: dict) -> None:
    assert tuple(obj.keys()) == REQUIRED_KEYS, f"Bad keys: {list(obj.keys())}"
    assert obj["category"] in VALID_CATEGORIES, f"Bad category: {obj['category']}"
    assert obj["priority"] in VALID_PRIORITIES, f"Bad priority: {obj['priority']}"
    assert isinstance(obj["title"], str) and 2 <= len(obj["title"]) <= 28, f"Bad title: {obj['title']}"
    assert obj["assignee"] is None or (isinstance(obj["assignee"], str) and len(obj["assignee"]) > 0)
    assert obj["due_date"] is None or (isinstance(obj["due_date"], str) and len(obj["due_date"]) > 0)
    assert (
        isinstance(obj["action_items"], list)
        and len(obj["action_items"]) >= 1
        and all(isinstance(x, str) and len(x) > 0 for x in obj["action_items"])
    ), f"Bad action_items: {obj['action_items']}"


def make_record(user_text: str, ticket: dict) -> dict:
    validate_ticket(ticket)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": json.dumps(ticket, ensure_ascii=False)},
        ]
    }


def build_train_records(target_count: int = 250, seed: int = 20261207) -> list[dict]:
    rng = random.Random(seed)

    openers = [
        "",
        "哈囉不好意思打擾一下，",
        "各位早安，",
        "嗨嗨，",
        "請問一下，",
        "急！！",
        "不好意思問一下，",
        "FYI，",
        "剛客戶打來說，",
        "回報一個狀況：",
        "順手記一下，",
        "大家有空看一下，",
        "SOS！",
        "剛測試發現，",
    ]
    closers = [
        "",
        " 麻煩了！",
        " 感謝幫忙～",
        " 謝謝各位",
        " 再請更新進度",
        " 拜託看一下",
        " 有問題再跟我說",
        " 先這樣，辛苦了",
        "！！",
    ]

    assignees = [
        None, None, None,
        "小美", "阿明", "Kevin", "怡君", "志豪", "佩珊", "Eric", "家豪",
        "前端團隊", "後端團隊", "維運團隊", "客服部", "財務部", "設計部", "QA 團隊",
    ]

    due_dates_by_prio = {
        "urgent": [None, "今天中午前", "今天 15:00 前", "立刻", "今天下班前", "2026-12-08"],
        "high": [None, "明天中午前", "明天下午三點前", "本週三前", "2026-12-09", "2026-12-10"],
        "medium": [None, None, "這週五前", "下週一前", "2026-12-12", "2026-12-15"],
        "low": [None, None, None, "下個月底前", "本月底前", "2026-12-31"],
    }

    # (category, priority_choices, title, user_body_templates, action_item_variants)
    scenarios = [
        # --- BUG ---
        (
            "bug", ["urgent", "high"], "結帳頁面送出時回傳 500 錯誤",
            [
                "線上結帳頁按「確認付款」直接噴 500，客人完全沒辦法下單，iOS 跟 Chrome 都會中",
                "checkout API 剛剛開始狂噴 HTTP 500，刷卡那步整個卡死，訂單進不來",
                "剛客人反映結帳最後一步白畫面跳 500 錯誤，已經連續三筆失敗了",
            ],
            [["排查結帳 API 500 錯誤原因", "修復並驗證線上付款流程"], ["檢查金流回呼與伺服器錯誤日誌", "盡速部署熱修補"]],
        ),
        (
            "bug", ["high", "medium"], "Safari 瀏覽器圖片破圖無法載入",
            [
                "商品頁在 iPhone Safari 開起來全部變破圖，但 Android 跟電腦版都正常，懷疑是 WebP 格式問題",
                "剛測 iOS Safari 發現首頁輪播圖都載不出來，console 說格式不支援",
            ],
            [["確認 Safari 圖片格式相容性", "補上 fallback 圖檔或修正標頭"]],
        ),
        (
            "bug", ["urgent", "high"], "登入後 Token 異常失效重複登出",
            [
                "今天更新完之後，使用者登入不到五分鐘就被踢回登入頁，客訴電話接不完",
                "剛有好幾個用戶回報每次切分頁就被強制登出，看起來是 refresh token 壞掉了",
            ],
            [["檢查 refresh token 簽發與過期邏輯", "修復異常登出問題並回歸測試"]],
        ),
        (
            "bug", ["medium", "low"], "匯出 CSV 報表中文出現亂碼",
            [
                "後台匯出的訂單 CSV 用 Excel 打開中文字全是亂碼，好像少加了 UTF-8 BOM",
                "財務說從系統下載的報表中文都變問號跟亂碼，每次都要手動轉碼很麻煩",
            ],
            [["在 CSV 匯出檔頭補上 UTF-8 BOM", "以 Excel 驗證中文顯示正常"]],
        ),
        (
            "bug", ["high", "medium"], "搜尋欄輸入特殊符號導致頁面閃退",
            [
                "在搜尋框打 % 或反斜線按 Enter 整個前端就白畫面掛掉，F12 看到 regex syntax error",
                "QA 測到搜尋列輸入方括號跟問號會直接 crash，要加一下跳脫處理",
            ],
            [["對搜尋關鍵字的特殊字元做跳脫處理", "補上前端邊界單元測試"]],
        ),
        (
            "bug", ["urgent", "high"], "推播通知重複發送造成洗版",
            [
                "推播排程好像卡住重試，同一則優惠通知已經連發五次給全部會員了，先停掉排程！",
                "剛剛 APP 通知瘋狂洗版，一分鐘內收到四次一樣的訂單提醒",
            ],
            [["暫停異常推播排程", "加入冪等鍵避免重複發送通知"]],
        ),
        (
            "bug", ["medium", "low"], "深色模式下按鈕文字對比度過低",
            [
                "切到 Dark Mode 的時候設定頁的次要按鈕字幾乎看不見，灰底配灰字",
                "深色主題底下表單送出按鈕顏色跑掉，字跟背景糊在一起",
            ],
            [["調整深色模式按鈕前景與背景色票", "確認通過對比度檢查"]],
        ),
        (
            "bug", ["high", "medium"], "檔案上傳超過 10MB 無錯誤提示",
            [
                "使用者傳 15MB 的 PDF 畫面就一直轉圈圈卡死，也不跳檔案過大的提示",
                "後台附件上傳大檔時 nginx 直接擋掉但前端沒接錯誤訊息，用戶以為壞了",
            ],
            [["在前端加入檔案大小上限檢查與提示", "妥善處理後端 413 錯誤回應"]],
        ),

        # --- FEATURE ---
        (
            "feature", ["medium", "low"], "新增訂單批次匯出 Excel 功能",
            [
                "營運那邊許願說希望能勾選多筆訂單一次匯出成 .xlsx，不用一筆一筆複製貼上",
                "後台訂單列表可不可以加個全選匯出 Excel 的按鈕？月底對帳會省很多時間",
            ],
            [["設計訂單批次勾選與匯出介面", "實作後端 Excel 匯出 API"]],
        ),
        (
            "feature", ["high", "medium"], "支援 Google 第三方快速登入",
            [
                "老闆說這季希望加上 Google OAuth 一鍵登入，降低新用戶註冊門檻",
                "行銷反映註冊流程太長流失率高，建議新增 Google 帳號快速登入",
            ],
            [["串接 Google OAuth 2.0 登入流程", "處理既有用戶信箱綁定與權限驗證"]],
        ),
        (
            "feature", ["medium", "low"], "會員後台新增深色模式切換",
            [
                "很多用戶在表單留言說晚上看網頁太亮，希望能加個深色模式開關並記住偏好",
                "前端有空可以做個 Dark Mode 切換鈕嗎，最好能跟著系統主題自動切換",
            ],
            [["實作主題切換開關與本地偏好儲存", "補齊主要頁面深色樣式"]],
        ),
        (
            "feature", ["high", "medium"], "商品庫存低於門檻自動寄信警示",
            [
                "倉管希望商品庫存掉到 10 件以下時系統能自動發 Email 或 Slack 通知補貨",
                "每次賣到缺貨才知道，可不可以做個低庫存預警通知功能，門檻讓後台自己設",
            ],
            [["在商品設定新增庫存警戒值欄位", "實作低庫存自動通知排程"]],
        ),
        (
            "feature", ["low", "medium"], "報表頁面新增自訂日期區間篩選",
            [
                "目前的數據儀表板只能看近 7 天跟近 30 天，希望能自己選起始跟結束日期",
                "業務說想拉去年 Q4 的資料但看板沒辦法選日期區間，可以加個 DateRangePicker 嗎",
            ],
            [["在儀表板加入日期區間選擇元件", "調整統計查詢 API 支援自訂起訖日"]],
        ),
        (
            "feature", ["medium", "high"], "API 新增 Webhook 事件推送機制",
            [
                "企業版客戶問說訂單狀態更新時能不能打 Webhook 通知他們的 ERP 系統",
                "需要做一套 Webhook 設定頁，讓客戶填回呼網址跟簽章密鑰，並在出貨時推送事件",
            ],
            [["建立 Webhook 訂閱管理介面與簽章驗證", "實作事件推送與失敗重試佇列"]],
        ),

        # --- SUPPORT ---
        (
            "support", ["high", "urgent"], "協助企業客戶重設管理員 2FA 驗證",
            [
                "大客戶王經理換新手機沒備份 Authenticator，現在完全登不進後台，急著要開帳號給新同事",
                "有位付費客戶說兩步驟驗證碼遺失被鎖在外面，身分已經電話核對過了，請幫忙解除重綁",
            ],
            [["確認客戶身分核驗紀錄", "暫時重設該帳號 2FA 並引導重新綁定"]],
        ),
        (
            "support", ["medium", "low"], "提供 API 串接文件與測試金鑰",
            [
                "新簽約的合作夥伴寄信來問沙盒環境的 API Key 要去哪裡申請，順便要最新版串接文件",
                "客戶工程師說找不到測試環境的 endpoint 跟範例程式，請寄一份文件包給他們",
            ],
            [["核發沙盒環境測試金鑰", "寄送最新版 API 串接文件給客戶"]],
        ),
        (
            "support", ["medium", "high"], "開通新進員工後台操作權限",
            [
                "行銷部新來的兩位同事已經報到了，需要幫他們開後台唯讀加上稿權限，不要開到金流那塊",
                "請幫忙把新人的公司信箱加入 staging 跟正式環境的編輯者群組",
            ],
            [["依部門角色建立後台帳號與權限", "通知新人完成首次登入設定"]],
        ),
        (
            "support", ["low", "medium"], "查詢客戶歷史訂單匯出紀錄",
            [
                "客戶林小姐想確認她上個月 15 號有沒有成功送出一筆團購單，前台她自己找不到",
                "客人打來問帳號底下是不是有重複註冊，請幫忙查一下她的信箱跟手機綁定狀態",
            ],
            [["查詢該客戶帳號與歷史訂單紀錄", "回覆客戶確認結果"]],
        ),
        (
            "support", ["high", "medium"], "協助排查客戶端防火牆無法連線問題",
            [
                "醫院客戶說他們內網連我們系統一直被擋，問我們正式環境有哪些固定對外 IP 要加白名單",
                "企業客戶 IT 反映 API 請求全部 timeout，請協助提供出口 IP 清單並一起測連線",
            ],
            [["整理正式環境固定 IP 白名單清單", "與客戶 IT 確認連線恢復正常"]],
        ),

        # --- BILLING ---
        (
            "billing", ["urgent", "high"], "處理客戶信用卡重複扣款退款",
            [
                "剛剛有一筆年繳訂閱被刷了兩次 12,000 元，客戶很生氣要我們今天內把多扣的那筆退掉",
                "金流對帳發現訂單 #88421 重複請款，請立刻核對並啟動其中一筆的刷退流程",
            ],
            [["核對金流重複扣款紀錄", "執行溢收款項刷退並通知客戶"]],
        ),
        (
            "billing", ["medium", "high"], "補開更正統編之電子發票",
            [
                "客戶說上週那筆雲端方案的發票忘記打統編 24518902，要請我們作廢重開一份三聯式電子發票",
                "採購來信說發票抬頭寫錯字，需要折讓重開並寄 PDF 給會計請款",
            ],
            [["作廢原發票並依正確統編重新開立", "寄送新版電子發票 PDF 給客戶"]],
        ),
        (
            "billing", ["medium", "low"], "更新企業帳號月結方案報價單",
            [
                "原本 50 人方案的客戶下個月要升級成 120 人年約，需要出新版正式報價單跟合約草案",
                "業務問說客戶想從月繳改年繳享 85 折，請幫忙重算差額並出請款單",
            ],
            [["計算方案升級與年繳折扣金額", "產出新版報價單並提供給業務"]],
        ),
        (
            "billing", ["high", "medium"], "追蹤逾期未繳帳單與續約狀態",
            [
                "有三家企業戶上個月的月結帳單已經逾期 15 天還沒入帳，再請確認要不要先發催繳通知",
                "自動扣款失敗的清單出來了，有 5 個付費帳號卡片過期，停權前要先寄信提醒換卡",
            ],
            [["核對逾期與扣款失敗帳號名單", "寄發換卡或繳費提醒通知"]],
        ),
        (
            "billing", ["low", "medium"], "核對本月雲端服務帳單異常增幅",
            [
                "這個月 AWS 跟 GCP 的帳單比上月多出 35%，月底結帳前幫忙查一下是哪個服務暴增",
                "財務問說本月 GPU 運算費用突然翻倍，請整理明細說明原因",
            ],
            [["檢視本月雲端費用明細與用量變化", "提出成本異常原因說明與優化建議"]],
        ),

        # --- OTHER ---
        (
            "other", ["low", "medium"], "安排下週跨部門需求對齊會議",
            [
                "產品、前端跟後端好久沒同步進度了，麻煩約一個下週二或週三下午的 1 小時對齊會議",
                "新專案開跑前需要跟設計還有 QA 開個 kickoff，幫忙發個行事曆邀請跟議程",
            ],
            [["確認與會人員空檔並寄出會議邀請", "準備會議議程文件"]],
        ),
        (
            "other", ["medium", "low"], "整理本季系統架構與交接文件",
            [
                "專案快結案了，記得把部署步驟、環境變數清單跟常見排錯補進 Wiki，方便之後維護",
                "下個月有新人要接手這個服務，趁這週把 README 跟架構圖更新到最新版本",
            ],
            [["更新系統架構圖與部署說明文件", "補齊環境變數與常見故障排除指引"]],
        ),
        (
            "other", ["high", "medium"], "完成資安弱點掃描報告改善項目",
            [
                "年度資安稽核報告下來了，有兩個中風險套件版本過舊要升級，稽核員要求限期回報佐證",
                "滲透測試提醒要把過期的 TLS 1.1 關掉並補上 CSP header，做完要交複測報告",
            ],
            [["修補資安報告列出的弱點項目", "整理修補佐證並提交複測"]],
        ),
        (
            "other", ["low", "medium"], "備份並清理測試環境過期資料庫",
            [
                "staging 的硬碟空間快滿了，裡面一堆半年前的測試快照跟舊 log，找時間備份後清一清",
                "測試機磁碟使用率飆到 92%，需要清理舊的 Docker image 跟過期上傳暫存檔",
            ],
            [["備份必要測試資料", "清理過期日誌與暫存檔釋放磁碟空間"]],
        ),
    ]

    records: list[dict] = []
    seen_inputs: set[str] = set()

    # Ensure balanced coverage across scenarios, then sample up to target_count
    idx = 0
    while len(records) < target_count:
        cat, prio_choices, title, bodies, action_variants = scenarios[idx % len(scenarios)]
        idx += 1

        prio = rng.choice(prio_choices)
        body = rng.choice(bodies)
        assignee = rng.choice(assignees)
        due_date = rng.choice(due_dates_by_prio[prio])
        action_items = list(rng.choice(action_variants))
        opener = rng.choice(openers)
        closer = rng.choice(closers)

        extras = []
        if assignee:
            assignee_phrases = [
                f"這題請 {assignee} 幫忙接手處理",
                f"麻煩 @{assignee} 跟進一下",
                f"這部分交給 {assignee} 負責",
                f"請 {assignee} 優先看一下",
            ]
            extras.append(rng.choice(assignee_phrases))
        if due_date:
            due_phrases = [
                f"希望{due_date}可以完成",
                f"期限是{due_date}",
                f"最晚{due_date}要好",
                f"請在{due_date}回覆結果",
            ]
            extras.append(rng.choice(due_phrases))
        if prio == "urgent" and "急" not in opener and "SOS" not in opener:
            extras.append(rng.choice(["這很緊急影響線上客人", "目前非常急請優先插隊", "P0 緊急狀況"]))
        elif prio == "low":
            extras.append(rng.choice(["這個不急慢慢來就好", "優先度低，有空再排", "不趕時間"]))

        rng.shuffle(extras)
        extra_str = ("，" + "，".join(extras)) if extras else ""
        user_text = f"{opener}{body}{extra_str}{closer}".strip()

        if user_text in seen_inputs:
            continue
        seen_inputs.add(user_text)

        ticket = {
            "category": cat,
            "priority": prio,
            "title": title,
            "assignee": assignee,
            "due_date": due_date,
            "action_items": action_items,
        }
        records.append(make_record(user_text, ticket))

    rng.shuffle(records)
    return records


def build_eval_records() -> list[dict]:
    """30 completely hand-crafted unseen evaluation cases covering all categories & edge cases."""
    cases = [
        # 1-6: bug
        (
            "救命！！首頁登入按鈕點下去完全沒反應，正式機已經掛了十分鐘，@阿哲 拜託立刻搶修！",
            {
                "category": "bug", "priority": "urgent", "title": "正式機首頁登入按鈕無反應",
                "assignee": "阿哲", "due_date": "立刻",
                "action_items": ["緊急排查正式機首頁登入按鈕失效原因", "立即修復並恢復登入功能"],
            },
        ),
        (
            "嗨，剛發現 Android 14 開啟通知設定頁會直接閃退，重裝也一樣，不確定是不是權限 API 改版。再請 App 組這週五前看一下。",
            {
                "category": "bug", "priority": "high", "title": "Android 14 開啟通知設定頁閃退",
                "assignee": "App 組", "due_date": "這週五前",
                "action_items": ["重現並排查 Android 14 通知設定頁閃退問題", "修正權限 API 相容性"],
            },
        ),
        (
            "後台留言板如果輸入 emoji 存檔後會變成問號，看起來是資料庫編碼沒設成 utf8mb4，不急有空再修就好。",
            {
                "category": "bug", "priority": "low", "title": "後台留言輸入 emoji 存檔變問號",
                "assignee": None, "due_date": None,
                "action_items": ["檢查留言板資料表編碼設定", "改為 utf8mb4 支援 emoji 儲存"],
            },
        ),
        (
            "剛有客人回報密碼重設信點進去連結直接顯示過期，明明一分鐘前才按寄送的，請後端團隊今天下班前查一下時區設定。",
            {
                "category": "bug", "priority": "high", "title": "密碼重設連結剛寄出即顯示過期",
                "assignee": "後端團隊", "due_date": "今天下班前",
                "action_items": ["檢查密碼重設連結過期時間與時區設定", "修復異常失效問題"],
            },
        ),
        (
            "網頁版聊天室捲動到底部時輸入框會被遮掉一半，我用 13 吋筆電 Chrome 測到的，算小問題，下週一前處理即可。",
            {
                "category": "bug", "priority": "medium", "title": "聊天室捲動時輸入框遭遮擋",
                "assignee": None, "due_date": "下週一前",
                "action_items": ["修正 13 吋螢幕聊天室版面高度與捲動樣式"],
            },
        ),
        (
            "P0 警報！資料庫主節點連線數爆掉，全站 API 回應超時，維運團隊請馬上擴容並抓出慢查詢！",
            {
                "category": "bug", "priority": "urgent", "title": "資料庫連線數爆滿導致全站逾時",
                "assignee": "維運團隊", "due_date": "馬上",
                "action_items": ["緊急擴容資料庫連線資源", "排查並優化異常慢查詢"],
            },
        ),
        # 7-12: feature
        (
            "產品會議剛決定下個 sprint 要加一個「一鍵匯出 Markdown 筆記」的按鈕，讓免費用戶也能備份，交給小芸評估，2026-12-18 前給規格。",
            {
                "category": "feature", "priority": "medium", "title": "新增一鍵匯出 Markdown 筆記功能",
                "assignee": "小芸", "due_date": "2026-12-18",
                "action_items": ["評估一鍵匯出 Markdown 需求", "產出功能規格文件"],
            },
        ),
        (
            "請問未來有機會支援 LINE Pay 付款嗎？蠻多台灣客人問的，先記進需求池，不趕。",
            {
                "category": "feature", "priority": "low", "title": "評估新增 LINE Pay 付款方式",
                "assignee": None, "due_date": None,
                "action_items": ["將 LINE Pay 串接需求納入需求池評估"],
            },
        ),
        (
            "大客戶要求這季一定要有「操作稽核日誌匯出」功能，不然續約會卡關，請平台組明天下午前開出開發排程。",
            {
                "category": "feature", "priority": "high", "title": "新增操作稽核日誌匯出功能",
                "assignee": "平台組", "due_date": "明天下午前",
                "action_items": ["規劃操作稽核日誌匯出開發排程", "回覆大客戶交付時程"],
            },
        ),
        (
            "搜尋結果頁可以加個「依價格由低到高」跟「最新上架」排序嗎？現在預設排序很難找東西。",
            {
                "category": "feature", "priority": "medium", "title": "搜尋結果頁新增排序條件",
                "assignee": None, "due_date": None,
                "action_items": ["在搜尋結果頁加入價格與上架時間排序選項"],
            },
        ),
        (
            "想請設計部幫忙做一組新年限定的首頁橫幅跟彈窗素材，2026-12-25 前要上線。",
            {
                "category": "feature", "priority": "medium", "title": "製作新年限定首頁橫幅與彈窗",
                "assignee": "設計部", "due_date": "2026-12-25",
                "action_items": ["設計新年限定首頁橫幅與彈窗素材", "交付前端安排上線"],
            },
        ),
        (
            "可以幫排程報表加上「只寄送有異常的項目」開關嗎？每天收到全正常的信大家都直接略過了，請志明有空排進來。",
            {
                "category": "feature", "priority": "low", "title": "排程報表新增僅異常通知開關",
                "assignee": "志明", "due_date": None,
                "action_items": ["為排程報表新增僅在異常時寄送的開關設定"],
            },
        ),
        # 13-18: support
        (
            "急件！客戶陳小姐帳號不小心被誤刪，她等一下兩點要開簡報，請客服部立刻從備份還原並回電給她。",
            {
                "category": "support", "priority": "urgent", "title": "緊急還原誤刪之客戶帳號",
                "assignee": "客服部", "due_date": "今天兩點前",
                "action_items": ["從備份還原陳小姐帳號資料", "還原後立即回電通知客戶"],
            },
        ),
        (
            "剛入職的實習生 Jason 需要 GitHub repo 的讀取權限跟 Figma 檢視權限，麻煩 IT 明天中午前開通。",
            {
                "category": "support", "priority": "medium", "title": "開通實習生 GitHub 與 Figma 權限",
                "assignee": "IT", "due_date": "明天中午前",
                "action_items": ["開通 Jason 的 GitHub 讀取權限", "開通 Jason 的 Figma 檢視權限"],
            },
        ),
        (
            "有位日本用戶來信問說 APP 介面怎麼切換成英文，介面裡藏太深她找不到，幫忙回信附個步驟截圖。",
            {
                "category": "support", "priority": "low", "title": "引導用戶切換 APP 顯示語言",
                "assignee": None, "due_date": None,
                "action_items": ["準備切換英文介面的步驟截圖", "回信引導該用戶完成設定"],
            },
        ),
        (
            "合作廠商說他們今天換了新的 webhook 伺服器 IP，需要我們把舊的移除並換成 203.0.113.45，請網管今天內處理。",
            {
                "category": "support", "priority": "high", "title": "更新合作廠商 Webhook IP 白名單",
                "assignee": "網管", "due_date": "今天內",
                "action_items": ["移除廠商舊的 Webhook IP", "將 203.0.113.45 加入白名單"],
            },
        ),
        (
            "客戶打來問為什麼他的帳號沒辦法下載超過半年前的歷史發票，請曉雯查一下權限限制並回覆客人。",
            {
                "category": "support", "priority": "medium", "title": "查詢客戶無法下載歷史發票原因",
                "assignee": "曉雯", "due_date": None,
                "action_items": ["檢查半年前歷史發票下載權限限制", "回覆客戶查詢結果"],
            },
        ),
        (
            "不好意思請問一下，測試帳號 test_vip@example.com 的試用期可以幫忙延長 7 天嗎？客戶還在內部評估，本週四前弄好就好。",
            {
                "category": "support", "priority": "low", "title": "延長測試帳號試用期 7 天",
                "assignee": None, "due_date": "本週四前",
                "action_items": ["將 test_vip@example.com 試用期延長 7 天"],
            },
        ),
        # 19-24: billing
        (
            "緊急！客戶反映取消訂閱三天後今天還是被扣了月費 2,990 元，請財務部立刻核對並刷退！",
            {
                "category": "billing", "priority": "urgent", "title": "取消訂閱後仍遭扣款緊急刷退",
                "assignee": "財務部", "due_date": "立刻",
                "action_items": ["核對客戶退訂時間與扣款紀錄", "立即執行 2,990 元刷退並通知客戶"],
            },
        ),
        (
            "剛簽的新客戶「星辰科技」需要正式收據跟匯款帳號資訊才能跑內部請款，請會計明天前寄給對方窗口。",
            {
                "category": "billing", "priority": "high", "title": "提供星辰科技收據與匯款資訊",
                "assignee": "會計", "due_date": "明天前",
                "action_items": ["開立星辰科技正式收據", "寄送收據與匯款帳號給對方窗口"],
            },
        ),
        (
            "上個月的發票金額少算了一筆加購的儲存空間 500 元，需要補開差額發票給對方，月底前處理即可。",
            {
                "category": "billing", "priority": "medium", "title": "補開加購儲存空間差額發票",
                "assignee": None, "due_date": "月底前",
                "action_items": ["核對 500 元加購儲存空間明細", "補開差額發票並寄送客戶"],
            },
        ),
        (
            "業務問說如果客戶一次買三年企業版，毛利試算表要怎麼估折扣？不急，下週三前給個版本就好。",
            {
                "category": "billing", "priority": "low", "title": "試算三年期企業版折扣與毛利",
                "assignee": None, "due_date": "下週三前",
                "action_items": ["製作三年期企業版折扣毛利試算表", "提供試算版本給業務"],
            },
        ),
        (
            "Apple App Store 這個月結算匯款比對後少了約 1.2 萬台幣，請小芳 2026-12-11 前查一下是不是退款扣除還是匯差。",
            {
                "category": "billing", "priority": "high", "title": "排查 App Store 本月結算差額",
                "assignee": "小芳", "due_date": "2026-12-11",
                "action_items": ["比對 App Store 結算明細、退款與匯率差異", "回報 1.2 萬元差額原因"],
            },
        ),
        (
            "有個客戶問能不能把原本綁定的公司信用卡換成銀行轉帳年繳，請帳務組協助確認流程並報價。",
            {
                "category": "billing", "priority": "medium", "title": "協助客戶變更為銀行轉帳年繳",
                "assignee": "帳務組", "due_date": None,
                "action_items": ["確認銀行轉帳年繳變更流程", "提供年繳報價給客戶"],
            },
        ),
        # 25-30: other
        (
            "提醒大家週五下午三點要開 Q4 復盤會，請各組負責人週四下班前把簡報貼到共用資料夾。",
            {
                "category": "other", "priority": "medium", "title": "準備 Q4 復盤會議簡報",
                "assignee": "各組負責人", "due_date": "週四下班前",
                "action_items": ["完成各組 Q4 復盤簡報", "上傳至共用資料夾"],
            },
        ),
        (
            "辦公室測試用的 iPad 螢幕裂了，沒辦法正常點觸控，請行政部這週幫忙送修或採購一台新的。",
            {
                "category": "other", "priority": "low", "title": "處理測試用 iPad 螢幕破裂送修",
                "assignee": "行政部", "due_date": "這週",
                "action_items": ["評估測試用 iPad 送修或汰換採購"],
            },
        ),
        (
            "SSL 憑證再過 48 小時就要到期了，自動續期排程好像沒跑起來，請 DevOps 今天中午前手動更新並修好 certbot！",
            {
                "category": "other", "priority": "urgent", "title": "SSL 憑證即將到期需緊急續期",
                "assignee": "DevOps", "due_date": "今天中午前",
                "action_items": ["手動更新即將到期的 SSL 憑證", "修復 certbot 自動續期排程"],
            },
        ),
        (
            "下個月要招兩位資深後端工程師，有空的話幫忙看一下 JD 草稿有沒有寫漏技術棧，不急。",
            {
                "category": "other", "priority": "low", "title": "審閱資深後端工程師 JD 草稿",
                "assignee": None, "due_date": None,
                "action_items": ["檢視資深後端 JD 草稿並補充技術棧說明"],
            },
        ),
        (
            "法務通知隱私權政策要配合新法規更新條文，請法務跟產品團隊在 2026-12-20 前定稿，之後再交給前端上字。",
            {
                "category": "other", "priority": "high", "title": "更新符合新法規之隱私權政策",
                "assignee": "法務與產品團隊", "due_date": "2026-12-20",
                "action_items": ["配合新法規修訂隱私權政策條文", "定稿後交付前端更新頁面"],
            },
        ),
        (
            "昨天壓測產生的 50GB 暫存 log 還留在測試機 /tmp 裡面，怕影響明天 QA 測效能，麻煩阿凱今晚順手清掉。",
            {
                "category": "other", "priority": "medium", "title": "清理測試機壓測暫存日誌",
                "assignee": "阿凱", "due_date": "今晚",
                "action_items": ["刪除測試機 /tmp 下的 50GB 壓測暫存日誌"],
            },
        ),
    ]
    return [make_record(text, ticket) for text, ticket in cases]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "datasets" / "ticket_json"
    train_rows = build_train_records(target_count=250)
    eval_rows = build_eval_records()

    # Verify zero overlap between train and eval user messages
    train_inputs = {r["messages"][1]["content"] for r in train_rows}
    eval_inputs = {r["messages"][1]["content"] for r in eval_rows}
    assert train_inputs.isdisjoint(eval_inputs), "Train/eval overlap detected!"

    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "eval.jsonl", eval_rows)

    print(f"Wrote {len(train_rows)} train examples -> {out_dir / 'train.jsonl'}")
    print(f"Wrote {len(eval_rows)} eval examples  -> {out_dir / 'eval.jsonl'}")


if __name__ == "__main__":
    main()
