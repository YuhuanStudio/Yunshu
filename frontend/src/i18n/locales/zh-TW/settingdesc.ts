const settingdesc = {
  YUNSHU_DOCS_ASK_MAX_QUESTION:
    "本機文件 AI 問答的問題與每則歷史訊息字數上限。",
  YUNSHU_DOCS_ASK_MAX_HISTORY:
    "文件 AI 問答接受的使用者／助理歷史訊息數量上限，另受模型上下文限制。",
  YUNSHU_DOCS_ASK_MAX_TOKENS:
    "本機文件 AI 問答的回答 token 上限。僅使用已載入模型；量測暫停時不接受提問。",

  YUNSHU_MODEL:
    "單一模型模式下提供服務的模型路徑或 Hugging Face id；所有請求的模型名稱都會對應到它。",
  YUNSHU_MULTI_MODEL:
    "多模型模式：探索 `YUNSHU_MODELS_DIR` 下的模型並依需求載入；設定 `YUNSHU_MODEL` 時忽略。",
  YUNSHU_MODELS_DIR:
    "多模型模式的模型資料夾目錄（資料夾名稱即模型 id）；未設定時為 `~/.yunshu/models`，也是 `yunshu pull` 的下載位置。",
  YUNSHU_ICON_LOOKUP: "從公開網站取得缺少的模型和供應商圖示，並快取於本機。",
  YUNSHU_HUB_LOOKUP:
    "到 Hugging Face Hub 查詢本機模型：誰用什麼方式做的，以及原模型的介紹、授權和語言。只送出公開的倉庫名稱。",
  YUNSHU_HF_CACHE_MODELS:
    "多模型模式：同時提供 Hugging Face 快取中已有的模型（名稱衝突時以模型目錄為準）；`yunshu serve -m org/name` 無論如何都會使用快取副本。",
  YUNSHU_MODEL_TTL_SECONDS:
    "多模型模式：模型閒置達此秒數後卸載；未設定則永不卸載。",
  YUNSHU_ALLOW_AUTO_LOAD:
    "多模型模式：允許音訊請求載入尚未載入的模型（否則會被拒絕）。",
  YUNSHU_MAX_LORAS: "同時保持載入的 LoRA 適配器數量上限（文字模型）。",
  YUNSHU_TRUST_REMOTE_CODE:
    "允許需要 `trust_remote_code` 的 Hugging Face 分詞器與處理器。",
  YUNSHU_WARM_PROMPTS:
    "啟動時預填以暖機前綴快取的提示詞：以 `||` 分隔的文字或檔案路徑。",
  YUNSHU_CONFIG: "含 `YUNSHU_*` 設定的 TOML 設定檔（優先順序低於環境變數）。",
  YUNSHU_DECODE_TAIL_SHARE:
    "新請求預填時，每個預填原子之後要還給正在回覆的請求多少 GPU 時間（對方已輸出超過 48 個 token 後才適用）。調高讓正在回覆的請求較快，調低讓新請求較早拿到第一個 token。27B 實測：0.25 為 5.0 tok/s，0.5（預設）為 7.6 tok/s，4K 新請求的第一個 token 約晚 0.8 秒。",
  YUNSHU_BACKGROUND_LINGER_S:
    "最後一次互動請求之後，要等待多少秒才可開始新的背景回合，為代理程式下一次工具呼叫保留空閒 GPU。已在執行的背景回覆會在沒有互動請求接受服務時繼續。0 表示立即開始。",
  YUNSHU_QUEUE_LIMIT:
    "同時進行的生成請求數（執行中與等待中合計，互動與背景各自計算）；超出時立即以 429 拒絕，並在 `error.x_yunshu` 附上 `Retry-After` 與佇列深度。0 表示不限制。",
  YUNSHU_ORPHAN_GRACE_SECONDS:
    "客戶端在生成途中斷線（例如代理程式對長串流回覆逾時）時，把該生成再保留這麼多秒。視窗內相同的請求（串流或非串流）會直接接手：已生成的 token 立即重放，其餘即時接續，不重複計算。無人接手則在視窗結束時取消；明確的取消仍立即停止。0 表示斷線即取消。",
  YUNSHU_ORPHAN_MAX:
    "同時保留的孤兒生成上限；每個都占用解碼列與 KV，直到被接手或逾時。超出時取消最舊的。",
  YUNSHU_MEMORY_PRESSURE_REJECT:
    "Metal 工作集使用比例的門檻；超過時若仍有其他請求執行，新的生成請求會以 503 與 `Retry-After` 拒絕，以避免記憶體不足。閒置的伺服器不會拒絕。0 表示關閉。",
  YUNSHU_SAMPLING_DEFAULTS:
    "請求未帶取樣參數時的預設來源：model 依序採用模型公布的各模式建議、generation_config.json、API 預設；api 只用 API 預設。請求帶的值永遠優先。",
  YUNSHU_DEFAULT_MAX_TOKENS:
    "聊天或 responses 請求省略 `max_tokens` 時的生成長度；仍受上下文預算限制。",
  YUNSHU_MAX_PREFILL_TOKENS:
    "拒絕超過此 token 數的提示詞（0 表示除模型上下文外不設限）。",
  YUNSHU_STARTUP_TIMEOUT: "等待模型載入的秒數，逾時則啟動失敗。",
  YUNSHU_DRAIN_TIMEOUT: "關閉時等待進行中請求完成的秒數。",
  YUNSHU_KEEP_ALIVE_TIMEOUT: "閒置 HTTP 連線保持開啟的秒數。",
  YUNSHU_UDS:
    "改在此 Unix domain socket 上提供服務，而非 TCP 連接埠（同一個應用；可用 `curl --unix-socket`、httpx `uds=`）。",
  YUNSHU_WS_MAX_INFLIGHT:
    "文字 WebSocket（`/v1/stream`、wss `/v1/responses`）：每個連線的並行請求上限。",
  YUNSHU_WS_PING_INTERVAL:
    "文字 WebSocket：伺服器心跳 ping 的間隔秒數（0 表示停用）。",
  YUNSHU_WS_SEND_QUEUE:
    "文字 WebSocket：每個連線在暫停生成（背壓）前可緩衝的外送事件數。",
  YUNSHU_MAX_REQUEST_SIZE: "請求主體大小上限（位元組）。",
  YUNSHU_PROGRESS_INTERVAL_S:
    "串流聊天／補全：首個 token 之前，`: yunshu-progress` SSE 註解（佇列與預填進度、預估時間）的間隔秒數；0 表示關閉。嚴格的 SSE 用戶端會忽略註解行。",
  YUNSHU_SLOW_REQUEST_THRESHOLD: "請求耗時超過此秒數時記錄警告。",
  YUNSHU_CORS_ORIGINS:
    "以逗號分隔的允許 CORS 來源（`*` 表示任意）；同時用於檢查 Realtime WebSocket 的 Origin 標頭。",
  YUNSHU_RESPONSE_CACHE: "在記憶體中快取相同的非串流回應。",
  YUNSHU_REPLAY_TOKEN_IDS:
    "在請求的 chat logprobs 中附上精確的 token_id，供本機無損重播驗證；預設關閉，token ID 永不寫入服務日誌。",
  YUNSHU_RESEARCH_ACTIVITY_FILE:
    "選用的本機 gpuq 暫停握手檔（在 gpuq serving.json 的 activity_files 設定同一個檔案）；不寫入任何請求內容。請求在推論前等待新的安全確認，逾時回傳 503。",
  YUNSHU_RESEARCH_PAUSE_TIMEOUT_S:
    "請求進入推論前，等待 gpuq 暫停確認的最長秒數。",
  YUNSHU_BATCH_MAX_ITEMS: "Batch API：每個批次的請求數上限。",
  YUNSHU_BATCH_TIMEOUT: "Batch API：批次中每個請求的逾時秒數（0：不限）。",
  YUNSHU_ALLOW_LOCAL_FILES:
    "允許請求引用任意本機檔案路徑（預設僅限 `YUNSHU_MEDIA_DIR` 之下）。",
  YUNSHU_MEDIA_DIR:
    "本機媒體路徑必須位於的目錄；未設定時為 `$TMPDIR/yunshu_media`。",
  YUNSHU_FILES_DIR:
    "本機 Files／Batch API 儲存目錄；未設定時為 `~/.yunshu/files`。",
  YUNSHU_FILES_MAX_BYTES:
    "Files API：單一上傳檔案的大小上限（位元組，預設 512 MB）。",
  YUNSHU_FILES_TTL_DAYS:
    "Files API：上傳的檔案超過此天數後刪除；未設定則永久保留。",
  YUNSHU_FILES_MAX_TOTAL_BYTES:
    "Files API：儲存區可容納的總位元組數；超出的上傳會以 413 `storage_quota_exceeded` 失敗（會先清除過期檔案）。0 表示不限。",
  YUNSHU_CONVERSATIONS_DIR:
    "Conversations API 儲存目錄（JSON，每個對話一個檔案）；未設定時為 `~/.yunshu/conversations`。",
  YUNSHU_CHAT_COMPLETIONS_DIR:
    "已儲存聊天補全的目錄（`store=true`；JSON，每筆補全一個檔案）；未設定時為 `~/.yunshu/chat_completions`。",
  YUNSHU_CHAT_COMPLETIONS_MAX: "保留的已儲存聊天補全數量；超過時淘汰最舊的。",
  YUNSHU_CONVERSATION_MAX_ITEMS:
    "Conversations API：單一對話可容納的項目數上限。",
  YUNSHU_COMPACT_MAX_TOKENS: "Responses 壓縮：模型所寫摘要的 token 數上限。",
  YUNSHU_AUTH_TOKEN:
    "Bearer 權杖。設定後，除 health、version 與 docs 外的所有請求都需要它；未設定時推論開放，但管理類端點被拒絕。",
  YUNSHU_ADMIN_WRITE_EXEC_SETTINGS:
    "允許 `PATCH /v1/yunshu/config`（主控台設定編輯器）修改會執行主機程式碼或存取任意主機路徑的設定：所有路徑類設定、`YUNSHU_MCP_SERVERS`、`YUNSHU_TRUST_REMOTE_CODE`、`YUNSHU_CODE_EXECUTION`、`YUNSHU_ALLOW_LOCAL_FILES`。預設關閉：這些設定經 HTTP 唯讀，請在主機上編輯設定檔；本設定本身也無法經 HTTP 修改。",
  YUNSHU_AUTH_DISABLED:
    "完全停用驗證（管理類端點也會開放），僅供本機開發使用。",
  YUNSHU_DEBUG_TREE_PROFILE:
    "除錯用：為 DFlash 樹驗證的每個階段（GDN、注意力、MLP、正規化、提交）計時，請求結束時記錄每輪平均。每個階段後都會同步，因此會拖慢解碼；只用來找出最耗時的階段。",
  YUNSHU_OBSERVE:
    "觀察模式（`yunshu serve --observe`）：未明確設定的觀測功能一次全開——/debug/* 路由、主機遙測、服務日誌、稽核日誌檔、logprobs 的 token id、生成擷取檔。明確設定的值優先。遙測約使 1K 後續 TTFT 增加 1.8%；速度基準測試請關閉。無權杖時 /debug/* 僅限本機。",
  YUNSHU_DEBUG_ROUTES:
    "掛載 `/debug/*` 診斷路由（engine、system、kv-cache、spec-decode 等），需要驗證權杖或 `YUNSHU_AUTH_DISABLED`；`/metrics` 一律掛載。",
  YUNSHU_DEBUG_STREAM_CAPTURE:
    "除錯輔助：每次 VLM 執行器生成都在此檔案追加一行 JSON，內含生成的 token id、交給閘道的文字片段及其串接結果，以便比對送出的回答與實際生成內容；未設定則關閉。",
  YUNSHU_ACTOR_IDENTITY: "稽核日誌中為已驗證請求記錄的身分。",
  YUNSHU_RATE_LIMIT_RPM:
    "每個用戶端的請求速率上限（每分鐘請求數）；0（預設）表示關閉。本機單人使用的引擎不需要，伺服器對其他機器開放時再設定。",
  YUNSHU_TRUSTED_PROXIES:
    "以逗號分隔的代理 IP，其 `X-Forwarded-For` 標頭會被信任。",
  YUNSHU_ALLOWED_HOSTS:
    "除了迴圈位址名稱外，本伺服器接受的 Host 名稱（以逗號分隔）。留空（預設）：綁定在迴圈位址的伺服器只接受迴圈位址的 Host 標頭（localhost、127.0.0.1、[::1]；可防 DNS rebinding），綁定 0.0.0.0 則不檢查。設定後，任何綁定位址都會檢查；'*' 表示關閉檢查。",
  YUNSHU_FOOTPRINT_SAMPLE_MS:
    "在背景執行緒中每 N ms 取樣本行程的 `phys_footprint`，並將峰值以 `yunshu_process_footprint_bytes` 匯出到 `/metrics`；0（預設）表示關閉。",
  YUNSHU_MAX_MEMORY_GB:
    "記憶體上限（GiB），例如 `48` 或 `48GB`（多模型模式，以及 batch runner 的載入預算與請求准入：請求會在佇列等候，而不是超出上限）；`disabled` 會關閉強制機制。未設定時為統一記憶體的 80%。",
  YUNSHU_MEMORY_ADMISSION:
    "batch runner：主機沒有足夠記憶體餘裕容納新請求的 KV 與預填工作區時（即時 macOS 可用記憶體、核心壓力、swap 增長、記憶體上限），請求留在佇列等候；可用記憶體低於保留量時釋出 APC RAM 項目；載入時依權重縮小 APC 預算。閒置伺服器的第一個請求一律放行。只影響排程，輸出不變。0 表示關閉。",
  YUNSHU_MEMORY_RESERVE_GB:
    "為 macOS 保留的空閒記憶體（GiB）。未設定時為實體記憶體的 5%，至少 4 GiB。也是釋出 APC RAM 項目的門檻。",
  YUNSHU_SSD_CACHE: "文字引擎：將前綴 KV 持久化到 SSD。",
  YUNSHU_SSD_CACHE_DIR: "文字引擎：SSD 前綴快取目錄。",
  YUNSHU_SSD_CACHE_MAX_GB:
    "文字引擎：SSD 前綴快取的大小上限（GiB），整個目錄（所有模型合計）共用一份預算。",
  YUNSHU_CACHE_RESERVE_PCT:
    "SSD 前綴快取（APC 與文字）：快取寫入不得占用的剩餘空間，以磁碟區百分比計。保留量取此值與 `YUNSHU_CACHE_RESERVE_GB` 中較大者，也會限制快取根目錄的實際上限。",
  YUNSHU_CACHE_RESERVE_GB:
    "SSD 前綴快取（APC 與文字）：磁碟區上至少保留的剩餘空間（GiB，見 `YUNSHU_CACHE_RESERVE_PCT`）。會使剩餘空間低於此值的寫入將被捨棄，溢寫暫停直到空間恢復。",
  YUNSHU_CACHE_STALE_DAYS:
    "SSD 前綴快取（APC 與文字）：檢查點命名空間超過此天數未使用，或其檢查點已不存在或已變更，會在淘汰其他內容之前先被移除（0 表示不依時間清除）。",
  YUNSHU_ESTREAM_RESIDENT:
    "MoE 專家串流：每層路由專家中常駐在記憶體（slot arena）的比例；其餘專家在路由器選中時從 checkpoint 檔案讀取。-1（預設）為自動：僅當權重加上 `YUNSHU_ESTREAM_CONTEXT_TOKENS` 對應的 KV 快取放不進記憶體預算時才串流。0 表示從不串流；0.05 至 1 表示固定使用該比例（1.0 會預先載入完整 arena）。無損：輸出與完全常駐時逐位元相同，代價是速度與 TTFT 變慢。需要 checkpoint 以堆疊專家（switch_mlp 張量）儲存。",
  YUNSHU_ESTREAM_CONTEXT_TOKENS:
    "自動專家串流規劃記憶體時採用的上下文長度：權重加上此 token 數的 KV 快取放不進時就串流專家。若模型勉強放得下，調高可服務更長的提示（會串流更多專家）。0 表示最小上下文。",
  YUNSHU_ESTREAM_PRUNE_COVERAGE:
    "有損，預設關閉。MoE 專家串流：丟棄每層的冷門路由專家。數值是保留的專家必須涵蓋該層已記錄路由流量的比例（0.97 = 用量最高、合計承載 97% 選擇的專家）；0 = 關閉。被丟棄的專家會從路由器遮蔽（top-k 在保留的專家上重新正規化）且不再載入，權重因此變小。輸出不再等同於檢查點：請先量測 KL 散度。需要路由設定檔；雜湊路由層保持完整。",
  YUNSHU_APC_DRAFT_WINDOW_GB:
    "在 APC 檢查點旁保留 DFlash 草稿模型上下文視窗的記憶體預算（GiB，每份約 0.1 GiB）。前綴命中時草稿模型直接使用保存的視窗，恢復接受率。無損：每個草稿都由主模型驗證。0 表示關閉。",
  YUNSHU_APC_CONVERSATION_IDLE_S:
    "Conversations remain active for this long, and the newest checkpoint (tip) within the window is protected from APC budget eviction: the most recent store or exact hit refreshes the bound. The default 1800 seconds covers production conversation gaps of 3-17 minutes; under memory pressure protected tips are still released (write-behind to SSD) before admission refuses anyone. 0 disables the protection.",
  YUNSHU_CHINESE_ENGLISH_PENALTY:
    "避免中文回答夾雜英文單字與簡體字：回答正在寫中文敘述時，把提示中沒出現過的小寫英文單字 token 的分數降低這麼多；提示以繁體中文撰寫時，含簡體專用字的 token 也一併降低。名稱、單位、程式碼、數學式、工具呼叫、思考內容，以及帶 schema 或文法的請求都不受影響，draft 仍照常運作。0（預設）為關閉；單一請求可用 chinese_english_penalty 自行設定。",
  YUNSHU_REPEAT_STOP_TOKENS:
    "回覆把同一段內容（一個詞到一個段落）重複至少三次、累積達這麼多 token 時就結束；finish_reason 仍是 length，x_yunshu.stopped_by 會寫 repeat。0（預設）表示從不。建議值 512：64 與 128 會誤切有許多相同行的程式碼與表格，256 仍會切掉很長的零或相同列。",
  YUNSHU_PREVENT_SLEEP:
    "產生回覆時不讓 Mac 因閒置而睡眠，遠端客戶端的回覆才不會中斷；螢幕仍可關閉。設為 0 則停用。",
  YUNSHU_VISION_CACHE_GB:
    "已編碼圖片特徵的記憶體（GiB），依圖片內容保存：含圖片的對話每一輪只需編碼新的圖片。未設定時約可容納目前模型的 64 張截圖，且不超過實體記憶體的 2%；記憶體吃緊時最先釋放。設為 0 則每次請求都重新編碼所有圖片。",
  YUNSHU_TTS_CACHE_DIR:
    "語音模型所需語言資料的資料夾（Kokoro 念英文用）。第一次念英文之前下載一次。",
  YUNSHU_APC_MEMORY_GB:
    "VLM 執行器前綴快取（APC）的記憶體預算（GiB）；0 表示停用。未設定時取扣除權重與系統／啟動值保留後剩餘記憶體的一半，上限為機器的四分之一與 1 GiB（SSD 層關閉或其磁碟區快滿時為 32 GiB），剩餘不足 1 GiB 時關閉。27B 檢查點每個快取 token 約需 130 KiB。",
  YUNSHU_APC_DISK:
    "APC 的 SSD 層：被記憶體淘汰的前綴檢查點（以及關閉時仍在記憶體中的）會寫入磁碟，之後讀回而非重新預填（位元精確、無損；27B 檢查點載回比預填快約 20 倍）。設為 0 則前綴快取只放記憶體。",
  YUNSHU_APC_DISK_DIR:
    "APC SSD 層的目錄；未設定時為 `~/.yunshu/cache/apc`（內建磁碟）。可放到高速磁碟區以保持內建磁碟乾淨。",
  YUNSHU_KV_PRECISION:
    "Qwen3.5 系列執行器解碼列的 KV 快取精度：`bf16`（無損）或 `int8`（KV 記憶體與讀取頻寬約為 0.53 倍，注意力有小幅誤差，以品質換記憶體）。選 int8 時每個解碼列的 KV 都是 int8，單一請求與併發請求一樣，推測解碼的草稿與驗證也讀取 int8 KV，所以回覆不會因為有沒有其他請求重疊而不同。預填與前綴快取維持 bf16。 文字 checkpoint 另可用 `auto`（KV 超過約 2 GiB 時改用 8 位元）與 `q2` / `q3` / `q4`（對應位元數）；除 `bf16` 外都是有損的。",
  YUNSHU_DECODE_ATTN_QUANT:
    "Inkling-2 模型稠密注意力投影的僅解碼量化副本（有損；速度對品質）：`off`（預設，使用精確的稠密權重）或 `8` / `6` 位元（affine，group 64），只用於單 token 解碼步驟。Prefill、verify 區塊與前綴快取仍用稠密權重；副本額外佔用注意力權重的 8/16 或 6/16 記憶體。在 Inkling-2-Mini 上實測：解碼快 7 至 13%，對稠密解碼的平均 KL 約 1e-3。",
  YUNSHU_APC_RESERVE_GB:
    "前綴快取（APC）在判斷是否把檢查點存入 RAM 時，要在 Metal 工作集之外保留的空閒記憶體（GiB）。會讓剩餘空間低於此值的檢查點會被跳過（`memory_skips`）。未設定時：若模型的預填工作區於載入時已量測（通用層），則依下一個請求在該檢查點的上下文所需（KV、展開與量測的預填工作區）估算，只要對話的下一輪仍放得下就會存入；其餘情況為工作集的十分之一（上游預設）。無損，僅影響排程。",
  YUNSHU_APC_PERSIST:
    "前綴檢查點何時寫入 APC SSD 層。'store'（預設）：存入後立即交給磁碟寫入執行緒（不在請求路徑上，以暫存檔加 rename 原子寫入，受磁碟上限與剩餘空間保留限制；同一對話較新的檢查點會取代舊的），所以伺服器被強制結束或當掉後重啟仍保有快取。'evict'：只在 RAM 淘汰它時以及正常關閉時寫入（SSD 寫入最少；強制結束會遺失仍在 RAM 中的部分）。",
  YUNSHU_APC_DISK_CHUNKS:
    "前綴快取 SSD 層：至少 32768 token 的檢查點改存成共用區段。逐 token 陣列中每個完整的 16384 token 區段存成一個以位元組雜湊命名的區段檔，長對話的下一輪只寫新增的區段，不必再整份重寫；SSD 上一個對話只留一份，而不是每輪一份。只有位元組完全相同才共用：還原結果與存入時位元一致。關閉：每個檢查點一個檔。設定額外儲存層時不使用。",
  YUNSHU_APC_DISK_PREFETCH:
    "前綴快取 SSD 層：當請求命中的前綴快取在 SSD 層、且其他請求正在解碼時，先由背景執行緒把檢查點檔案（及其共用區塊）讀進作業系統頁面快取，讀完才讓請求進入，還原時就不再讓所有解碼中的請求卡在磁碟上。等待有上限（60 秒），且只在其他請求執行時生效；已在頁面快取中的檔案不會重讀。無損：只讀取檔案位元組。關閉：由還原流程自己讀檔。",
  YUNSHU_SHARED_PREFIX:
    "還原同一個前綴快取檢查點的並行請求，共用其注意力 K/V 列，而不是各持一份私有副本（Qwen4 與 Flash-Next 模型，已快取 4096 個 token 以上）。無損：以兩個指標讀取完全相同的位元。實驗性。關閉：每個請求各取得一份私有補齊副本。",
  YUNSHU_APC_DISK_GB:
    "APC SSD 層的大小上限（GiB），整個目錄共用一份預算（跨命名空間先淘汰最久未使用的檔案；0 表示不設上限，仍受剩餘空間保留限制）。未設定時為磁碟區的四分之一，最多 64 GiB。27B 檢查點每個 token 約 130 KiB，因此 64 GiB 約可容納 500K token。",
  YUNSHU_PREFILL_MATMUL:
    "VLM prefill 矩陣乘法。通過資格的 27B／M5 Max／MLX 0.32.3 以上路徑在 stock 下，每段都使用 NAX；短段補至 64 列再裁切，窄閘與詞彙 head 保留逐列不變的 lane 算術。lane 使用全 lane 路徑。decode／verify 保留原 kernel，APC 以獨立算術 namespace 隔離。",
  YUNSHU_GIL_SWITCH_MS:
    "服務程序：一個 Python 執行緒持有 GIL 多久（毫秒）後，要讓給其他想用的執行緒。CPython 預設的 5 ms 會讓事件迴圈在生成執行緒跑 Python 時最多晚 5 ms 才醒（27B 解碼：迴圈延遲 p99 5.3 ms，0.5 ms 降為 2.0 ms；tokens/s 不變）。僅影響排程，輸出不變；0 表示沿用 CPython 預設。",
  YUNSHU_PLE_READ_THREADS:
    "Qwen3.8-Flash-Next 從 SSD 讀取 n-gram 嵌入（PLE）時，用多少執行緒平行讀取每個 token 的 48 列 PLE，而不是逐列讀取（新文字每個 token 約省 7 ms）。讀出的資料逐位元相同，輸出不變；0 表示沿用上游逐列讀取。",
  YUNSHU_PLE_ROW_CACHE:
    "Qwen3.8-Flash-Next：decode 與 MTP 草稿重複讀取的 PLE 列保留在記憶體快取中（預設 200000 列，約 100 MB）。設為 0 關閉。",
  YUNSHU_PLE_ROWS_DIR:
    "Qwen3.8-Flash-Next 搭配 ssd-rows：重新排列後的 PLE 表所在目錄（每個模型約 32 GB）。未設定時用 ~/.yunshu/cache/ple。",
  YUNSHU_PLE_STORAGE:
    "Qwen3.8-Flash-Next 的 n-gram 嵌入（PLE）表放在哪裡。auto（預設）：已用 `yunshu prepare` 準備過就用 ssd-rows，否則 ssd。ssd 直接從模型檔讀取需要的列，約 30 GB 的表不進記憶體（oQ2.5e 峰值 82.9 → 54.5 GB，輸出不變）；memory 則像一般權重一樣載入。",
  YUNSHU_PREFILL_BUFFER_CACHE_GB:
    "VLM 執行器：在預填步驟之間保留的 MLX 已釋放緩衝快取大小（GiB）。未設定時為實體記憶體的 5%，最多 6 GiB；常駐權重讓記憶體餘裕很少時改為 0.5 GiB（可壓低超大模型長預填的峰值）。可讓長前綴還原的緩衝在請求之間保持熱狀態；0 表示沿用上游每個區塊後清除。僅影響配置器，輸出不變。",
  YUNSHU_PREFILL_GDN:
    "VLM prefill 遞迴。chunked 在通過資格的 27B 路徑，對每段都使用 chunked GDN，短尾以 identity updates 補至 64 列且保留 fp32 state；可續算切點只允許絕對 64 對齊。step 停用 split-invariant 模式；decode／verify 不變。",
  YUNSHU_PREFILL_ATTENTION:
    "VLM prefill attention。通過資格的 27B／M5 Max／MLX 0.32.3 以上路徑，tile 對所有 query 長度使用 BQ32，包含非對齊短尾；其他設定保留 1024 列門檻。stock 停用 split-invariant 模式。APC namespace 納入此算術；decode／verify 不變。",
  YUNSHU_APC_DISK_TIERS:
    "SSD 目錄之下的其他 APC 儲存層，以逗號分隔的 `PATH[@GiB]`（外接 SSD、HDD、NAS）。啟動時會量測各磁碟區並依讀取速度排序；被淘汰的檢查點會下移而非刪除，且僅在還原比重新預填更快時才由該層服務命中。未掛載的層會略過。無損；未設定則只用 SSD。",
  YUNSHU_APC_DISK_ENCODING:
    "較低層 APC 儲存（`YUNSHU_APC_DISK_TIERS`）保存檢查點的方式：`raw`（SSD 檔案的副本）、`zstd`（無損的位元組平面重排加 zstd），或 `auto`（僅在實測能提升有效讀取頻寬時使用 zstd，例如慢速磁碟與網路共享）。絕不有損。",
  YUNSHU_APC_WARM:
    "APC WARM 層：前綴檢查點離開記憶體（HOT）層、進入 SSD 之前的處理方式。`off`：直接寫入 SSD；`lossless`：壓縮後留在記憶體（位元精確，耗用 CPU）；`int8`／`int4`：注意力 K/V 以量化碼保存（有損；SSD 層仍保留精確狀態）。WARM 層占用 APC 記憶體預算中 `YUNSHU_APC_WARM_SHARE` 的比例。",
  YUNSHU_APC_WARM_SHARE:
    "啟用 `YUNSHU_APC_WARM` 時，WARM 層占 APC 記憶體預算（`YUNSHU_APC_MEMORY_GB`）的比例，其餘由 HOT 層使用；APC 記憶體總量不會增加。",
  YUNSHU_MEDIA_MAX_IMAGE_BYTES: "請求可透過 URL 引用的圖片大小上限（位元組）。",
  YUNSHU_MEDIA_INSECURE_SSL: "TLS 驗證失敗時，改用不驗證的方式重試圖片下載。",
  YUNSHU_MTP:
    "Qwen3.5 系列 VLM：使用檢查點的 MTP 頭進行草稿（批次不變；開啟與關閉推測解碼結果相同）。",
  YUNSHU_DRAFT:
    "Qwen3.5 系列 VLM：推測解碼草稿覆寫。可填 DFlash 草稿模型目錄；`mtp` 強制使用檢查點的 MTP 頭；`dmtp` 同時使用 MTP 頭與相符的 DFlash2 草稿模型（每一輪採用量測較快者；免訓練，不是論文中訓練的轉接器）；`off` 停用草稿。未設定時，若模型目錄或 Hugging Face 快取中有相符的 DFlash2 草稿模型則自動使用，否則使用 MTP 頭。",
  YUNSHU_SPEC_CALIBRATE:
    "Qwen3.5 系列 VLM：自動選擇會用檢查點 MTP 頭時，首次暖機以一段短的貪婪請求分別在有頭與無頭下解碼（在本行程內，不再載入第二份模型），採用較快者並依裝置與檢查點記住。推測解碼開啟與關閉輸出相同，因此此選擇不影響輸出。關閉時改由靜態的各規格表決定。",
  YUNSHU_MTP_BLOCK_SIZE:
    "草稿區塊大小（對 DFlash 而言是其依接受率調整的深度上限）。未設定時，Flash-Next（qwen4）的 MTP 為 2，其他 MTP 為 6，DFlash 為草稿模型訓練時的區塊大小。",
  YUNSHU_SPEC_COPY_ROWS:
    "Qwen3.5 系列 round driver 上的 DFlash 草稿：提示詞複製回合可使用的驗證列數（複製草稿數 = 列數 - 1；低於 3 時關閉複製回合）。複製回合會在提示詞與已生成文字中找出目前尾端最長的先前出現處，提出其後續內容；複製的草稿由同一次驗證檢查，因此輸出不變（貪婪：與一般解碼相同；取樣：keyed-sampler 精確）。引用上下文的代理、程式碼編輯與多輪流量，每回合可提交數倍的 token。受一般 guide 約束或強制 token 的列不做複製。寬度受後端認證驗證寬度限制（密集通道投影且相容 tile attention 為 32，否則為 8），也受 driver 的 32 列批次上限限制。預設 32 列（2026-10-20 32K 篩選，DFlash code +14.5%，輸出相同）。MTP 草稿的列在 round driver 上沒有提示詞複製草稿器，因此不受此值影響。",
  YUNSHU_DRAFT_BITS:
    "Qwen3.5 系列 DFlash 草稿模型的權重位元數：8（預設）、4，或 0 表示保留原出貨的 bf16。草稿由目標模型驗證，因此任何值的輸出 token 都相同；位元數越少，草稿模型每回合讀取的位元組越少，但接受率可能下降。",
  YUNSHU_DFLASH_POSITIONS:
    "Qwen4（Flash-Next）DFlash2：每回合最多可用的草稿位置數。實際深度依每種批次形狀實測的每毫秒 token 數自動選擇，這個值只是上限。0 表示草稿模型訓練時的區塊減一（7）。",
  YUNSHU_SPEC_TREE:
    "Qwen3.5 系列 DFlash 推測樹：round driver 會為每個 DFlash 列自行建立草稿樹，此值不決定是否建樹。`auto`（預設）另外會在載入時預先編譯快速樹驗證核心（需提示詞複製已啟用且支援的密集 27B 通道），使第一個長請求不必再等待這些 Metal 編譯；`off` 與 `tree` 對服務路徑沒有額外作用（`tree` 會把掛鉤裝進 mlx-vlm 的單請求迴圈，服務路徑不會呼叫該迴圈）。相同 seed 下，推測與一般解碼的 token 和請求的 logprobs 保持一致。",
  YUNSHU_NGRAM_DEFAULT:
    "文字模型：預設對貪婪請求啟用無損的 n-gram 推測解碼（也可由單次請求的 `spec_decode` 啟用）。在重複性高的輸出上有優勢。",
  YUNSHU_SPEC_PROPOSER: "文字模型：n-gram 推測解碼所用的提案器類型。",
  YUNSHU_GENERIC_HEAD:
    "通用層（round driver）：所服務模型附帶的草稿頭（DeepSeek-V4-Flash DSpark）。`off`（預設）不載入；`request` 對帶 spec_decode 的請求進行草擬；`default` 另對每個貪婪列進行草擬。",
  YUNSHU_GEMMA4_ASSISTANT:
    "文字 Gemma-4 模型：輔助草稿模型目錄（共用 KV 的推測解碼草稿模型）。",
  YUNSHU_BG_STREAM_MAX_FRAMES:
    "Responses 背景串流：每條串流保留在記憶體中、供重新連線的 SSE frame 數（預設可涵蓋 64K token 的回覆）。超過上限時丟掉最舊的 frame，比它更早的重新連線會收到 410 錯誤。",
  YUNSHU_BG_STREAMS_MAX_LIVE:
    "可同時執行的 Responses 背景串流數；達到上限時新的背景串流會收到 429 錯誤。",
  YUNSHU_STREAM_STALL_S:
    "單一回應寫入可被阻塞的秒數，超過即視為用戶端已斷線（用戶端保持連線但不再讀取）。該請求隨即走正常的斷線流程：取消其 row 並釋放 KV。每次寫入都在上限內完成的慢速用戶端不會被切斷；0 = 不設上限。",
  YUNSHU_SDPA_CHUNK:
    "M1–M4、head_dim 256：將原生長 prefill 注意力的後備路徑依查詢列分塊，讓分數張量維持在 1 GiB 以下（選用：與原生路徑不完全逐位相同，因果遮罩約差 1 個 bf16 ulp）。",
  YUNSHU_JUMP_FORWARD:
    "文字模型：JSON schema 輸出中由文法強制決定的結構性 token 直接輸出，不經過前向傳遞。",
  YUNSHU_JSON_SCHEMA_ENGINE:
    "負責 JSON schema 與 `json_object` 約束解碼遮罩的引擎：`llguidance`（248K 詞表上每 token 遮罩中位數約 0.25 ms；屬性依 schema 順序）或 `inhouse`（Python 狀態機，中位數約 3 ms；屬性順序不拘）。llguidance 無法編譯的 schema，在內建引擎支援時會退回內建引擎。",
  YUNSHU_GRAMMAR_PREWARM:
    "模型載入時在背景建立 llguidance 詞元表，使第一個約束請求不必花約一秒走訪詞彙表。每種遮罩寬度約佔用 0.45 GiB 原生堆積；設為 0 則於首次使用時建立。",
  YUNSHU_QUANT_MODE:
    "載入時在記憶體中量化權重（有損，以品質換記憶體）：`mxfp4`、`nvfp4`、`mxfp8` 或 `affine`（留空則維持檢查點原樣）。",
  YUNSHU_QUANT_CONFIG:
    "`affine` 記憶體內量化的位元數與群組大小：JSON（含 `bits` 與 `group_size` 鍵）或 `bits`／`bits,group` 格式。",
  YUNSHU_GC_POLICY:
    "VLM 執行器的 Python 循環回收策略：`defer`（預設）凍結啟動堆積，並在請求到達至第一個 token 之間暫停回收，避免第 2 代回收延遲首個 token；`freeze` 僅凍結；`default` 為 Python 原生行為。輸出不變。",
  YUNSHU_NEXT_TURN_PREFILL:
    "回覆後閒置時，以 prefill 算術預演下一輪 assistant 文字並存 APC，不重用 decode KV。預設 stride 在通過資格的 27B 路徑停在 assistant 結束前最後的絕對 64 對齊位置；其他路徑保留完整 atom。相同對話可接手執行中預演，其他請求取消。off 停用；boundary／exact 在舊路徑保留額外 assistant-end 切分且可能改變浮點捨入。",
  YUNSHU_NEXT_TURN_DELAY_S:
    "回覆後至開始下一輪預演的秒數。預設 0.3，讓立即追問（代理迴圈）在預演開始前抵達而只需預填一次，較晚的相符追問則接手執行中的工作；0 表示閒置即開始，立即追問會多花約 0.15–0.25 秒（預演加一次短尾請求）。有前景請求等待時不啟動預演。",
  YUNSHU_APC_REFERENCE_MIN_GB:
    "前綴快取：K/V 至少達此 GiB 的提示，其最後一個規劃檢查點改以「參照檢查點」保存：已結束的列把自己的緩衝區移入快取，檢查點不需第二份複製（1M token 的 Qwen4 對話否則要複製 25 GiB 並使用 swap）。內容與複製版逐位元組相同。0 一律複製；尚未支援的快取型別（27B）照舊複製。",
  YUNSHU_QSA_SPARSE_PREFILL:
    "Qwen3.8-Flash-Next（qwen4_exp），M5 級 GPU：在張量單元上執行提示列的索引稀疏 QSA 注意力，每個（列，key 頭）一個執行緒群組，共用同一 key 頭的 12 個 query 頭作為一個矩陣乘運算元，選中的 key 只讀一次，取代上游對每個 query 頭重複讀取選中 key 的純量核心。每一列的結果只取決於該列，因此預填與分塊方式無關；算術與上游不同（fp32 累加順序不同，並非品質變化）。解碼與推測驗證不受影響。預設開啟：Flash-Next oQ2.5e 的 8K/32K/128K 冷 TTFT 分別降低 25/24/20%，推測開關一致與快取命中一致仍成立，輸出比原生核心更接近 fp32 注意力參考（KLD 0.0685 對 0.0731）。關閉：使用上游純量核心。",
  YUNSHU_QSA_ZEN_SELECT:
    "Qwen4 / Qwen3.8-Flash-Next（qwen4_exp）QSA 索引器 prefill（提示列至少 64 token、block 數多於 top-k）：改用移植的 ZenQSA-Metal block indexer 評分並挑選 pooled block，而非 fp32 矩阵乘加上每列一個 1024 執行緒群組。評分在 M5 張量單元上執行，每執行緒群組 64 列共用每塊 32 個 pooled key，所以一块 key 每 64 列只讀一次；挑選是 12-bit 直方圖，加上只在執行緒群組記憶體中細切切割 bin 的 ballot pass。除了末位元不同的分數可能翻轉切割處的近平手之外，挑選結果相同。解碼與投機驗證不受影響。預設開啟：32K–128K 的 fp32 矩陣乘挑選加速 1.27–1.34 倍、128K 冷 TTFT 減少 7.2% 且輸出相同，品質閘門九條路徑全部 bit-identical 通過。剩餘列與不合規形狀（少於 64 列、block 數不多於 top-k、非 bf16）一律走 fp32 矩陣乘路徑。關閉時全部列走 fp32 路徑。",
  YUNSHU_QWEN4_OMLX_DECODE:
    "Qwen3.8-Flash-Next / Qwen4：單列（one packed row）的純解碼改用 oMLX 的 hyper-connection 與路由 MoE 解碼 kernel，取代引擎自己的 kernel。多列並行、驗證視窗與預填仍使用引擎自己的 kernel。算術為 oMLX 的，品質由 yunshu-verify quality 判定。關閉：使用引擎自己的 kernel（僅供 A/B）。",
  YUNSHU_DRAFT_MODEL:
    "外部 mlx-lm 草稿檢查點（一般語言模型草稿，而非訓練過的 EAGLE 頭）。",
  YUNSHU_REALTIME_OMNI:
    "Realtime 連線上的原生 Qwen3-Omni 語音：`auto`（提供可說話的模型時啟用）、`on` 或 `off`（改用 ASR、LLM、TTS 串接流程）。",
  YUNSHU_OMNI_MODEL:
    "語音路徑所用的模型（與所服務模型不同時設定；omni 模型作為服務模型時會自動沿用）。",
  YUNSHU_OMNI_PRELOAD: "開機時預熱 omni 模型，讓第一個語音請求不必冷啟動。",
  YUNSHU_OMNI_THINKER_MAX:
    "omni Thinker 每個語音回合最多寫出的 token 數（口語回覆的長度上限）。",
  YUNSHU_OMNI_PERSONA:
    "請求未提供時使用的 Realtime 系統角色設定；空字串表示停用。未設定時使用內建的簡潔口語風格。",
  YUNSHU_REALTIME_SILENCE_MS: "伺服器端 VAD：模型回答前的停頓時間（ms）。",
  YUNSHU_REALTIME_BARGE_IN_MS: "在模型回覆途中打斷它所需的持續說話時間（ms）。",
  YUNSHU_REALTIME_VAD_THRESHOLD: "伺服器端 VAD 的語音偵測門檻。",
  YUNSHU_REALTIME_PREFIX_PADDING_MS:
    "伺服器端 VAD：偵測到語音之前保留的音訊長度（ms）。",
  YUNSHU_REALTIME_VAD: "伺服器端 VAD 實作：`energy` 或 `silero`。",
  YUNSHU_REALTIME_VAD_MODEL:
    "`YUNSHU_REALTIME_VAD=silero` 時使用的 Silero VAD 模型 id。",
  YUNSHU_REALTIME_TURN_MODEL:
    "已轉換的 Fish ATD 檢查點：`semantic_vad` 回合偵測（回合開始與結束、附和語、暫存草稿回覆）使用它。未設定時 `semantic_vad` 使用能量 VAD。",
  YUNSHU_REALTIME_AUDIO_INPUT:
    "Realtime 串接模式下，針對宣告支援音訊輸入的聊天模型：`direct` 直接把送出的音訊交給它，`transcript` 交給它 ASR 模型的文字。在量測支持直接聽之前，`auto` 等同 `transcript`。工作階段可用 `input_audio_mode` 覆寫。",
  YUNSHU_REALTIME_TURN_SESSIONS:
    "可同時使用回合模型的 Realtime 工作階段數，0 表示不限制；超出限制的工作階段使用能量 VAD、會收到通知，並在有空位時使用回合模型。每個工作階段最多占用約 0.65 GB，並在共用的 GPU 執行緒上每 320 ms 執行一次。",
  YUNSHU_TTS_STREAM_INTERVAL:
    "串流語音（Qwen3-TTS、Orpheus、CSM、Drama-3）每塊音訊的秒數，最小 0.08。越短開始和停止越快；0 表示每段只送出一塊。",
  YUNSHU_REALTIME_MAX_INPUT_AUDIO_BYTES:
    "Realtime：可緩衝的輸入音訊大小上限（位元組）。",
  YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS:
    "Realtime：每個工作階段保留的對話項目數。",
  YUNSHU_DIFFUSION_SCHEDULER: "圖像生成取樣器覆寫（留空則使用管線自帶的）。",
  YUNSHU_IMAGE_QUANTIZE:
    "圖片模型載入時量化成幾位元（0 = 照檔案原樣）。有損，所以預設關閉：8 能保持構圖與顏色，4 畫出的構圖會不同。檔案本身已量化的部分以檔案為準。",
  YUNSHU_IMAGE_METADATA:
    "把生成圖片用的提示詞、種子、步數、大小與模型名稱寫進圖片本身。預設關閉：圖片分享出去時，裡面的提示詞任何人都看得到。",
  YUNSHU_MCP_CONFIG:
    "列出工具伺服器的 MCP 用戶端設定檔（JSON）。未設定時讀取 `~/.yunshu/mcp.json`（如果存在）。",
  YUNSHU_MCP_SERVERS:
    "以 JSON 陣列指定的 MCP 工具伺服器（`YUNSHU_MCP_CONFIG` 的替代方式）。",
  YUNSHU_WEB_SEARCH_PROVIDER:
    "伺服器端 `web_search` 工具的搜尋後端。`auto` 依序選用第一個已設定的 searxng、brave、tavily、exa；`none` 表示停用。未設定時，請求會收到 API 的 `unavailable` 錯誤並附上提示。",
  YUNSHU_SEARXNG_URL:
    "自行架設的 SearXNG 實例的基礎 URL（需啟用 JSON 輸出），例如 `http://127.0.0.1:8080`；是推薦的注重隱私的預設選擇。",
  YUNSHU_BRAVE_API_KEY: "Brave Search API 金鑰。",
  YUNSHU_TAVILY_API_KEY: "Tavily API 金鑰。",
  YUNSHU_EXA_API_KEY: "Exa API 金鑰。",
  YUNSHU_WEB_SEARCH_RESULTS: "每次 `web_search` 呼叫回傳的結果數。",
  YUNSHU_WEB_SEARCH_CACHE_TTL:
    "同一 `web_search` 查詢在記憶體中直接回應、不再詢問後端的秒數。0 表示停用快取。",
  YUNSHU_WEB_FETCH:
    "提供伺服器端 `web_fetch` 工具（不需要搜尋供應商）。關閉時，`web_fetch` 請求會收到 `unavailable` 錯誤。",
  YUNSHU_WEB_FETCH_ALLOW_PRIVATE:
    "允許 `web_fetch` 存取私有、回送與本機鏈路位址。關閉（預設）時會封鎖這些位址，包含重新導向與 DNS 解析之後（SSRF 防護）。",
  YUNSHU_WEB_FETCH_MAX_BYTES: "`web_fetch` 下載的回應主體大小上限。",
  YUNSHU_WEB_FETCH_TIMEOUT: "`web_fetch` 等待網頁的秒數。",
  YUNSHU_WEB_FETCH_MAX_TEXT_CHARS:
    "交給模型的擷取網頁文字會截斷至此字元數（請求的 `max_content_tokens` 可進一步調低）。",
  YUNSHU_CODE_EXECUTION:
    "在本機於 Anthropic sandbox-runtime（srt；選用，需要 Node 22.12 以上）內提供程式碼執行工具（Anthropic `code_execution_*`、OpenAI Responses 的 `code_interpreter` 與託管 `shell`、OpenAI `/v1/containers` API）。關閉時宣告這些工具的請求回 400；開啟但沒有 srt 時回 503，絕不在沙盒外執行。",
  YUNSHU_CODE_EXECUTION_ROOT:
    "存放程式碼執行容器的目錄（每個容器一個子目錄，權限 0700）。",
  YUNSHU_CODE_EXECUTION_TIMEOUT:
    "單次程式碼執行呼叫可執行的牆鐘秒數，超過即終止；同時作為 CPU 時間上限。Python cell 等待客戶端工具結果的時間不計入。",
  YUNSHU_CODE_EXECUTION_MEMORY_MB:
    "單次程式碼執行呼叫可使用的常駐記憶體（MB），以整個行程群組取樣；超過即終止。OpenAI 容器的 `memory_limit` 只能再往下調。",
  YUNSHU_CODE_EXECUTION_NETWORK_ALLOW:
    "沙盒可連線的主機，以逗號分隔（`example.com`、`*.example.com`、`host:443`）。留空：完全沒有網路，包含 loopback。OpenAI 容器的 `network_policy` 只能縮小這份清單。",
  YUNSHU_CODE_EXECUTION_TTL_MIN:
    "程式碼執行容器閒置多少分鐘後，連同其檔案一併刪除。OpenAI 容器的 `expires_after.minutes` 只能縮短。",
  YUNSHU_MCP_CONNECTOR:
    "提供 MCP 連接器：Anthropic 的 `mcp_servers` 與 OpenAI Responses 的 `mcp` 工具由本伺服器執行，並透過可串流 HTTP／SSE 連線到指定的 MCP 伺服器。",
  YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE:
    "允許 MCP 連接器存取私有與回送的 MCP 伺服器（本機工具伺服器是常見情況）。關閉時僅限公開位址。",
  YUNSHU_MCP_CONNECTOR_TIMEOUT:
    "MCP 連接器單次呼叫（initialize、`tools/list`、`tools/call`）可耗用的秒數，含 DNS 解析。",
  YUNSHU_MCP_CONNECTOR_MAX_BYTES:
    "MCP 連接器伺服器單次回覆（JSON 主體或單一 SSE 事件）解壓縮後的大小上限。",
  YUNSHU_SERVER_TOOL_MAX_ITERATIONS:
    "單一請求最多可進行的「生成、執行工具、繼續」回合數。到達上限的該回合不再提供伺服器工具，模型會從已收集的結果作答。",
  YUNSHU_MODEL_ALIASES:
    "多模型模式：將代理要求的模型名稱（`claude-sonnet-4-5`、`opus`、`gpt-5`）對應到實際提供的模型，格式為「模式到模型 id」的 JSON 物件；模式可為完整名稱、`prefix*` 或 `*`（先符合者優先；真實模型名稱永遠優先）。單一模型模式本來就會回應所有名稱。",
  YUNSHU_LOG_LEVEL: "Yunshu日誌記錄器的日誌等級（第三方記錄器維持 WARNING）。",
  YUNSHU_AUDIT_LOG_FILE: "同時將稽核日誌寫入此檔案。",
  YUNSHU_LOG_MAX_MB:
    "服務日誌（launchd）：日誌檔達到此大小（MiB）時輪替；0 表示關閉依大小輪替。",
  YUNSHU_LOG_ROTATE_HOURS:
    "服務日誌：距上次輪替超過此小時數時也進行輪替；0 表示關閉依時間輪替。",
  YUNSHU_LOG_KEEP: "服務日誌：保留的已輪替檔案數（gzip 壓縮，機密已遮蔽）。",
  YUNSHU_LOG_RETENTION_DAYS:
    "服務日誌：刪除超過此天數的已輪替檔案；0 表示保留至 `YUNSHU_LOG_KEEP` 將其清除為止。",
  YUNSHU_SERVE_LOG:
    "每完成一次生成請求，就將一行僅含數字的 JSON（耗時、token 數、推測解碼接受率、快取層、並行度、arm、build）寫入本機有大小上限並會輪替的檔案。絕不包含提示詞、輸出或 token id。預設關閉，資料不會離開本機。",
  YUNSHU_SERVE_LOG_DIR:
    "服務紀錄（serve log）的目錄；未設定時為 `~/.yunshu/logs`。",
  YUNSHU_SERVE_LOG_MAX_MB:
    "服務紀錄：達到此大小（MiB）時輪替；搭配 `YUNSHU_SERVE_LOG_KEEP`，目錄大小上限為 max * (keep + 1)。",
  YUNSHU_SERVE_LOG_KEEP: "服務紀錄：保留的已輪替檔案數。",
  YUNSHU_ARM:
    "在服務紀錄中記錄本伺服器所執行設定組（arm）的標籤，用於離線 A/B 分析；不會改變任何行為。",
  YUNSHU_GATEWAY_URL: "`yunshu` CLI 用戶端指令所使用的伺服器 URL。",
  YUNSHU_API_KEY:
    "用戶端：`yunshu` CLI 送給伺服器的 Bearer 金鑰（`yunshu statusline`），也會傳給 `yunshu launch` 啟動的程式開發代理（Codex 以它作為供應商金鑰）。伺服器不會讀取它；伺服器端請設定 `YUNSHU_AUTH_TOKEN`。",
  YUNSHU_HF_ENDPOINT:
    "`yunshu serve` 使用的 Hugging Face Hub 端點（會匯出為 `HF_ENDPOINT`）。",
  YUNSHU_HISTORY_INTERVAL_S:
    "主控台歷史：記憶體內歷史環取樣的間隔秒數（吞吐、請求數、記憶體、TTFT 百分位，供 GET /v1/yunshu/history 使用）；0 表示關閉取樣。環的大小固定，不會增長。",
  YUNSHU_HISTORY_HOURS:
    "主控台歷史：歷史環保留的小時數（容量 = 小時數 × 3600 ÷ 取樣間隔，啟動時一次配置；5 秒間隔下 12 小時約 0.4 MiB）。",
  YUNSHU_EVALS_DIR:
    "Evals API 本機 JSON 儲存的資料夾；未設定時為 `~/.yunshu/evals`。",
  YUNSHU_MEDIA_MAX_VIDEO_BYTES: "請求以網址引用的影片大小上限（位元組）。",
  YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT:
    "聯合搜尋每個來源的期限（秒）；慢的來源不會拖住整個查詢。",
  YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT:
    "每個付費搜尋服務（Tavily、Brave、Exa、Serper、Perplexity、Mojeek）每天最多呼叫幾次；0 = 不設上限。自動搜尋只在免費來源少於 3 筆結果時才使用付費服務。",
  YUNSHU_WEB_SEARCH_HEALTH_FILE:
    "搜尋來源健康狀態的小型快照檔（不含查詢、搜尋結果或憑證），供 `yunshu config` 讀取。",
  YUNSHU_WEB_SEARCH_DISABLED:
    "自動網路搜尋中要排除的搜尋來源，以逗號分隔（例如 ddg_html,mwmbl），不論有沒有設定金鑰。控制台的搜尋來源頁會寫入。",
  YUNSHU_WEB_DDG:
    "在自動網路搜尋中加入 DuckDuckGo HTML。測試主機上每個請求都被要求機器人驗證，因此預設關閉；明確指定 provider=ddg_html 也算啟用。",
  YUNSHU_WEB_MWMBL:
    "在自動聯合搜尋中加入 Mwmbl 開放小型網站索引（資料為 CC-BY-NC-SA 4.0，限非商業）；明確指定 provider=mwmbl 也算同意。",
  YUNSHU_WEB_KEYLESS:
    "允許不需金鑰的 DuckDuckGo（盡力而為，可能被封鎖）與 Wikipedia 搜尋；查詢文字與 IP 會離開這台機器。",
  YUNSHU_MOJEEK_API_KEY:
    "Mojeek 獨立索引的 API 金鑰；設定後會加入自動聯合搜尋。",
  YUNSHU_MARGINALIA_API_KEY:
    "明確選用 Marginalia 小型網站搜尋；公開 API 資料為 CC-BY-NC-SA 4.0（非商業），商業金鑰另有條款，沒有預設的公用金鑰。",
  YUNSHU_SERPER_API_KEY: "Serper（Google 搜尋結果）的 API 金鑰。",
  YUNSHU_PERPLEXITY_API_KEY:
    "Perplexity Search 的 API 金鑰（原始搜尋結果，不是 Sonar）。",
  YUNSHU_WEB_RESEARCH:
    "用來源頁面、不受信任的摘錄與本機排序補強搜尋摘要；穩定的選用功能，品質評估前不預設開啟；擷取的網址會離開這台機器。",
  YUNSHU_WEB_RENDER:
    "進階 Tavily 擷取／爬取／地圖在遇到只有 JavaScript 外殼的頁面時，改用本機 Chromium 後備（需 web-render 套件與已安裝的 Playwright Chromium；只發同源 GET，不帶 cookie，不會自動下載瀏覽器）。",
  YUNSHU_WEB_RESEARCH_BUDGET: "補強搜尋摘要的整體期限（秒，最多 4）。",
  YUNSHU_WEB_RESEARCH_PAGES: "每次補強最多取用的來源頁面數（上限 6）。",
  YUNSHU_WEB_RESEARCH_MODEL:
    "已載入的本機嵌入模型 id；不會自動載入模型，沒有或不可用時只用 BM25。建議 Qwen3-Embedding-0.6B。",
  YUNSHU_TELEMETRY:
    "免權限的 Apple 功耗、GPU 與溫度取樣器（`on` 或 `off`）；需重新啟動。",
  YUNSHU_TELEMETRY_INTERVAL_S: "主機遙測取樣間隔（秒）；需重新啟動。",
  YUNSHU_SERVE_LOG_RETENTION_DAYS:
    "歷史 API 中繼資料的保留天數；0 代表不依時間過濾。",
  YUNSHU_CONSOLE:
    "`yunshu serve` 同時以並行程序啟動主控台程序（網頁主控台、文件、歷史紀錄器）。它不載入 MLX，引擎重新啟動或當機時仍持續運作。`--no-console` 可關閉。",
  YUNSHU_CONSOLE_HTTPS_PORT:
    "主控台同時以 HTTPS 提供的連接埠，憑證由主控台自己製作。從其他裝置開啟時，瀏覽器只在 HTTPS 網頁提供麥克風、鏡頭和通知。未設定：主控台對區域網路開放時使用下一個連接埠；0 為關閉。",
  YUNSHU_CONSOLE_PORT:
    "主控台程序的連接埠。8100 避開引擎的 8000 與常見的開發伺服器。",
  YUNSHU_HOST:
    "引擎的綁定主機（--host 優先）。127.0.0.1 只服務本機；0.0.0.0 也服務區域網路（此時請設定驗證權杖）。",
  YUNSHU_CONSOLE_HOST:
    "主控台程序的綁定主機。未設定時：並行啟動沿用引擎的主機，單獨執行為 127.0.0.1（0.0.0.0 也服務區域網路）。",
  YUNSHU_CONSOLE_ENGINE:
    "主控台程序監看並轉送請求的引擎網址。未設定時：啟動它的引擎，否則為 http://127.0.0.1:8000。",
  YUNSHU_HOME:
    "狀態目錄：API 金鑰、主控台權杖、已儲存的物件、日誌與設定。第二個實例使用自己的值時不會動到第一個的資料。未設定：~/.yunshu。",
  YUNSHU_OPEN_LAN_TOOLS:
    "沒有權杖也沒有 API 金鑰時：允許其他機器使用付費網頁搜尋、程式碼執行與 MCP 伺服器。關閉（預設）：僅限這台 Mac。",
  YUNSHU_BEHIND_PROXY:
    "引擎或主控台前面有反向代理或通道時開啟：任何來源位址都不算擁有者，金鑰、設定、模型檔與程式代理在這台 Mac 上也要管理員權杖或管理員金鑰。關閉（預設）：這台 Mac 上直接連入的呼叫者就是擁有者。",
  YUNSHU_AGENT_FROM_LAN:
    "允許其他機器以管理員憑證操作主控台的程式代理。關閉（預設）：代理只回應這台 Mac，它會在這裡改檔案、執行指令。",
  YUNSHU_AGENT_ROOTS:
    "主控台內嵌程式代理可以工作的目錄，以逗號分隔（預設 ~/Projects）。代理只能開啟這些目錄內的專案，不能碰外面；每次寫檔與執行指令都先詢問。列入的目錄，任何具 admin 權限的主控台使用者都能在其中工作。",
  YUNSHU_CONSOLE_ENGINE_TOKEN:
    "主控台程序記錄歷史時讀取引擎所用的 Bearer 權杖。未設定時使用 YUNSHU_AUTH_TOKEN。",
  YUNSHU_CONSOLE_DISCOVER_PORTS:
    "--engine auto 時主控台尋找 Yunshu 引擎的範圍：all（預設）＝本機所有監聽中的連接埠（排除主控台）；或 127.0.0.1 上的逗號與範圍清單。只有 /health 回應符合 Yunshu 才算。",
  YUNSHU_CONSOLE_DISCOVER_S: "--engine auto 時主控台探測引擎的間隔秒數。",
  YUNSHU_CONSOLE_PAUSE_FILE:
    "暫停檔路徑（JSON：pause/until/reason）。檔案存在且未過期時，主控台不向任何引擎送出請求，避免干擾計時量測。",
  YUNSHU_CONSOLE_POLL_S:
    "主控台程序讀取引擎的間隔（秒）；1 秒對應 1 秒的歷史解析度。",
  YUNSHU_CONSOLE_DRAIN_TIMEOUT:
    "收到 SIGTERM 後，開啟中的代理串流有多少秒可以完成，逾時主控台會取消並結束。",
  YUNSHU_CONSOLE_HISTORY:
    "把指標歷史與請求紀錄（僅中繼資料）寫入 ~/.yunshu/console-history.sqlite，引擎離線期間保留為缺口與事件。",
  YUNSHU_CONSOLE_RETENTION_DAYS:
    "主控台保留 1 分鐘歷史、請求紀錄與引擎事件的天數。",
  YUNSHU_CONSOLE_DB_MAX_MB:
    "主控台歷史檔案的大小上限（MiB）；超過時刪除最舊的資料。",
  YUNSHU_CONSOLE_DB:
    "主控台程序保存歷史的位置（SQLite）。未設定時為 ~/.yunshu/console-history.sqlite。",
  YUNSHU_VERIFY_RESULTS:
    "驗證結果目錄（`yunshu-verify` 寫入；主控台的品質驗證頁透過其 QA 路由讀取）。未設定時這些路由回 404 並說明原因。`yunshu-verify` 指令寫入的位置也由此變數決定。",
  YUNSHU_VERIFY_GOLDEN:
    "驗證品質 cell 比對所用的黃金輸出目錄（依模型權重分開存放）。未設定時使用驗證結果目錄內的 `golden`。",
  YUNSHU_ANE_FFN_SPLIT:
    "Qwen3.5 系列 prefill（有損，預設關閉）：splash 依 intermediate 通道把每層稠密 FFN 分給 GPU 與 Apple Neural Engine；ANE 透過私有 AppleNeuralEngine API，在與 Metal 共用的 IOSurface 記憶體上以共享事件排序執行 W8A8 部分。ANE 部分與 GPU 約差 2 至 3% RMS，輸出與 off 略有不同；前綴快取狀態另行區隔。分擔比例與最小步長於首次啟動校準。ANE 任何失敗即停用，該步由 GPU 重跑。額外約 3 GiB 記憶體。",
  YUNSHU_ANE_FFN_SHARE:
    "搭配 ANE FFN 分擔：ANE 負責的 intermediate 通道比例（0 至 1），略過校準（以 512 通道為單位）。未設定：由校準決定。",
  YUNSHU_ANE_FFN_MIN_ROWS:
    "搭配固定 ANE 比例：採用分擔的最小 prompt 步長列數（512 至 2048）。未設定：512。",
  YUNSHU_ANE_FFN_CACHE:
    "已編譯 ANE 程式原始碼與校準紀錄的目錄。未設定：~/.yunshu/ane_cache/ffn。",
  YUNSHU_ANE_FFN_TRACE:
    "對每個分擔的 prompt 步長記錄 ANE 每層毫秒與 GPU 層間空檔（診斷用）。",
  YUNSHU_BF16_ACTIVATIONS:
    "用於以 fp32 儲存 norm 的檢查點（轉換後的 Fish Thinker）：activation 改用 bf16 運算。解碼較快，精度略低。預設關閉。",
  YUNSHU_YARN_FACTOR:
    "以 YaRN 延伸 Qwen3.5 系列的上下文（品質選項，載入模型時讀取）。1＝檢查點原生 rope；4＝宣告 YaRN 係數 4（Qwen3.8-27B：262144 → 1048576）。之後每個請求都走 YaRN 運算（短文本略有損失）。",
  YUNSHU_RESPONSES_STORE_MAX_BYTES:
    "Responses API 記憶體儲存區（store: true / previous_response_id）的位元組上限。超過時淘汰最久未用的回應（最新一筆一律保留）。0＝不設位元組上限。",
  YUNSHU_VIDEO_FPS:
    "對處理器可直接吃整段影片的模型（Qwen3-VL 系列）每秒取樣的影格數。0＝使用處理器自己的取樣率。",
  YUNSHU_VIDEO_MAX_FRAMES:
    "單一影片最多取樣的影格數。0＝使用處理器自己的上限（仍受解碼記憶體上限約束）。影格越多，提示詞 token 越多、預填越久。",
  YUNSHU_VIDEO_DECODE_MB:
    "單一解碼後影片的記憶體上限（8 位元 RGB 影格，單位 MiB）；取樣影格數會被裁到剛好放得下。",
  YUNSHU_MLX_MAX_OPS_PER_BUFFER:
    "Metal 命令緩衝區的運算數上限（4-400）。未設定：採用載入模型家族宣告的值，否則用 MLX 預設。於第一個 GPU 運算前讀取一次，僅對行程載入的第一個模型有效。",
  YUNSHU_MLX_INT8_QMM:
    "MLX 在預填階段對量化矩陣乘法使用 int8 激活的路徑。關閉（預設）保留完整精度激活：與較早的 MLX 位元一致，且 Qwen4 預填更快；開啟為 MLX 有損的 int8 路徑；auto 採用環境變數，否則為 MLX 預設值。於第一個 GPU 運算前讀取一次。",
  YUNSHU_MLX_MAX_MB_PER_BUFFER:
    "Metal 命令緩衝區的大小上限（MB）。MLX 在綁定的輸入超過此大小時就提交命令緩衝區，MoE 每層堆疊的專家權重因此每層各結束一個緩衝區。未設定：採用環境變數的值，否則 65536（不因大小提交）。於第一個 GPU 運算前讀取一次，僅對行程載入的第一個模型有效。只影響排程。",
  YUNSHU_ESTREAM_PRUNE_MODE:
    "有損，僅在剪枝覆蓋率大於 0 時有效。被剪掉的專家被選中時的處理：mask（路由改選次佳的保留專家）、alias（改跑最相似的保留專家）、skip（不加任何貢獻）。",
  YUNSHU_ESTREAM_PRUNE_CRITERION:
    "有損，僅在剪枝覆蓋率大於 0 時有效。保留哪些專家：frequency（最常被選）、reap（平均顯著度最高）、contribution（顯著度乘以選取次數）。reap 與 contribution 需要已校準的設定檔。",
  YUNSHU_SERVER_TOOL_DEADLINE:
    "單次伺服器端工具呼叫（網頁搜尋／擷取、MCP 連接器、程式碼執行、shell）總共可用的實際秒數。超過後該呼叫以型別化錯誤結束，由模型讀取。",
  YUNSHU_QSA_SCORE_BUDGET_MB:
    "Qwen4 長上下文預填：稀疏注意力區塊索引器每次呼叫可用的工作記憶體（MiB）。批次越大、主機同步越少，但超過實測的 256 MiB 後配置成本反而更高。無損：選出的區塊與此值無關。",
  YUNSHU_AUX_PLACEMENT:
    "各個非 LLM 引擎在哪裡執行，以「模態=裝置」成對設定（ocr、asr、tts、embedding、rerank、image；gpu、ane、cpu），例如 `rerank=ane,ocr=ane`。`ane` 讓 embedding／rerank 在原生 Neural Engine 上執行（fp16，略有損），`ocr=ane` 改用 Apple Vision，它們就不再和主 LLM 搶 GPU。未設定：全部在 GPU。",
  YUNSHU_AUX_SLICE_MS:
    "輔助模型與主 LLM 之間的公平性：embedding、rerank、語音、OCR 視覺與生圖的計算切成約這麼多毫秒的小段 GPU 工作，主模型在段與段之間繼續解碼，不會被卡住。輸出不變。0 = 每次呼叫一整段。",
};
export default settingdesc;
