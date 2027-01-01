const settingdesc = {
  YUNSHU_DOCS_ASK_MAX_QUESTION: "文件問答助理接受的最長問題（字元）。",
  YUNSHU_DOCS_ASK_MAX_HISTORY: "文件問答助理記得幾則先前訊息。",
  YUNSHU_DOCS_ASK_MAX_TOKENS: "文件問答助理回答的長度上限（token）。",

  YUNSHU_MODEL:
    "伺服器只服務的那一個模型。填資料夾路徑或 Hugging Face id。不論請求指定什麼模型名稱，都會由它回答。",
  YUNSHU_MULTI_MODEL:
    "服務模型資料夾裡的所有模型，第一次用到時才載入。設定了 `YUNSHU_MODEL` 時會忽略。",
  YUNSHU_MODELS_DIR:
    "模型存放的位置，一個模型一個資料夾。未設定時是 `~/.yunshu/models`，`yunshu pull` 也下載到這裡。想省內建磁碟空間就指到其他硬碟。",
  YUNSHU_ICON_LOOKUP:
    "自動下載缺少的模型與供應商圖示並存在本機。不想連網抓圖示就關掉。",
  YUNSHU_HUB_LOOKUP:
    "到 Hugging Face 查詢你的模型，顯示製作者、授權和語言。只送出公開的模型名稱。",
  YUNSHU_HF_CACHE_MODELS:
    "把 Hugging Face 快取裡已有的模型也列出來。只想看模型資料夾裡的就關掉。",
  YUNSHU_MODEL_TTL_SECONDS:
    "模型閒置超過這個秒數就卸載，釋放記憶體。未設定則一直留著。只在服務多個模型時有作用。",
  YUNSHU_ALLOW_AUTO_LOAD:
    "多模型模式：允許音訊請求載入尚未載入的模型（否則會被拒絕）。",
  YUNSHU_MAX_LORAS:
    "文字模型同時保留幾個 LoRA 附加權重。常在很多個之間切換時可以調高。",
  YUNSHU_TRUST_REMOTE_CODE:
    "允許模型執行自己附帶的 Python 程式來處理分詞或輸入。只對你信任來源的模型開啟。",
  YUNSHU_WARM_PROMPTS:
    "伺服器啟動時先讀過的內容，之後開頭相同的請求會更快開始回答。填文字或檔案路徑，用 `||` 分隔。",
  YUNSHU_CONFIG: "要讀取的 TOML 設定檔。環境變數和指令參數的優先順序比它高。",
  YUNSHU_DECODE_TAIL_SHARE:
    "回覆還在產生時有新請求進來，這個值決定兩邊怎麼分 GPU。調高讓進行中的回覆保持速度，調低讓新請求早點開始。",
  YUNSHU_BACKGROUND_LINGER_S:
    "背景工作在你最後一次互動請求之後要等幾秒才開始，讓代理的下一步不用排隊。0 代表立刻開始。",
  YUNSHU_QUEUE_LIMIT:
    "同時允許幾個生成請求執行或排隊。超過的會回錯誤，請程式稍後再試。0 代表不限制。",
  YUNSHU_ORPHAN_GRACE_SECONDS:
    "程式在回覆途中斷線時，伺服器還會繼續產生這麼多秒。同樣的請求再送來會直接接上。0 代表立刻停止。",
  YUNSHU_ORPHAN_MAX:
    "最多同時保留幾個已斷線的回覆。每個都占記憶體，超過時先丟掉最舊的。",
  YUNSHU_MEMORY_PRESSURE_REJECT:
    "其他請求執行中、GPU 記憶體用到這個比例時，拒絕新請求，避免伺服器當掉。範圍 0 到 1，0 代表停用。",
  YUNSHU_SAMPLING_DEFAULTS:
    "請求沒給 temperature 這類參數時，用哪裡的預設值。`model` 用模型建議值。`api` 用 API 標準值，例如 temperature 1.0。",
  YUNSHU_DEFAULT_MAX_TOKENS:
    "請求沒給 `max_tokens` 時，回覆最長多少 token。0 用模型自己的輸出上限。想避免回覆過長再設定。",
  YUNSHU_MAX_PREFILL_TOKENS:
    "拒絕超過這個 token 數的提示詞。0 代表只受模型本身的上限限制。",
  YUNSHU_STARTUP_TIMEOUT:
    "模型載入超過這個秒數就算啟動失敗。模型很大或硬碟很慢時調高。",
  YUNSHU_DRAIN_TIMEOUT: "伺服器關閉時，進行中的請求有幾秒可以做完。",
  YUNSHU_KEEP_ALIVE_TIMEOUT: "閒置的 HTTP 連線保留幾秒。",
  YUNSHU_UDS: "改用 Unix socket 檔案而不開網路連接埠，給這台 Mac 上的程式用。",
  YUNSHU_WS_MAX_INFLIGHT: "一條 WebSocket 連線最多同時跑幾個請求。",
  YUNSHU_WS_PING_INTERVAL:
    "伺服器在 WebSocket 上送心跳的間隔秒數。0 代表停用。",
  YUNSHU_WS_SEND_QUEUE:
    "WebSocket 上最多累積幾則待送訊息，超過時為慢速的用戶端暫停生成。",
  YUNSHU_MAX_REQUEST_SIZE:
    "請求內容的大小上限（位元組），預設 32 MiB。帶圖片的長對話被拒絕時再調高。",
  YUNSHU_PROGRESS_INTERVAL_S:
    "串流回覆開始前，每隔幾秒送一次進度訊息。0 代表不送。",
  YUNSHU_SLOW_REQUEST_THRESHOLD: "請求超過這個秒數就在紀錄裡寫警告。",
  YUNSHU_CORS_ORIGINS:
    "允許哪些網頁從瀏覽器呼叫伺服器，用逗號分隔，`*` 代表全部。瀏覽器擋下你的網頁程式時，把它的網址加進來。",
  YUNSHU_RESPONSE_CACHE:
    "把非串流的回答記在記憶體裡，完全相同的請求直接回傳同一份。",
  YUNSHU_REPLAY_TOKEN_IDS:
    "在請求的 logprobs 裡附上確切的 token 編號，用來比對回覆能否重現。",
  YUNSHU_RESEARCH_ACTIVITY_FILE:
    "供這台 Mac 上的效能測試排程暫停伺服器用的檔案。沒有跑測試排程就不用設。",
  YUNSHU_RESEARCH_PAUSE_TIMEOUT_S: "請求等待暫停確認最多幾秒，超過就拒絕。",
  YUNSHU_BATCH_MAX_ITEMS:
    "一個批次最多幾筆請求。API 本身的上限 50,000 與 100,000 仍然有效。",
  YUNSHU_BATCH_TIMEOUT:
    "批次裡每個請求最多可跑幾秒，超過記為失敗。0 代表不限。",
  YUNSHU_ALLOW_LOCAL_FILES:
    "允許請求指定這台 Mac 上任何檔案。關閉時只能讀媒體資料夾裡的檔案。只有在呼叫者都是你自己時才開。",
  YUNSHU_MEDIA_DIR:
    "請求引用本機圖片、音訊、影片時，檔案必須放在這個資料夾下。未設定時使用系統暫存目錄裡的資料夾。",
  YUNSHU_FILES_DIR:
    "透過 Files 與 Batch API 上傳的檔案存放位置。未設定時是 `~/.yunshu/files`。",
  YUNSHU_FILES_MAX_BYTES: "單一上傳檔案的大小上限（位元組）。",
  YUNSHU_FILES_TTL_DAYS:
    "超過這個天數就刪除上傳的檔案，以及已完成的批次和它的結果。未設定代表永久保留。",
  YUNSHU_FILES_MAX_TOTAL_BYTES:
    "檔案儲存區最多可用的空間（位元組）。超過就拒絕上傳。0 代表不限。",
  YUNSHU_CONVERSATIONS_DIR:
    "Conversations API 資料的存放位置。未設定時是 `~/.yunshu/conversations`。",
  YUNSHU_CHAT_COMPLETIONS_DIR:
    "用 `store` 保存的對話回覆存放位置。未設定時是 `~/.yunshu/chat_completions`。",
  YUNSHU_CHAT_COMPLETIONS_MAX: "最多保留幾筆儲存的對話回覆，超過時先刪最舊的。",
  YUNSHU_CONVERSATION_MAX_ITEMS: "一個儲存的對話最多幾個項目。",
  YUNSHU_COMPACT_MAX_TOKENS: "壓縮長對話時產生的摘要最長多少 token。",
  YUNSHU_AUTH_TOKEN:
    "像密碼一樣的權杖，除了健康檢查、版本和文件頁面，每個請求都要帶。開放給區域網路前請先設定。",
  YUNSHU_ADMIN_WRITE_EXEC_SETTINGS:
    "允許主控台修改能執行程式或讀寫任意檔案的設定。關閉時請到這台 Mac 的設定檔修改。",
  YUNSHU_AUTH_DISABLED: "關閉所有存取檢查，包含管理功能。只在本機開發時用。",
  YUNSHU_DEBUG_TREE_PROFILE: "記錄 DFlash 驗證每一步的時間。會變慢，開發用。",
  YUNSHU_OBSERVE:
    "把下面你沒有自己設定的紀錄功能全部打開，排查問題用。不記錄提示詞與回覆。",
  YUNSHU_DEBUG_ROUTES: "在伺服器上加入 `/debug/` 診斷端點。",
  YUNSHU_DEBUG_STREAM_CAPTURE:
    "把每個回覆的完整內容寫進這個檔案，除錯用。檔案含私人內容。",
  YUNSHU_ACTOR_IDENTITY: "以擁有者身分送出的請求，在稽核紀錄裡記什麼名字。",
  YUNSHU_RATE_LIMIT_RPM:
    "限制每個用戶端每分鐘最多送幾個請求。0 代表不限。別人也能連到伺服器時再設。",
  YUNSHU_TRUSTED_PROXIES:
    "可信任的代理 IP（逗號分隔），伺服器會相信它們轉傳的用戶端位址。",
  YUNSHU_ALLOWED_HOSTS:
    "伺服器額外接受哪些主機名稱（逗號分隔）。監聽 `127.0.0.1` 時預設只接受本機名稱。`*` 代表不檢查。",
  YUNSHU_FOOTPRINT_SAMPLE_MS:
    "每隔多少毫秒量一次伺服器記憶體，峰值會出現在 `/metrics`。0 代表停用，量測時才需要。",
  YUNSHU_MAX_MEMORY_GB:
    "模型最多能用多少記憶體（GiB），例如 `48`。超過時請求會排隊。未設定是整機的 80%，`disabled` 代表不因上限卸載模型。",
  YUNSHU_MEMORY_ADMISSION:
    "記憶體不足時讓新請求先排隊，避免大量使用置換空間或當掉。伺服器閒置時的第一個請求一定會執行。建議保持開啟。",
  YUNSHU_MEMORY_RESERVE_GB:
    "上一項排隊機制替 macOS 和其他程式保留的記憶體（GiB）。未設定是整機的 5%，至少 4 GiB。電腦卡頓時調高。",
  YUNSHU_SSD_CACHE: "文字引擎：將前綴 KV 持久化到 SSD。",
  YUNSHU_SSD_CACHE_DIR: "文字引擎：SSD 前綴快取目錄。",
  YUNSHU_SSD_CACHE_MAX_GB:
    "文字引擎：SSD 前綴快取的大小上限（GiB），整個目錄（所有模型合計）共用一份預算。",
  YUNSHU_CACHE_RESERVE_PCT:
    "磁碟快取永遠不會占用的剩餘空間（整顆磁碟的百分比）。和下面的 GiB 值取較大者。",
  YUNSHU_CACHE_RESERVE_GB:
    "磁碟快取一定在磁碟上留下的最少剩餘空間（GiB）。會低於它的寫入會略過。",
  YUNSHU_CACHE_STALE_DAYS:
    "某個模型超過這些天沒用，或已經不存在，就刪掉它的快取。0 代表不依時間刪除。",
  YUNSHU_ESTREAM_RESIDENT:
    "給放不進記憶體的大型專家混合（MoE）模型，決定有多少比例的專家常駐。其餘用到時才從磁碟讀，比較慢但輸出相同。-1 自動決定，0 永遠不這麼做。",
  YUNSHU_ESTREAM_CONTEXT_TOKENS:
    "自動專家串流規劃記憶體時假設的提示詞長度。想處理更長的提示詞就調高，會有更多專家改從磁碟讀。0 用最短長度規劃。",
  YUNSHU_ESTREAM_PRUNE_COVERAGE:
    "大型 MoE 模型最少用到的專家直接不載入，省記憶體，但輸出會改變。0 代表關閉。例如 0.97 是保留涵蓋過去 97% 選用次數的常用專家。依賴它之前請先比較品質。",
  YUNSHU_APC_DRAFT_WINDOW_GB:
    "重用對話時讓 DFlash 輔助模型保持效果所需的記憶體（GiB）。0 代表停用。",
  YUNSHU_APC_CONVERSATION_IDLE_S:
    "對話在這個秒數內有動靜，最新的快取就盡量留在記憶體。兩次訊息間隔很久時調高。",
  YUNSHU_CHINESE_ENGLISH_PENALTY:
    "讓中文回答少夾英文單字和簡體字。0 代表關閉。名稱、程式碼和數學式不受影響。",
  YUNSHU_REPEAT_STOP_TOKENS:
    "回覆在這麼多 token 內一直重複同一段就提前結束。0 代表不做。512 是合理的值。",
  YUNSHU_PREVENT_SLEEP:
    "產生回覆時不讓 Mac 進入睡眠，螢幕仍可關閉。希望照常睡眠就關掉。",
  YUNSHU_VISION_CACHE_GB:
    "已處理圖片占用的記憶體，讓每一輪只處理新圖片。未設定依模型決定，0 代表每次全部重做。",
  YUNSHU_TTS_CACHE_DIR: "語音用的語言資料存放位置。",
  YUNSHU_APC_MEMORY_GB:
    "用來記住讀過內容的記憶體（GiB），讓後續訊息更快開始回答。未設定由 Yunshu 決定，0 代表停用。",
  YUNSHU_APC_DISK:
    "把讀過內容的紀錄也存到磁碟，重新啟動後還能用。只想放在記憶體就關掉。",
  YUNSHU_APC_DISK_DIR:
    "磁碟快取的資料夾。未設定是 `~/.yunshu/cache/apc`。想保護內建磁碟就放到另一顆快速的硬碟。",
  YUNSHU_KV_PRECISION:
    "模型用多高的精度保存讀過的對話。`bf16` 是完整品質。`int8`、`auto`、`q2`、`q3`、`q4` 省記憶體但有損（lossy）。只在長提示詞記憶體不夠時調低。",
  YUNSHU_DECODE_ATTN_QUANT:
    "只適用 Inkling-2 模型：產生回覆時改用縮小的部分權重加速。`8` 或 `6` 位元會有損品質，`off` 保持完整品質。",
  YUNSHU_APC_RESERVE_GB:
    "要把讀過的內容留在記憶體前，必須保有多少剩餘記憶體（GiB）。未設定時由 Yunshu 依模型估算。",
  YUNSHU_APC_PERSIST:
    "讀過的內容什麼時候寫到磁碟。`store` 產生後很快寫入，當掉也保得住大部分。`evict` 只在記憶體滿了或關閉時寫，較不耗損硬碟。",
  YUNSHU_APC_DISK_CHUNKS:
    "長對話以共用區塊存放，每一輪只把新增的部分寫入磁碟。",
  YUNSHU_APC_DISK_PREFETCH:
    "在背景把磁碟上的對話快取讀進來，其他回覆不會因此停頓。建議保持開啟。",
  YUNSHU_SHARED_PREFIX:
    "還原同一個前綴快取檢查點的並行請求，共用其注意力 K/V 列，而不是各持一份私有副本（Qwen4 與 Flash-Next 模型，已快取 4096 個 token 以上）。無損：以兩個指標讀取完全相同的位元。實驗性。關閉：每個請求各取得一份私有補齊副本。",
  YUNSHU_APC_DISK_GB:
    "磁碟快取最多占用幾 GiB，先刪最舊的。未設定是磁碟的四分之一，最多 64 GiB。0 代表不設上限。",
  YUNSHU_PREFILL_MATMUL:
    "Qwen3.5 系列讀提示詞時用哪一種運算方式。`stock` 較快。只在排查問題時更改。",
  YUNSHU_GIL_SWITCH_MS:
    "伺服器內部切換工作的頻率（毫秒）。一般不需要改。0 用 Python 自己的值。",
  YUNSHU_PLE_READ_THREADS: "同時用幾個執行緒從磁碟讀詞表。0 代表一次讀一筆。",
  YUNSHU_PLE_ROW_CACHE:
    "記憶體裡記住幾列詞表，避免重複讀取，每列約 0.5 KB。0 代表停用。",
  YUNSHU_PLE_ROWS_DIR:
    "詞表整理副本的資料夾，每個模型約 32 GB。未設定是 `~/.yunshu/cache/ple`。",
  YUNSHU_PLE_STORAGE:
    "Qwen3.8-Flash-Next 的大型詞表放在哪裡。`auto` 依記憶體決定，`memory` 全部載入，`ssd` 用到才從磁碟讀，`ssd-rows` 用事先整理好的較快副本。回覆內容相同。",
  YUNSHU_PREFILL_BUFFER_CACHE_GB:
    "讀提示詞時，GPU 函式庫可以保留重複使用的記憶體（GiB）。未設定依你的 Mac 決定，0 代表每步都釋放。",
  YUNSHU_PREFILL_GDN:
    "Qwen3.5 系列與 Flash-Next 處理提示詞中遞迴部分的方式。`step` 是準確的預設值。`chunked` 每層較快但較不準，`off` 用一般讀法。",
  YUNSHU_PREFILL_ATTENTION:
    "支援的 Mac 上讀提示詞用哪一種注意力運算。`tile` 較快。只在排查問題時更改。",
  YUNSHU_APC_DISK_TIERS:
    "舊快取不刪除而是搬去的其他較慢位置，例如外接硬碟。格式是逗號分隔的 `PATH@GiB`。未設定只用主快取。",
  YUNSHU_APC_DISK_ENCODING:
    "其他儲存位置怎麼存放。`raw` 原樣複製，`zstd` 無損壓縮，`auto` 只在有幫助時壓縮。",
  YUNSHU_APC_WARM:
    "在寫到磁碟前多一層記憶體壓縮快取。`off` 不用，`lossless` 無損壓縮，`int8`、`int4` 壓得更小但可能改變回覆。",
  YUNSHU_APC_WARM_SHARE: "壓縮層可用的快取記憶體比例（0 到 1），總量不會增加。",
  YUNSHU_MEDIA_MAX_IMAGE_BYTES: "請求以網址引用的圖片大小上限（位元組）。",
  YUNSHU_MEDIA_INSECURE_SSL:
    "圖片下載的憑證檢查失敗時，改為不檢查再試一次。只用在信任的網站。",
  YUNSHU_MTP:
    "讓 Qwen3.5 系列模型用內建的輔助部分先猜幾個字再驗證，速度較快。想比較時可關掉。每次回覆可能略有不同。",
  YUNSHU_DRAFT:
    "用哪個輔助方式猜字：`mtp`、`dmtp`、DFlash 輔助模型資料夾，或 `off`。未設定由 Yunshu 決定。`yunshu tune spec MODEL --write` 會量測並存下最好的。",
  YUNSHU_SPEC_CALIBRATE:
    "讓伺服器閒置時測試猜字加速在這台 Mac 上對這個模型是否有用，並記住結果。",
  YUNSHU_MTP_BLOCK_SIZE:
    "一次猜幾個字。未設定時 Flash-Next（qwen4）的 MTP 是 2，其他 MTP 是 6，DFlash 用輔助模型自己的大小。",
  YUNSHU_SPEC_COPY_ROWS:
    "回覆重複引用對話裡的內容（例如改程式碼）時加速。數值是一次最多往前抄多少，小於 3 代表停用。",
  YUNSHU_DRAFT_BITS:
    "Qwen3.5 系列 DFlash 輔助模型的精度：8 位元、4 位元，或 0 維持原樣。回覆不變，只影響速度和記憶體。",
  YUNSHU_DFLASH_POSITIONS:
    "只適用 Flash-Next：DFlash 每一輪最多猜幾個。0 代表用輔助模型自己的大小。",
  YUNSHU_SPEC_TREE:
    "`auto` 在載入時先備好額外的 GPU 程式，第一個長請求不必等。`off` 和 `tree` 略過這步。回覆不變。",
  YUNSHU_NGRAM_DEFAULT:
    "不需要輔助模型，直接抄前面出現過的文字來猜。對重複性高的輸出有幫助，一般寫作反而可能變慢。",
  YUNSHU_SPEC_PROPOSER: "文字模型：n-gram 推測解碼所用的提案器類型。",
  YUNSHU_GENERIC_HEAD:
    "讓其他模型家族使用自帶的猜字輔助部分。`off` 不載入，`request` 在請求要求時用，`default` 所有確定性回覆都用。",
  YUNSHU_GEMMA4_ASSISTANT: "Gemma 4 用來猜字的輔助模型資料夾。",
  YUNSHU_BG_STREAM_MAX_FRAMES:
    "背景串流回覆保留多少內容供斷線後重連。超過的舊內容會丟掉。",
  YUNSHU_BG_STREAMS_MAX_LIVE:
    "最多同時跑幾個背景串流回覆。超過時拒絕，直到有一個完成。",
  YUNSHU_STREAM_STALL_S:
    "用戶端停止讀取超過這個秒數就視為斷線，釋放它占的記憶體。0 代表一直等。",
  YUNSHU_SDPA_CHUNK:
    "在沒有新款 GPU 的 Mac（M1 到 M4）上降低某些長提示詞的記憶體峰值。結果可能有極小差異。",
  YUNSHU_JUMP_FORWARD:
    "格式規則已經確定的文字一次寫完，速度較快，但部分模型的結果可能略有差異。",
  YUNSHU_JSON_SCHEMA_ENGINE:
    "用哪個引擎讓回覆符合你的 JSON schema。`llguidance` 較快。`inhouse` 較慢，但欄位順序不限。",
  YUNSHU_GRAMMAR_PREWARM:
    "模型載入時先準備好結構化輸出，第一個這類請求才不會慢。想省記憶體可關掉。",
  YUNSHU_QUANT_MODE:
    "載入時把模型權重縮小以省記憶體，屬於有損（lossy），品質可能下降。留空保持原樣，可選 `mxfp4`、`nvfp4`、`mxfp8`、`affine`。",
  YUNSHU_QUANT_CONFIG:
    "`affine` 量化的位元數與分組大小，寫成 `bits` 或 `bits,group`。也可以用含 `bits`、`group_size` 欄位的 JSON。",
  YUNSHU_GC_POLICY:
    "Python 清理無用物件的時機。`defer` 避免在回覆開始前清理。`freeze` 和 `default` 供排查問題時使用。",
  YUNSHU_NEXT_TURN_PREFILL:
    "回覆要怎麼記住，讓下一則訊息更快開始。`decode` 把產生時的狀態直接存下。`stride`、`boundary`、`exact` 在閒置時重新讀一次。`off` 都不做。",
  YUNSHU_NEXT_TURN_DELAY_S:
    "回覆完成後幾秒才開始在閒置時重讀。只影響重讀的模式。",
  YUNSHU_APC_REFERENCE_MIN_GB:
    "超長提示詞的快取超過這個大小（GiB）時不另外複製一份，省記憶體。0 代表一律複製。",
  YUNSHU_QSA_SPARSE_PREFILL:
    "Flash-Next 在 M5 等級 Mac 上讀提示詞的較快方式。只在排查問題時關閉。",
  YUNSHU_QSA_ZEN_SELECT:
    "Flash-Next 與 Qwen4 挑選長提示詞要注意哪些部分的較快方式。只在排查問題時關閉。",
  YUNSHU_QWEN4_OMLX_DECODE:
    "Flash-Next 與 Qwen4 單一回覆時使用另一套 GPU 程式。只在比較或排查時關閉。",
  YUNSHU_DRAFT_MODEL:
    "另外指定一個小模型，供要求猜字加速的請求使用。詞彙表必須和主模型相同。",
  YUNSHU_REALTIME_OMNI:
    "即時語音是否用能直接聽和說的模型。`auto` 在有這種模型時使用。`off` 改用分開的語音辨識與語音合成。",
  YUNSHU_OMNI_MODEL:
    "語音另外使用的模型。未設定時，服務中的模型若能說話就直接用它。",
  YUNSHU_OMNI_PRELOAD: "啟動時就載入語音模型，第一次語音請求不用等。",
  YUNSHU_OMNI_THINKER_MAX: "每一輪語音回覆最長多少 token。",
  YUNSHU_OMNI_PERSONA:
    "工作階段沒給指示時語音助理的說話方式。留空代表不要，未設定則用簡潔口語風格。",
  YUNSHU_REALTIME_SILENCE_MS:
    "你停頓多久助理才開始回答（毫秒）。如果它常打斷你，就調高。",
  YUNSHU_REALTIME_BARGE_IN_MS:
    "你要講多久才會打斷助理（毫秒）。雜音常打斷它時調高。",
  YUNSHU_REALTIME_VAD_THRESHOLD: "聲音要多明顯才算是說話。環境吵雜時調高。",
  YUNSHU_REALTIME_PREFIX_PADDING_MS:
    "偵測到說話前多保留多少毫秒的聲音，避免第一個字被切掉。",
  YUNSHU_REALTIME_VAD:
    "用什麼偵測說話。`energy` 看音量。`silero` 用小模型，較不怕雜音。",
  YUNSHU_REALTIME_VAD_MODEL: "語音偵測選 `silero` 時使用的模型。",
  YUNSHU_REALTIME_TURN_MODEL:
    "轉換好的 Fish 發話偵測模型資料夾，用來判斷你講完了沒。未設定時用音量判斷。",
  YUNSHU_REALTIME_AUDIO_INPUT:
    "分開模型的語音模式中，能聽音訊的聊天模型收到你的聲音（`direct`）或逐字稿（`transcript`）。`auto` 目前送逐字稿。",
  YUNSHU_REALTIME_TURN_SESSIONS:
    "同時幾個語音工作階段可以用發話偵測模型。0 代表不限。其他的改用音量判斷。",
  YUNSHU_TTS_STREAM_INTERVAL:
    "串流語音每段多少秒。越短越早開始播放，打斷時也停得快。0 代表整段一次送。",
  YUNSHU_REALTIME_MAX_INPUT_AUDIO_BYTES:
    "語音工作階段最多暫存多少音訊（位元組）。",
  YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS: "每個語音工作階段保留幾個對話項目。",
  YUNSHU_DIFFUSION_SCHEDULER: "圖像生成取樣器覆寫（留空則使用管線自帶的）。",
  YUNSHU_IMAGE_QUANTIZE:
    "載入時縮小生圖模型以省記憶體，屬於有損。8 接近原版，4 畫面差異較大，0 保持原樣。",
  YUNSHU_IMAGE_METADATA:
    "把提示詞和設定寫進生成的圖片檔。拿到檔案的人都看得到。",
  YUNSHU_MCP_CONFIG:
    "列出 MCP 工具伺服器的檔案。未設定時，若有 `~/.yunshu/mcp.json` 就用它。",
  YUNSHU_MCP_SERVERS: "直接用 JSON 清單寫 MCP 工具伺服器，取代設定檔。",
  YUNSHU_WEB_SEARCH_PROVIDER:
    "網路搜尋用哪個服務。`auto` 合併免費來源和你有金鑰的服務，`none` 關閉搜尋，也可指定 `tavily`、`searxng` 等。搜尋字詞會傳出你的 Mac。",
  YUNSHU_SEARXNG_URL:
    "你自架的 SearXNG 位址，例如 `http://127.0.0.1:8080`，要開啟 JSON 輸出。非必要。",
  YUNSHU_BRAVE_API_KEY: "你的 Brave Search API 金鑰。",
  YUNSHU_TAVILY_API_KEY: "你的 Tavily API 金鑰，讓網路搜尋可以使用 Tavily。",
  YUNSHU_EXA_API_KEY: "你的 Exa API 金鑰。",
  YUNSHU_WEB_SEARCH_RESULTS: "每次搜尋回傳幾筆結果。",
  YUNSHU_WEB_SEARCH_CACHE_TTL:
    "同樣的搜尋在幾秒內直接用記住的結果。0 代表每次重搜。",
  YUNSHU_WEB_FETCH: "讓模型能用網址讀網頁。不想讓模型抓網頁就關掉。",
  YUNSHU_WEB_FETCH_ALLOW_PRIVATE:
    "讓網頁抓取可以連到本機和區域網路。非必要請保持關閉。",
  YUNSHU_WEB_FETCH_MAX_BYTES: "下載網頁的大小上限（位元組）。",
  YUNSHU_WEB_FETCH_TIMEOUT: "等待網頁的秒數。",
  YUNSHU_WEB_FETCH_MAX_TEXT_CHARS: "交給模型的網頁文字上限（字元）。",
  YUNSHU_CODE_EXECUTION:
    "讓模型在這台 Mac 的沙盒裡執行程式。需要先安裝沙盒執行環境，沒裝時會拒絕而不是裸跑。沙盒讀不到你的家目錄。",
  YUNSHU_CODE_EXECUTION_ROOT: "沙盒工作目錄存放的資料夾。",
  YUNSHU_CODE_EXECUTION_TIMEOUT: "每次執行程式最多幾秒，超過就停止。",
  YUNSHU_CODE_EXECUTION_MEMORY_MB:
    "每次執行程式可用的記憶體（MB），超過就停止。",
  YUNSHU_CODE_EXECUTION_NETWORK_ALLOW:
    "沙盒可以連的主機，用逗號分隔。未設定代表完全不能連網。",
  YUNSHU_CODE_EXECUTION_TTL_MIN: "沙盒閒置幾分鐘後連同檔案刪除。",
  YUNSHU_MCP_CONNECTOR: "讓 API 請求指定 MCP 伺服器，由本伺服器代為呼叫工具。",
  YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE:
    "讓這類請求可以連到本機或區域網路的 MCP 伺服器。你自己設定的伺服器一律允許。",
  YUNSHU_MCP_CONNECTOR_TIMEOUT: "呼叫這類伺服器每次最多幾秒。",
  YUNSHU_MCP_CONNECTOR_MAX_BYTES: "MCP 伺服器單次回應的大小上限（位元組）。",
  YUNSHU_SERVER_TOOL_MAX_ITERATIONS:
    "單一請求最多幾輪工具使用，之後模型必須回答。",
  YUNSHU_MODEL_ALIASES:
    "把程式指定的模型名稱對應到你實際服務的模型，寫成「名稱對模型」的 JSON 物件。名稱可以用 `*` 結尾，例如 `claude-*`。程式只認固定名稱時用。",
  YUNSHU_LOG_LEVEL:
    "Yunshu 紀錄的詳細程度：`DEBUG`、`INFO`、`WARNING` 或 `ERROR`。",
  YUNSHU_AUDIT_LOG_FILE: "把「誰做了什麼」的稽核紀錄另外寫到這個檔案。",
  YUNSHU_LOG_MAX_MB:
    "背景服務的紀錄檔到這個大小（MiB）就換新檔。0 代表不依大小切換。",
  YUNSHU_LOG_ROTATE_HOURS: "每隔這麼多小時也換新紀錄檔。0 代表不依時間切換。",
  YUNSHU_LOG_KEEP: "保留幾個舊紀錄檔，壓縮並移除機密內容。",
  YUNSHU_LOG_RETENTION_DAYS:
    "舊紀錄檔超過這些天就刪除。0 代表只受上面的個數限制。",
  YUNSHU_SERVE_LOG:
    "在本機為每個請求記一行數字，例如耗時和 token 數。不存提示詞和回覆。",
  YUNSHU_SERVE_LOG_DIR: "請求紀錄的資料夾。未設定是 `~/.yunshu/logs`。",
  YUNSHU_SERVE_LOG_MAX_MB: "請求紀錄到多少 MiB 就換新檔。",
  YUNSHU_SERVE_LOG_KEEP: "保留幾個舊的請求紀錄檔。",
  YUNSHU_ARM: "寫進請求紀錄的標籤，用來分辨不同測試設定，不影響其他行為。",
  YUNSHU_GATEWAY_URL: "`yunshu` 指令要連的伺服器。",
  YUNSHU_API_KEY:
    "`yunshu` 指令送給伺服器、也交給程式開發工具的金鑰。伺服器本身不讀它，伺服器端請設 `YUNSHU_AUTH_TOKEN`。",
  YUNSHU_HF_ENDPOINT:
    "`yunshu serve` 下載時改用的 Hugging Face 位址，例如鏡像站。",
  YUNSHU_HISTORY_INTERVAL_S: "伺服器近期動態圖表的取樣間隔（秒）。0 代表停用。",
  YUNSHU_HISTORY_HOURS: "記憶體裡保留幾小時的取樣。",
  YUNSHU_EVALS_DIR: "Evals API 資料的存放位置。未設定時是 `~/.yunshu/evals`。",
  YUNSHU_MEDIA_MAX_VIDEO_BYTES: "請求以網址引用的影片大小上限（位元組）。",
  YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT: "等待每個搜尋服務的秒數。",
  YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT:
    "`auto` 模式下每個付費搜尋服務每天最多呼叫幾次，避免超支。0 代表不限。",
  YUNSHU_WEB_SEARCH_HEALTH_FILE:
    "搜尋服務狀態記錄的位置，供 `yunshu config` 顯示。不存搜尋內容。",
  YUNSHU_WEB_SEARCH_DISABLED:
    "`auto` 模式不使用的搜尋服務，用逗號分隔，例如 `ddg_html,mwmbl`。",
  YUNSHU_WEB_DDG: "把 DuckDuckGo 加進 `auto` 搜尋。它常擋自動請求。",
  YUNSHU_WEB_MWMBL: "把 Mwmbl 索引加進 `auto` 搜尋。它的資料只能非商業使用。",
  YUNSHU_WEB_KEYLESS:
    "讓 `auto` 搜尋使用不需金鑰的來源，例如維基百科、天氣與新聞。搜尋字詞和你的 IP 會傳出去。",
  YUNSHU_MOJEEK_API_KEY: "你的 Mojeek 搜尋 API 金鑰。",
  YUNSHU_MARGINALIA_API_KEY:
    "你的 Marginalia 搜尋 API 金鑰。公開資料只能非商業使用。",
  YUNSHU_SERPER_API_KEY: "你的 Serper（Google 結果）API 金鑰。",
  YUNSHU_PERPLEXITY_API_KEY: "你的 Perplexity Search API 金鑰。",
  YUNSHU_WEB_RESEARCH:
    "搜尋後再打開結果網頁，讓模型拿到更好的摘錄。這些網址會由你的 Mac 去抓取。",
  YUNSHU_WEB_RENDER:
    "在 Tavily 相容的擷取與爬取功能中，用本機瀏覽器讀需要 JavaScript 的網頁。要自己安裝。",
  YUNSHU_WEB_RESEARCH_BUDGET: "打開結果網頁的總時間上限（秒），最多 4。",
  YUNSHU_WEB_RESEARCH_PAGES: "最多打開幾個結果網頁，上限 6。",
  YUNSHU_WEB_RESEARCH_MODEL:
    "挑摘錄用的已載入本機向量模型。沒有的話用關鍵字比對。",
  YUNSHU_TELEMETRY:
    "取樣 GPU、耗電與溫度供主控台圖表使用。`on` 可能讓後續回覆略慢。",
  YUNSHU_TELEMETRY_INTERVAL_S: "取樣間隔秒數。",
  YUNSHU_SERVE_LOG_RETENTION_DAYS:
    "歷史 API 回傳幾天內的請求紀錄。0 代表所有還存著的。",
  YUNSHU_CONSOLE: "`yunshu serve` 一併啟動網頁主控台。只想跑伺服器就關掉。",
  YUNSHU_CONSOLE_HTTPS_PORT:
    "主控台的 HTTPS 連接埠，其他裝置要用麥克風和相機需要它。未設定時，開放給其他裝置會用下一個連接埠。0 代表停用。",
  YUNSHU_CONSOLE_PORT: "網頁主控台的連接埠。8100 被占用時更改。",
  YUNSHU_HOST:
    "伺服器監聽的位址。`127.0.0.1` 只有這台 Mac 能連。`0.0.0.0` 讓區域網路也能連，請先設定權杖或 API 金鑰。",
  YUNSHU_CONSOLE_HOST:
    "主控台監聽的位址。未設定時跟隨伺服器，單獨執行時是 `127.0.0.1`。`0.0.0.0` 開放給區域網路。",
  YUNSHU_CONSOLE_ENGINE:
    "主控台顯示哪個伺服器。未設定是啟動它的那個，否則 `http://127.0.0.1:8000`。`auto` 跟著本機正在跑的伺服器。",
  YUNSHU_HOME:
    "存放 API 金鑰、對話、檔案與紀錄的資料夾。只能用環境變數設定。第二個伺服器用自己的資料夾，就不會動到第一個。",
  YUNSHU_OPEN_LAN_TOOLS:
    "只在沒有任何權杖或 API 金鑰時有作用。開啟後，其他電腦也能使用付費網路搜尋、程式碼執行和 MCP 伺服器。",
  YUNSHU_BEHIND_PROXY:
    "伺服器前面有反向代理或通道時開啟。之後即使從本機操作，管理功能也需要管理權杖或金鑰。",
  YUNSHU_AGENT_FROM_LAN:
    "讓其他電腦用管理權杖或金鑰操作主控台的程式代理。代理會在這台 Mac 上改檔案、執行指令，非必要請關閉。",
  YUNSHU_AGENT_ROOTS:
    "主控台的程式代理可以在哪些資料夾啟動（逗號分隔）。這只是起點，不是限制範圍，代理仍能讀其他檔案。",
  YUNSHU_CONSOLE_ENGINE_TOKEN:
    "主控台讀取有保護的伺服器時用的權杖。未設定時改用 `YUNSHU_AUTH_TOKEN` 或 `yunshu service install` 存下的那個。",
  YUNSHU_CONSOLE_DISCOVER_PORTS:
    "`auto` 模式去哪裡找伺服器：`all` 代表所有開放的連接埠，或指定如 `8000,18990-18999`。",
  YUNSHU_CONSOLE_DISCOVER_S: "搜尋伺服器的間隔秒數。",
  YUNSHU_CONSOLE_PAUSE_FILE:
    "讓主控台暫停向伺服器查詢的檔案，測速時使用。平常不用設。",
  YUNSHU_CONSOLE_POLL_S: "主控台讀取伺服器的間隔秒數。",
  YUNSHU_CONSOLE_DRAIN_TIMEOUT:
    "主控台停止時讓進行中的串流多久做完（秒）。0 代表立刻中斷。",
  YUNSHU_CONSOLE_HISTORY:
    "把圖表與請求清單存到磁碟，不含提示詞和回覆。只想看即時畫面就關掉。",
  YUNSHU_CONSOLE_RETENTION_DAYS: "主控台保留歷史紀錄與請求清單幾天。",
  YUNSHU_CONSOLE_DB_MAX_MB:
    "主控台歷史檔案的大小上限（MiB），超過時先刪最舊的。",
  YUNSHU_CONSOLE_DB:
    "主控台歷史紀錄的位置。未設定是 `~/.yunshu/console-history.sqlite`。",
  YUNSHU_VERIFY_RESULTS:
    "開發用：`yunshu-verify` 結果的資料夾，顯示在主控台的 QA 頁面。",
  YUNSHU_VERIFY_GOLDEN: "開發用：品質檢查比對用的參考輸出資料夾。",
  YUNSHU_ANE_FFN_SPLIT:
    "讓 Neural Engine 分擔 Qwen3.5 系列讀提示詞的部分工作。`splash` 讓第一個字更快出現，但較耗記憶體，結果會略有不同。模型的通道數要是 2560-channel 的整數倍。",
  YUNSHU_ANE_FFN_SHARE:
    "開啟 Neural Engine 分工時，指定它分擔的比例（0 到 1）。未設定由 Yunshu 在你的 Mac 上量測。",
  YUNSHU_ANE_FFN_MIN_ROWS:
    "有指定比例時，提示詞處理量達到多少才分工（512 到 2048）。未設定是 512。",
  YUNSHU_ANE_FFN_CACHE:
    "Neural Engine 分工的編譯程式與量測值存放資料夾。未設定是 `~/.yunshu/ane_cache/ffn`。",
  YUNSHU_ANE_FFN_TRACE: "記錄 Neural Engine 分工的時間，排查問題用。",
  YUNSHU_BF16_ACTIVATIONS:
    "讓以 32 位元儲存正規化權重的模型改用 16 位元計算。回覆較快，但和原版略有差異。只影響像轉換版 Fish 這類模型。",
  YUNSHU_YARN_FACTOR:
    "讓 Qwen3.5 系列模型能讀比原本上限更長的提示詞。1 是原本的上限，4 是四倍。短對話的品質可能略降，真的需要長度再調。",
  YUNSHU_RESPONSES_STORE_MAX_BYTES:
    "Responses API 儲存的回覆可用多少記憶體，接續對話時要靠它。超過時先丟最舊的，被丟掉的就無法接續。0 代表不限。",
  YUNSHU_VIDEO_FPS:
    "傳給能看影片的模型時，每秒取幾張畫面。0 用模型自己的頻率。",
  YUNSHU_VIDEO_MAX_FRAMES:
    "單一影片最多取幾張畫面。張數越多提示詞越長。0 用模型的上限。",
  YUNSHU_VIDEO_DECODE_MB:
    "單一影片畫面最多占用的記憶體（MiB），超過就少取幾張。",
  YUNSHU_MLX_MAX_OPS_PER_BUFFER:
    "幾個 GPU 運算湊成一批送出。未設定依模型而定，一般不需要改。",
  YUNSHU_MLX_INT8_QMM:
    "部分 Mac 上讀提示詞的較省算法，會降低準確度。`off` 維持準確，`on` 啟用，`auto` 依 MLX 函式庫決定。",
  YUNSHU_MLX_MAX_MB_PER_BUFFER: "湊到多少資料（MB）就送給 GPU。一般不需要改。",
  YUNSHU_ESTREAM_PRUNE_MODE:
    "模型要用到被丟掉的專家時怎麼辦。`mask` 改選次佳的，`alias` 用最相似的，`skip` 直接略過。只在開啟修剪時有作用。",
  YUNSHU_ESTREAM_PRUNE_CRITERION:
    "修剪時怎麼決定保留哪些專家。`frequency` 保留最常用的。`reap` 和 `contribution` 會考慮影響大小，需要另外量測的資料。",
  YUNSHU_SERVER_TOOL_DEADLINE:
    "單一工具呼叫（搜尋、抓網頁、MCP、程式）總時間上限（秒）。超過時模型收到錯誤後繼續。",
  YUNSHU_QSA_SCORE_BUDGET_MB:
    "上一項挑選步驟的暫存記憶體（MiB）。調低省記憶體但稍慢。0 用預設值。",
  YUNSHU_AUX_PLACEMENT:
    "向量、OCR 等輔助引擎在哪裡執行，寫成 `rerank=ane,ocr=ane`。移出 GPU 就不會搶聊天模型的資源，`ane` 的結果略有不同。未設定全部用 GPU。",
  YUNSHU_AUX_SLICE_MS:
    "把向量、語音、生圖工作切成這麼長的小段（毫秒），聊天回覆才不會停住。0 代表每次一口氣做完。",
};
export default settingdesc;
