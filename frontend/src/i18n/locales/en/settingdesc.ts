const settingdesc = {
  YUNSHU_DOCS_ASK_MAX_QUESTION:
    "The longest question, in characters, that the documentation assistant accepts.",
  YUNSHU_DOCS_ASK_MAX_HISTORY:
    "How many earlier messages the documentation assistant keeps in mind.",
  YUNSHU_DOCS_ASK_MAX_TOKENS:
    "The longest answer the documentation assistant writes, in tokens.",

  YUNSHU_MODEL:
    "The one model the server serves. Give a folder or a Hugging Face id. Every request gets this model, whatever name it asks for.",
  YUNSHU_MULTI_MODEL:
    "Serves every model in the models folder, loading each when it is first asked for. It is ignored when `YUNSHU_MODEL` is set.",
  YUNSHU_MODELS_DIR:
    "Where your models live, one folder per model. Unset means `~/.yunshu/models`, which is also where `yunshu pull` downloads. Point it at another drive to save space.",
  YUNSHU_ICON_LOOKUP:
    "Downloads missing model and provider icons and keeps them on this Mac. Turn it off to avoid those requests.",
  YUNSHU_HUB_LOOKUP:
    "Looks up your models on Hugging Face to show who made them, their licence and languages. Only public model names are sent.",
  YUNSHU_HF_CACHE_MODELS:
    "Also offers the models already in your Hugging Face cache. Turn it off to list only the models folder.",
  YUNSHU_MODEL_TTL_SECONDS:
    "Unloads a model that nobody has used for this many seconds, to free memory. Unset keeps models loaded. It applies when serving several models.",
  YUNSHU_ALLOW_AUTO_LOAD:
    "Multi-model mode: let audio requests load a model that is not loaded yet (otherwise they are rejected).",
  YUNSHU_MAX_LORAS:
    "How many LoRA add-ons a text model keeps loaded at once. Raise it if you switch between many of them.",
  YUNSHU_TRUST_REMOTE_CODE:
    "Lets a model run its own Python code for tokenizing or input processing. Turn it on only for a model whose source you trust.",
  YUNSHU_WARM_PROMPTS:
    "Text the server reads at startup so that later requests beginning the same way start sooner. Give text or file paths separated by `||`.",
  YUNSHU_CONFIG:
    "The TOML settings file to read. Environment variables and command options win over it.",
  YUNSHU_DECODE_TAIL_SHARE:
    "When a new request arrives while replies are being written, this splits the GPU between them. Higher keeps running replies fast. Lower starts the new one sooner.",
  YUNSHU_BACKGROUND_LINGER_S:
    "How long background jobs wait after your last interactive request before they start. This keeps the GPU free for the next step of an agent. 0 starts them at once.",
  YUNSHU_QUEUE_LIMIT:
    "How many generation requests may run or wait at once. Further ones are refused with an error telling the app to retry later. 0 means no limit.",
  YUNSHU_ORPHAN_GRACE_SECONDS:
    "When an app disconnects mid-reply, the server keeps writing this many seconds. If the same request is sent again, it picks up that reply. 0 stops at once.",
  YUNSHU_ORPHAN_MAX:
    "The most disconnected replies kept going at once. Each one holds memory, and the oldest is dropped first.",
  YUNSHU_MEMORY_PRESSURE_REJECT:
    "Refuses new requests when GPU memory is this full while others are running, so the server does not crash. It is a share from 0 to 1, and 0 turns it off.",
  YUNSHU_SAMPLING_DEFAULTS:
    "Where a request gets temperature and similar values when it does not give them. `model` uses the model's recommended values. `api` uses the API standard ones, such as temperature 1.0.",
  YUNSHU_DEFAULT_MAX_TOKENS:
    "Caps the length of replies to requests that give no `max_tokens`. 0 uses the model's own output limit. Set it to stop very long replies.",
  YUNSHU_MAX_PREFILL_TOKENS:
    "Rejects prompts longer than this many tokens. 0 leaves only the model's own limit.",
  YUNSHU_STARTUP_TIMEOUT:
    "Seconds to wait for a model to load before startup fails. Raise it for very large models or slow drives.",
  YUNSHU_DRAIN_TIMEOUT:
    "Seconds that running requests get to finish when the server shuts down.",
  YUNSHU_KEEP_ALIVE_TIMEOUT: "Seconds an idle HTTP connection stays open.",
  YUNSHU_UDS:
    "Listens on a Unix socket file instead of a network port, for programs on this Mac.",
  YUNSHU_WS_MAX_INFLIGHT:
    "How many requests one WebSocket connection may run at once.",
  YUNSHU_WS_PING_INTERVAL:
    "Seconds between the server's keep-alive pings on a WebSocket. 0 turns them off.",
  YUNSHU_WS_SEND_QUEUE:
    "How many outgoing messages may pile up on a WebSocket before generation pauses for a slow client.",
  YUNSHU_MAX_REQUEST_SIZE:
    "The largest request body in bytes. The default is 32 MiB. Raise it if long chats with images are refused as too large.",
  YUNSHU_PROGRESS_INTERVAL_S:
    "While a streamed reply has not started yet, sends a progress note this often, in seconds. 0 turns the notes off.",
  YUNSHU_SLOW_REQUEST_THRESHOLD:
    "Writes a warning in the log for requests slower than this many seconds.",
  YUNSHU_CORS_ORIGINS:
    "The web pages that may call the server from a browser, separated by commas. `*` allows any. Add your web app's address here if the browser blocks it.",
  YUNSHU_RESPONSE_CACHE:
    "Remembers non-streaming answers in memory and returns the same one for an identical request.",
  YUNSHU_REPLAY_TOKEN_IDS:
    "Adds the exact token numbers to requested log probabilities, for checking that replies are reproducible.",
  YUNSHU_RESEARCH_ACTIVITY_FILE:
    "A file used to pause the server while a benchmarking queue runs on this Mac. Leave it unset unless you run one.",
  YUNSHU_RESEARCH_PAUSE_TIMEOUT_S:
    "Seconds a request waits for that pause handshake before it is refused.",
  YUNSHU_BATCH_MAX_ITEMS:
    "The most requests one batch may hold. The API's own limits of 50,000 and 100,000 still apply.",
  YUNSHU_BATCH_TIMEOUT:
    "Seconds each request in a batch may take before it is recorded as failed. 0 means no limit.",
  YUNSHU_ALLOW_LOCAL_FILES:
    "Lets requests name any file on this Mac. When off, only files under the media folder can be read. Turn it on only if every caller is you.",
  YUNSHU_MEDIA_DIR:
    "The folder that local image, audio and video paths must be under. Unset means a folder in the system's temporary directory.",
  YUNSHU_FILES_DIR:
    "Where files uploaded through the Files and Batch APIs are stored. Unset means `~/.yunshu/files`.",
  YUNSHU_FILES_MAX_BYTES:
    "The largest single file that may be uploaded, in bytes.",
  YUNSHU_FILES_TTL_DAYS:
    "Deletes uploaded files, and finished batches with their results, after this many days. Unset means keep forever.",
  YUNSHU_FILES_MAX_TOTAL_BYTES:
    "The total space the file store may use, in bytes. An upload beyond it is refused. 0 means no limit.",
  YUNSHU_CONVERSATIONS_DIR:
    "Where Conversations API data is stored. Unset means `~/.yunshu/conversations`.",
  YUNSHU_CHAT_COMPLETIONS_DIR:
    "Where chat completions saved with `store` are kept. Unset means `~/.yunshu/chat_completions`.",
  YUNSHU_CHAT_COMPLETIONS_MAX:
    "How many saved chat completions are kept. The oldest are deleted first.",
  YUNSHU_CONVERSATION_MAX_ITEMS:
    "The most items one saved conversation may hold.",
  YUNSHU_COMPACT_MAX_TOKENS:
    "The longest summary written when a long conversation is compacted.",
  YUNSHU_AUTH_TOKEN:
    "A password-like token that every request must send, except health, version and documentation pages. Set one before opening the server to your network.",
  YUNSHU_ADMIN_WRITE_EXEC_SETTINGS:
    "Lets the console change settings that can run programs or reach any file on this Mac. Off, change those in the settings file on this Mac instead.",
  YUNSHU_AUTH_DISABLED:
    "Turns off all access checks, including management. Use it only for local development.",
  YUNSHU_DEBUG_TREE_PROFILE:
    "Times each step of DFlash checking and logs it. It slows replies and is for developers.",
  YUNSHU_OBSERVE:
    "Turns on the recording features below that you have not set yourself, for troubleshooting. It does not record prompts or replies.",
  YUNSHU_DEBUG_ROUTES: "Adds the `/debug/` diagnostic pages to the server.",
  YUNSHU_DEBUG_STREAM_CAPTURE:
    "Writes the full text of every reply to this file, for debugging. The file holds private content.",
  YUNSHU_ACTOR_IDENTITY:
    "The name written in the audit log for requests made as the owner.",
  YUNSHU_RATE_LIMIT_RPM:
    "Limits how many requests one client may send per minute. 0 means no limit. Set it when other people can reach the server.",
  YUNSHU_TRUSTED_PROXIES:
    "IP addresses of proxies whose forwarded client address is believed, separated by commas.",
  YUNSHU_ALLOWED_HOSTS:
    "Extra host names the server answers to, separated by commas. A server on `127.0.0.1` answers only local names unless you list more. `*` turns the check off.",
  YUNSHU_FOOTPRINT_SAMPLE_MS:
    "Measures the server's memory this often, in milliseconds, and reports the peak at `/metrics`. 0 turns it off. It is for measuring.",
  YUNSHU_MAX_MEMORY_GB:
    "The most memory models may use, in GiB, such as `48`. Requests wait rather than go over it. Unset means 80% of the Mac's memory, and `disabled` removes the model eviction limit.",
  YUNSHU_MEMORY_ADMISSION:
    "Makes a new request wait while the Mac is short of memory, instead of letting it swap or crash. The first request on an idle server always runs. Leave it on.",
  YUNSHU_MEMORY_RESERVE_GB:
    "Memory in GiB that the waiting rule above keeps free for macOS and other apps. Unset means 5% of memory, at least 4 GiB. Raise it if the Mac feels slow.",
  YUNSHU_SSD_CACHE: "Text engine: persist prefix KV to SSD.",
  YUNSHU_SSD_CACHE_DIR: "Text engine: SSD prefix-cache directory.",
  YUNSHU_SSD_CACHE_MAX_GB:
    "Text engine: SSD prefix-cache size cap in GiB, one budget for the whole directory (all models together).",
  YUNSHU_CACHE_RESERVE_PCT:
    "Free space, as a percentage of the drive, that the disk caches never fill. The larger of this and the GiB value below applies.",
  YUNSHU_CACHE_RESERVE_GB:
    "The least free space in GiB the disk caches leave on the drive. Writes that would leave less are skipped.",
  YUNSHU_CACHE_STALE_DAYS:
    "Deletes cache data for a model not used for this many days, or that no longer exists. 0 never deletes by age.",
  YUNSHU_ESTREAM_RESIDENT:
    "For large expert-based (MoE) models that do not fit in memory, sets the share of experts kept loaded. The rest are read from disk when needed, which is slower but gives the same output. -1 decides automatically and 0 never does this.",
  YUNSHU_ESTREAM_CONTEXT_TOKENS:
    "The prompt length that automatic expert streaming plans memory for. Raise it to fit longer prompts, and more experts will be read from disk. 0 plans for the shortest.",
  YUNSHU_ESTREAM_PRUNE_COVERAGE:
    "Never loads the experts a large MoE model uses least, which saves memory but changes the output. 0 is off. A value such as 0.97 keeps the most used experts covering 97% of past picks. Compare the quality before relying on it.",
  YUNSHU_APC_DRAFT_WINDOW_GB:
    "Memory in GiB for what the DFlash helper model needs to stay effective when a conversation is reused. 0 turns it off.",
  YUNSHU_APC_CONVERSATION_IDLE_S:
    "Keeps the latest saved state of a conversation in memory while it has been active within this many seconds. Raise it if your pauses are long.",
  YUNSHU_CHINESE_ENGLISH_PENALTY:
    "Discourages stray English words and Simplified characters in Chinese answers. 0 is off. Names, code and math are left alone.",
  YUNSHU_REPEAT_STOP_TOKENS:
    "Ends a reply that keeps repeating the same block over this many tokens. 0 never does. 512 is a sensible value.",
  YUNSHU_PREVENT_SLEEP:
    "Keeps the Mac awake while a reply is being generated. The display can still sleep. Turn it off if the Mac should sleep anyway.",
  YUNSHU_VISION_CACHE_GB:
    "Memory for pictures already processed, so each turn only processes new ones. Unset is chosen for the model, and 0 processes every picture again.",
  YUNSHU_TTS_CACHE_DIR: "Where downloaded language data for speech is kept.",
  YUNSHU_APC_MEMORY_GB:
    "Memory in GiB for remembering what has already been read, so follow-up messages start faster. Unset lets Yunshu choose, and 0 turns it off.",
  YUNSHU_APC_DISK:
    "Also keeps that memory of what was read on disk, so it survives restarts. Turn it off to keep it in memory only.",
  YUNSHU_APC_DISK_DIR:
    "Folder for the disk copy of what was read. Unset means `~/.yunshu/cache/apc`. Put it on a fast drive to spare the built-in one.",
  YUNSHU_KV_PRECISION:
    "How precisely the model stores the conversation it is reading. `bf16` is full quality. `int8`, `auto`, `q2`, `q3` and `q4` save memory but are lossy. Lower it only when long prompts run out of memory.",
  YUNSHU_DECODE_ATTN_QUANT:
    "For Inkling-2 models, uses smaller copies of some weights while writing a reply to gain speed. `8` or `6` bits is lossy and `off` keeps full quality.",
  YUNSHU_APC_RESERVE_GB:
    "Memory in GiB that must stay free before something read is kept in memory. Unset lets Yunshu work it out from the model.",
  YUNSHU_APC_PERSIST:
    "When the saved reading goes to disk. `store` writes it soon after it is made, so a crash keeps most of it. `evict` writes only when memory fills or at shutdown, which wears the drive less.",
  YUNSHU_APC_DISK_CHUNKS:
    "Stores long conversations in shared pieces, so each turn writes only the new part to disk.",
  YUNSHU_APC_DISK_PREFETCH:
    "Reads a saved conversation from disk in the background so other replies do not pause. Leave it on.",
  YUNSHU_SHARED_PREFIX:
    "Concurrent requests that restore the same prefix-cache checkpoint share its attention K/V rows instead of each holding a private copy (Qwen4 and Flash-Next models, 4096+ cached tokens). Lossless: the same bits are read through two pointers. Experimental. Off: every request gets a private padded copy.",
  YUNSHU_APC_DISK_GB:
    "Largest total size of the disk cache in GiB. Old entries are removed first. Unset means a quarter of the drive, at most 64 GiB, and 0 removes the cap.",
  YUNSHU_PREFILL_MATMUL:
    "Chooses the math routine used while reading a prompt on Qwen3.5-family models. `stock` is the fast one. Change it only to investigate a problem.",
  YUNSHU_GIL_SWITCH_MS:
    "How quickly the server switches between its internal tasks, in milliseconds. There is normally no reason to change it. 0 uses Python's own value.",
  YUNSHU_PLE_READ_THREADS:
    "How many threads read that table from disk at the same time. 0 reads one at a time.",
  YUNSHU_PLE_ROW_CACHE:
    "How many table rows are remembered in memory to avoid reading them again, about 0.5 KB each. 0 turns it off.",
  YUNSHU_PLE_ROWS_DIR:
    "Folder for the prepared copy of that table, about 32 GB per model. Unset means `~/.yunshu/cache/ple`.",
  YUNSHU_PLE_STORAGE:
    "Where a Qwen3.8-Flash-Next model keeps its large word table. `auto` chooses for your memory, `memory` loads it, `ssd` reads it from disk as needed, and `ssd-rows` uses a faster prepared copy. The replies are the same.",
  YUNSHU_PREFILL_BUFFER_CACHE_GB:
    "Memory in GiB that the GPU library may keep for reuse between steps of reading a prompt. Unset is chosen for your Mac, and 0 releases it after every step.",
  YUNSHU_PREFILL_GDN:
    "Chooses how Qwen3.5-family and Flash-Next models process the recurrent part of a prompt. `step` is the accurate default. `chunked` is faster per layer but less accurate, and `off` uses plain reading.",
  YUNSHU_PREFILL_ATTENTION:
    "Chooses the attention routine used while reading a prompt on supported Macs. `tile` is the fast one. Change it only to investigate a problem.",
  YUNSHU_APC_DISK_TIERS:
    "Extra, slower places where old cache entries move instead of being deleted, such as an external drive. Give `PATH@GiB` items separated by commas. Unset means the main cache only.",
  YUNSHU_APC_DISK_ENCODING:
    "How those extra places store entries. `raw` copies them, `zstd` compresses them without loss, and `auto` picks compression only where it helps.",
  YUNSHU_APC_WARM:
    "Adds a compressed middle layer in memory before entries go to disk. `off` skips it, `lossless` compresses exactly, and `int8` or `int4` save more but can change replies.",
  YUNSHU_APC_WARM_SHARE:
    "The part of the cache memory that the compressed layer may use, from 0 to 1. The total does not grow.",
  YUNSHU_MEDIA_MAX_IMAGE_BYTES:
    "The largest image a request may link to, in bytes.",
  YUNSHU_MEDIA_INSECURE_SSL:
    "Retries an image download without checking the site's certificate when the check fails. Turn it on only for sites you trust.",
  YUNSHU_MTP:
    "Lets a Qwen3.5-family model guess several words ahead with its built-in helper and check them, which is faster. Turn it off to compare without it. Replies may differ between runs.",
  YUNSHU_DRAFT:
    "Which helper does the guessing ahead: `mtp`, `dmtp`, a DFlash drafter folder, or `off`. Unset lets Yunshu choose. `yunshu tune spec MODEL --write` measures and saves the best one.",
  YUNSHU_SPEC_CALIBRATE:
    "Lets the server test, while idle, whether guessing ahead actually helps this model on this Mac, and remember the answer.",
  YUNSHU_MTP_BLOCK_SIZE:
    "How many words are guessed at a time. Unset is 2 for Flash-Next (qwen4) MTP, 6 for other MTP, and the drafter's own size for DFlash.",
  YUNSHU_SPEC_COPY_ROWS:
    "Speeds up replies that quote text already in the conversation, such as code edits. It sets how far ahead to copy, and values below 3 turn copying off.",
  YUNSHU_DRAFT_BITS:
    "Precision of the DFlash helper model on Qwen3.5-family: 8 bits, 4 bits, or 0 to keep it as shipped. Replies stay the same, only speed and memory change.",
  YUNSHU_DFLASH_POSITIONS:
    "Flash-Next only: the most guesses a DFlash round may use. 0 means the drafter's own size.",
  YUNSHU_SPEC_TREE:
    "`auto` prepares extra GPU programs at load so the first long request with copying does not wait. `off` and `tree` skip that step. Replies do not change.",
  YUNSHU_NGRAM_DEFAULT:
    "Guesses ahead by copying earlier text, without any helper model. It helps repetitive output and can slow ordinary writing.",
  YUNSHU_SPEC_PROPOSER:
    "Text models: speculative proposer family for n-gram speculation.",
  YUNSHU_GENERIC_HEAD:
    "Lets other model families use the guessing helper shipped with them. `off` never loads it, `request` uses it when a request asks, and `default` uses it for every greedy reply.",
  YUNSHU_GEMMA4_ASSISTANT:
    "Folder of the helper model for Gemma 4, used to guess ahead.",
  YUNSHU_BG_STREAM_MAX_FRAMES:
    "How much of a background streamed reply is kept so an app can reconnect to it. Older parts beyond this are dropped.",
  YUNSHU_BG_STREAMS_MAX_LIVE:
    "How many background streamed replies may run at once. More are refused until one finishes.",
  YUNSHU_STREAM_STALL_S:
    "Treats a client as gone when it stops reading for this many seconds, and frees its memory. 0 waits forever.",
  YUNSHU_SDPA_CHUNK:
    "On older Macs without the newer GPU (M1 to M4), lowers peak memory for some long prompts. Results can differ very slightly.",
  YUNSHU_JUMP_FORWARD:
    "Writes text that a format rule makes certain in one go. It is faster, but some models may round slightly differently.",
  YUNSHU_JSON_SCHEMA_ENGINE:
    "Which engine forces replies to follow your JSON schema. `llguidance` is fast. `inhouse` is slower and accepts properties in any order.",
  YUNSHU_GRAMMAR_PREWARM:
    "Prepares structured output when a model loads, so the first such request is not slow. Turn it off to save memory until needed.",
  YUNSHU_QUANT_MODE:
    "Shrinks the model's weights as it loads to save memory. This is lossy: quality can drop. Empty keeps the model as it is, and the choices are `mxfp4`, `nvfp4`, `mxfp8` and `affine`.",
  YUNSHU_QUANT_CONFIG:
    "Bits and group size for `affine` shrinking, written as `bits` or `bits,group`. JSON with `bits` and `group_size` fields also works.",
  YUNSHU_GC_POLICY:
    "When Python tidies up unused objects. `defer` avoids doing it just before a reply starts. `freeze` and `default` are other choices for troubleshooting.",
  YUNSHU_NEXT_TURN_PREFILL:
    "How a reply is remembered so the next message starts faster. `decode` saves it as it was written. `stride`, `boundary` and `exact` read it again while the server is idle, and `off` does neither.",
  YUNSHU_NEXT_TURN_DELAY_S:
    "Seconds to wait after a reply before re-reading it in the idle time. It only matters for the idle re-reading modes.",
  YUNSHU_APC_REFERENCE_MIN_GB:
    "Saves memory for very long prompts by keeping their saved state without making a second copy. It applies above this size in GiB. 0 always copies.",
  YUNSHU_QSA_SPARSE_PREFILL:
    "Flash-Next on M5-class Macs: a faster way of reading prompts. Turn it off only to investigate a problem.",
  YUNSHU_QSA_ZEN_SELECT:
    "Flash-Next and Qwen4: a faster way of picking which parts of a long prompt to attend to. Turn it off only to investigate a problem.",
  YUNSHU_QWEN4_OMLX_DECODE:
    "Flash-Next and Qwen4: uses alternative GPU programs when writing a single reply. Turn it off only to compare or investigate.",
  YUNSHU_DRAFT_MODEL:
    "A separate small model used to guess ahead for requests that ask for it. It must use the same vocabulary as the main model.",
  YUNSHU_REALTIME_OMNI:
    "Whether live voice uses a model that hears and speaks itself. `auto` does so when such a model is served. `off` uses separate speech recognition and speech synthesis.",
  YUNSHU_OMNI_MODEL:
    "A different model to use for voice. Unset reuses the served model if it can speak.",
  YUNSHU_OMNI_PRELOAD:
    "Loads the voice model at startup so the first voice request does not wait.",
  YUNSHU_OMNI_THINKER_MAX: "The longest spoken reply per turn, in tokens.",
  YUNSHU_OMNI_PERSONA:
    "How the voice assistant should talk when a session gives no instructions. Empty removes it. Unset uses a short spoken style.",
  YUNSHU_REALTIME_SILENCE_MS:
    "How long you must pause before the assistant answers, in milliseconds. Raise it if it cuts you off.",
  YUNSHU_REALTIME_BARGE_IN_MS:
    "How long you must speak to interrupt the assistant, in milliseconds. Raise it if noises interrupt it.",
  YUNSHU_REALTIME_VAD_THRESHOLD:
    "How loud or clear sound must be to count as speech. Raise it in a noisy room.",
  YUNSHU_REALTIME_PREFIX_PADDING_MS:
    "Audio kept from just before speech is detected, in milliseconds, so the first word is not cut.",
  YUNSHU_REALTIME_VAD:
    "How speech is detected. `energy` uses loudness. `silero` uses a small model and copes better with noise.",
  YUNSHU_REALTIME_VAD_MODEL:
    "The model used when speech detection is `silero`.",
  YUNSHU_REALTIME_TURN_MODEL:
    "Folder of a converted Fish turn-detection model, used to tell when you have finished speaking. Unset judges by sound level.",
  YUNSHU_REALTIME_AUDIO_INPUT:
    "In the separate-models voice mode, whether a chat model that hears audio gets your voice (`direct`) or the transcript (`transcript`). `auto` currently sends the transcript.",
  YUNSHU_REALTIME_TURN_SESSIONS:
    "How many voice sessions may use the turn-detection model at once. 0 means no limit. The others use sound level instead.",
  YUNSHU_TTS_STREAM_INTERVAL:
    "Seconds of audio in each piece of streamed speech. Shorter pieces start and stop sooner. 0 sends a whole sentence at a time.",
  YUNSHU_REALTIME_MAX_INPUT_AUDIO_BYTES:
    "The most audio a voice session holds before it is processed, in bytes.",
  YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS:
    "How many conversation items a voice session keeps.",
  YUNSHU_DIFFUSION_SCHEDULER:
    "Image generation sampler override (empty uses the pipeline’s own).",
  YUNSHU_IMAGE_QUANTIZE:
    "Shrinks a picture model as it loads to save memory. It is lossy: 8 stays close to the original, 4 changes the picture more, and 0 keeps the model as it is.",
  YUNSHU_IMAGE_METADATA:
    "Writes the prompt and settings into each generated picture. Anyone who gets the file can read them.",
  YUNSHU_MCP_CONFIG:
    "The file listing your MCP tool servers. Unset uses `~/.yunshu/mcp.json` if it exists.",
  YUNSHU_MCP_SERVERS:
    "MCP tool servers written as a JSON list, instead of a file.",
  YUNSHU_WEB_SEARCH_PROVIDER:
    "Which service web search uses. `auto` combines free sources and any you have keys for, `none` turns search off, and you can name one such as `tavily` or `searxng`. Search words leave your Mac.",
  YUNSHU_SEARXNG_URL:
    "Address of your own SearXNG server, such as `http://127.0.0.1:8080`, with JSON output on. It is optional.",
  YUNSHU_BRAVE_API_KEY: "Your Brave Search API key.",
  YUNSHU_TAVILY_API_KEY: "Your Tavily API key. It adds Tavily to web search.",
  YUNSHU_EXA_API_KEY: "Your Exa API key.",
  YUNSHU_WEB_SEARCH_RESULTS: "How many results each search returns.",
  YUNSHU_WEB_SEARCH_CACHE_TTL:
    "Seconds the same search is answered from memory. 0 always searches again.",
  YUNSHU_WEB_FETCH:
    "Lets the model read a web page by address. Turn it off to stop all page fetching by the model.",
  YUNSHU_WEB_FETCH_ALLOW_PRIVATE:
    "Lets web fetch reach this Mac and your local network. Keep it off unless you need it.",
  YUNSHU_WEB_FETCH_MAX_BYTES: "The largest page that is downloaded, in bytes.",
  YUNSHU_WEB_FETCH_TIMEOUT: "Seconds to wait for a page.",
  YUNSHU_WEB_FETCH_MAX_TEXT_CHARS:
    "How much page text is given to the model, in characters.",
  YUNSHU_CODE_EXECUTION:
    "Lets the model run code on this Mac inside a sandbox. It needs the sandbox runtime installed, and refuses rather than run without it. The sandbox cannot read your home folder.",
  YUNSHU_CODE_EXECUTION_ROOT:
    "Folder that holds the sandbox working directories.",
  YUNSHU_CODE_EXECUTION_TIMEOUT:
    "Seconds one code run may take before it is stopped.",
  YUNSHU_CODE_EXECUTION_MEMORY_MB:
    "Memory one code run may use, in MB. It is stopped if it uses more.",
  YUNSHU_CODE_EXECUTION_NETWORK_ALLOW:
    "Web hosts the sandbox may reach, separated by commas. Unset means no network at all.",
  YUNSHU_CODE_EXECUTION_TTL_MIN:
    "Minutes an unused sandbox and its files are kept before deletion.",
  YUNSHU_MCP_CONNECTOR:
    "Lets API requests name MCP servers whose tools the server then calls.",
  YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE:
    "Lets such requests reach MCP servers on this Mac or your local network. Servers you configured yourself are always allowed.",
  YUNSHU_MCP_CONNECTOR_TIMEOUT: "Seconds each call to such a server may take.",
  YUNSHU_MCP_CONNECTOR_MAX_BYTES:
    "The largest reply one MCP server may send, in bytes.",
  YUNSHU_SERVER_TOOL_MAX_ITERATIONS:
    "How many rounds of tool use one request may take before the model must answer.",
  YUNSHU_MODEL_ALIASES:
    "Maps model names your apps ask for onto a model you serve, as a JSON object from name to model. A name may end in `*`, such as `claude-*`. Use it when apps insist on a fixed name.",
  YUNSHU_LOG_LEVEL:
    "How much Yunshu writes to its log: `DEBUG`, `INFO`, `WARNING` or `ERROR`.",
  YUNSHU_AUDIT_LOG_FILE:
    "Also writes the audit log of who did what to this file.",
  YUNSHU_LOG_MAX_MB:
    "Starts a new background-service log file when it reaches this size in MiB. 0 never does it by size.",
  YUNSHU_LOG_ROTATE_HOURS:
    "Also starts a new log file after this many hours. 0 never does it by time.",
  YUNSHU_LOG_KEEP:
    "How many old log files are kept, compressed and with secrets removed.",
  YUNSHU_LOG_RETENTION_DAYS:
    "Deletes old log files after this many days. 0 keeps them until the count above is reached.",
  YUNSHU_SERVE_LOG:
    "Keeps one line of numbers, such as timing and token counts, for every request on this Mac. No prompts or replies are stored.",
  YUNSHU_SERVE_LOG_DIR:
    "Folder for that request log. Unset means `~/.yunshu/logs`.",
  YUNSHU_SERVE_LOG_MAX_MB:
    "Size in MiB at which the request log starts a new file.",
  YUNSHU_SERVE_LOG_KEEP: "How many old request log files are kept.",
  YUNSHU_ARM:
    "A label written into the request log, to tell test setups apart. It changes nothing else.",
  YUNSHU_GATEWAY_URL: "The server the `yunshu` commands talk to.",
  YUNSHU_API_KEY:
    "The key `yunshu` commands send to the server and pass on to coding tools. The server itself does not read it. Set `YUNSHU_AUTH_TOKEN` there instead.",
  YUNSHU_HF_ENDPOINT:
    "Another Hugging Face address for `yunshu serve` to download from, such as a mirror.",
  YUNSHU_HISTORY_INTERVAL_S:
    "Seconds between samples of the server's recent-activity charts. 0 turns sampling off.",
  YUNSHU_HISTORY_HOURS: "How many hours of those samples are kept in memory.",
  YUNSHU_EVALS_DIR:
    "Where Evals API data is stored. Unset means `~/.yunshu/evals`.",
  YUNSHU_MEDIA_MAX_VIDEO_BYTES:
    "The largest video a request may link to, in bytes.",
  YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT:
    "Seconds to wait for each search service.",
  YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT:
    "Daily calls allowed to each paid search service in `auto` mode, so you do not run up a bill. 0 means no limit.",
  YUNSHU_WEB_SEARCH_HEALTH_FILE:
    "Where the status of search services is noted for `yunshu config` to show. No searches are saved.",
  YUNSHU_WEB_SEARCH_DISABLED:
    "Search services to leave out of `auto`, separated by commas, such as `ddg_html,mwmbl`.",
  YUNSHU_WEB_DDG:
    "Adds DuckDuckGo to `auto` search. It often blocks automated requests.",
  YUNSHU_WEB_MWMBL:
    "Adds the Mwmbl search index to `auto` search. Its data may only be used non-commercially.",
  YUNSHU_WEB_KEYLESS:
    "Lets `auto` search use sources that need no key, such as Wikipedia and weather or news feeds. Your search words and address leave the Mac.",
  YUNSHU_MOJEEK_API_KEY: "Your Mojeek search API key.",
  YUNSHU_MARGINALIA_API_KEY:
    "Your Marginalia search API key. The public data may only be used non-commercially.",
  YUNSHU_SERPER_API_KEY: "Your Serper (Google results) API key.",
  YUNSHU_PERPLEXITY_API_KEY: "Your Perplexity Search API key.",
  YUNSHU_WEB_RESEARCH:
    "Also opens the pages behind search results to give the model better excerpts. The page addresses are fetched from your Mac.",
  YUNSHU_WEB_RENDER:
    "Uses a local browser for pages that need JavaScript in the Tavily-style extract and crawl calls. You must install it yourself.",
  YUNSHU_WEB_RESEARCH_BUDGET:
    "Total seconds allowed for opening result pages, at most 4.",
  YUNSHU_WEB_RESEARCH_PAGES: "How many result pages are opened, at most 6.",
  YUNSHU_WEB_RESEARCH_MODEL:
    "A loaded local embedding model used to choose the best excerpts. Without one, word matching is used.",
  YUNSHU_TELEMETRY:
    "Samples GPU, power and temperature for the console's charts. `on` can make follow-up replies slightly slower.",
  YUNSHU_TELEMETRY_INTERVAL_S: "Seconds between those samples.",
  YUNSHU_SERVE_LOG_RETENTION_DAYS:
    "How many days of request history the history API returns. 0 shows all that is still stored.",
  YUNSHU_CONSOLE:
    "Starts the web console together with `yunshu serve`. Turn it off to run the server alone.",
  YUNSHU_CONSOLE_HTTPS_PORT:
    "Port for HTTPS access to the console, which other devices need to use the microphone and camera. Unset picks the next port when other devices can connect, and 0 turns it off.",
  YUNSHU_CONSOLE_PORT: "Port of the web console. Change it if 8100 is taken.",
  YUNSHU_HOST:
    "The address the server listens on. `127.0.0.1` allows only this Mac. `0.0.0.0` also allows your network, so set a token or API key first.",
  YUNSHU_CONSOLE_HOST:
    "The address the console listens on. Unset follows the server, or `127.0.0.1` on its own. `0.0.0.0` allows your network.",
  YUNSHU_CONSOLE_ENGINE:
    "The server the console shows. Unset means the one that started it, or `http://127.0.0.1:8000`. `auto` follows whichever local server is running.",
  YUNSHU_HOME:
    "The folder for API keys, saved conversations, files and logs. Set it as an environment variable only. A second server with its own folder leaves the first one alone.",
  YUNSHU_OPEN_LAN_TOOLS:
    "Only matters when no token or API key exists. Turning it on lets other computers use paid web search, code execution and MCP servers.",
  YUNSHU_BEHIND_PROXY:
    "Turn this on when a reverse proxy or tunnel sits in front of the server. Management then asks for an admin token or key, even from this Mac.",
  YUNSHU_AGENT_FROM_LAN:
    "Lets other computers use the console's coding agent with an admin token or key. The agent edits files and runs commands on this Mac, so leave it off unless needed.",
  YUNSHU_AGENT_ROOTS:
    "Folders the console's coding agent may be started in, separated by commas. It is a starting place, not a wall: the agent can still read other files.",
  YUNSHU_CONSOLE_ENGINE_TOKEN:
    "Token the console uses to read a protected server. Unset falls back to `YUNSHU_AUTH_TOKEN` or the one saved by `yunshu service install`.",
  YUNSHU_CONSOLE_DISCOVER_PORTS:
    "Where `auto` mode looks for servers: `all` open ports, or a list such as `8000,18990-18999`.",
  YUNSHU_CONSOLE_DISCOVER_S: "Seconds between those searches.",
  YUNSHU_CONSOLE_PAUSE_FILE:
    "A file that makes the console stop asking the server for data, used during speed measurements. Leave it unset normally.",
  YUNSHU_CONSOLE_POLL_S: "Seconds between the console's reads of the server.",
  YUNSHU_CONSOLE_DRAIN_TIMEOUT:
    "Seconds open streams may finish when the console stops. 0 cuts them at once.",
  YUNSHU_CONSOLE_HISTORY:
    "Saves charts and the request list to disk, without prompts or replies. Turn it off for a live view only.",
  YUNSHU_CONSOLE_RETENTION_DAYS:
    "How many days the console keeps its history and request list.",
  YUNSHU_CONSOLE_DB_MAX_MB:
    "Largest size of the console history file in MiB. The oldest data is removed first.",
  YUNSHU_CONSOLE_DB:
    "Where the console history is saved. Unset means `~/.yunshu/console-history.sqlite`.",
  YUNSHU_VERIFY_RESULTS:
    "For developers: the folder of `yunshu-verify` results shown on the console's QA page.",
  YUNSHU_VERIFY_GOLDEN:
    "For developers: the folder of reference outputs that quality checks compare against.",
  YUNSHU_ANE_FFN_SPLIT:
    "Lets the Neural Engine share some of the work of reading a prompt on Qwen3.5-family models. `splash` makes the first reply start sooner, uses more memory and changes results slightly. Models need whole 2560-channel segments.",
  YUNSHU_ANE_FFN_SHARE:
    "With the Neural Engine split on, fixes the share of work it takes, from 0 to 1. Unset lets Yunshu measure it on your Mac.",
  YUNSHU_ANE_FFN_MIN_ROWS:
    "With a fixed share set, the smallest amount of prompt text processed with the split, from 512 to 2048. Unset means 512.",
  YUNSHU_ANE_FFN_CACHE:
    "Folder for the Neural Engine split's compiled programs and measured values. Unset means `~/.yunshu/ane_cache/ffn`.",
  YUNSHU_ANE_FFN_TRACE:
    "Logs timings of the Neural Engine split, for troubleshooting.",
  YUNSHU_BF16_ACTIVATIONS:
    "Makes a model that stores its normalization weights in 32-bit run its calculations in 16-bit. Replies come faster but differ slightly from the original. Only checkpoints like the converted Fish model are affected.",
  YUNSHU_YARN_FACTOR:
    "Lets a Qwen3.5-family model read longer prompts than it was trained for. 1 keeps the normal limit and 4 makes it four times longer. Short chats may get slightly worse, so raise it only when you need the length.",
  YUNSHU_RESPONSES_STORE_MAX_BYTES:
    "Memory limit for saved Responses API replies, used to continue a conversation by id. The oldest are dropped first and can no longer be continued. 0 removes the limit.",
  YUNSHU_VIDEO_FPS:
    "Frames per second taken from a video sent to a model that understands video. 0 uses the model's own rate.",
  YUNSHU_VIDEO_MAX_FRAMES:
    "The most frames taken from one video. More frames make a longer prompt. 0 uses the model's limit.",
  YUNSHU_VIDEO_DECODE_MB:
    "Memory limit in MiB for the frames of one video. Fewer frames are taken if it would be exceeded.",
  YUNSHU_MLX_MAX_OPS_PER_BUFFER:
    "How many GPU operations are grouped together before being sent. Unset follows the model. There is normally no reason to change it.",
  YUNSHU_MLX_INT8_QMM:
    "A faster but less accurate way to read prompts on some Macs with compressed models. `off` keeps accuracy. `on` uses it, and `auto` follows the MLX library.",
  YUNSHU_MLX_MAX_MB_PER_BUFFER:
    "How much data is grouped together before being sent to the GPU, in MB. There is normally no reason to change it.",
  YUNSHU_ESTREAM_PRUNE_MODE:
    "What happens when the model asks for a dropped expert. `mask` picks the next best one, `alias` uses the most similar one, and `skip` adds nothing. It only matters when pruning is on.",
  YUNSHU_ESTREAM_PRUNE_CRITERION:
    "How pruning decides which experts to keep. `frequency` keeps the most used. `reap` and `contribution` weigh how much each one matters and need extra measured data.",
  YUNSHU_SERVER_TOOL_DEADLINE:
    "Total seconds one tool call (search, fetch, MCP or code) may take. The model then gets an error and continues.",
  YUNSHU_QSA_SCORE_BUDGET_MB:
    "Scratch memory in MiB for the picking step above. Lower it to save memory at some cost in speed. 0 uses the default.",
  YUNSHU_AUX_PLACEMENT:
    "Where helper engines such as embeddings or OCR run, as pairs like `rerank=ane,ocr=ane`. Moving them off the GPU leaves it to the chat model, and `ane` results differ slightly. Unset keeps everything on the GPU.",
  YUNSHU_AUX_SLICE_MS:
    "Splits embedding, speech and image work into pieces this long, in milliseconds, so chat replies keep flowing. 0 runs each call in one go.",
};
export default settingdesc;
