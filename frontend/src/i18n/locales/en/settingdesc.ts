const settingdesc = {
  YUNSHU_DOCS_ASK_MAX_QUESTION:
    "Maximum question and history-message length for local documentation Ask AI (characters).",
  YUNSHU_DOCS_ASK_MAX_HISTORY:
    "Maximum prior user/assistant messages for documentation Ask AI; also bounded by model context.",
  YUNSHU_DOCS_ASK_MAX_TOKENS:
    "Maximum answer tokens for local documentation Ask AI. Only an already loaded model is used; measurement pause blocks questions.",

  YUNSHU_MODEL:
    "Model path or Hugging Face id served in single-model mode; every requested model name maps to it.",
  YUNSHU_MULTI_MODEL:
    "Multi-model mode: discover models under `YUNSHU_MODELS_DIR` and load them on demand. Ignored when `YUNSHU_MODEL` is set.",
  YUNSHU_MODELS_DIR:
    "Directory of model folders for multi-model mode (folder name is the model id). Unset: `~/.yunshu/models`, which is also where `yunshu pull` downloads to.",
  YUNSHU_ICON_LOOKUP:
    "Fetch missing model and provider icons from public sites and cache them locally.",
  YUNSHU_HUB_LOOKUP:
    "Look local models up on the Hugging Face Hub: who made each build and how, and the original model’s introduction, licence and languages. Only public repository names are sent.",
  YUNSHU_HF_CACHE_MODELS:
    "Multi-model mode: also offer models already in the Hugging Face cache (the models directory wins on name clashes). `yunshu serve -m org/name` uses a cached copy either way.",
  YUNSHU_MODEL_TTL_SECONDS:
    "Multi-model mode: unload a model idle for this many seconds. Unset: never.",
  YUNSHU_ALLOW_AUTO_LOAD:
    "Multi-model mode: let audio requests load a model that is not loaded yet (otherwise they are rejected).",
  YUNSHU_MAX_LORAS: "Maximum LoRA adapters kept loaded (text models).",
  YUNSHU_TRUST_REMOTE_CODE:
    "Allow Hugging Face tokenizers/processors that need `trust_remote_code`.",
  YUNSHU_WARM_PROMPTS:
    "Prompts prefilled at startup to warm the prefix cache: text or file paths separated by `||`.",
  YUNSHU_CONFIG:
    "TOML config file with `YUNSHU_*` settings (lower precedence than the environment).",
  YUNSHU_DECODE_TAIL_SHARE:
    "Share of GPU time owed to running replies after each prefill atom of a newcomer (once they are past their first 48 tokens). Higher keeps a running reply faster; lower gives the newcomer its first token sooner. Measured on the 27B: 0.25 gave 5.0 tok/s, 0.5 (default) 7.6 tok/s, for a first token about 0.8 s later at 4K.",
  YUNSHU_BACKGROUND_LINGER_S:
    "Seconds after the last interactive request before a new background turn may start, leaving the GPU free for an agent's next tool call. Running background replies continue whenever no interactive request is being served. 0 = start at once.",
  YUNSHU_QUEUE_LIMIT:
    "Generation requests in flight at once, running and waiting together, for each request class on its own; the next one is refused at once with 429, `Retry-After` and the queue depth in `error.x_yunshu`. 0 = no limit.",
  YUNSHU_ORPHAN_GRACE_SECONDS:
    "When a client disconnects mid-generation (an agent timing out a long streamed reply), keep that generation running for this many seconds. An identical request in the window, streaming or not, is attached to it: tokens already generated replay at once and the rest follow live, so the work is not repeated. Unadopted generations are cancelled when the window ends; an explicit cancel stops at once. 0 = cancel at disconnect.",
  YUNSHU_ORPHAN_MAX:
    "Most orphaned generations kept at once; each holds its decode row and KV until adopted or expired. The oldest is cancelled beyond this.",
  YUNSHU_MEMORY_PRESSURE_REJECT:
    "Share of the Metal working set above which a new generation request is refused with 503 and `Retry-After` while other requests are running, to avoid an OOM. An idle server never refuses. 0 = off.",
  YUNSHU_SAMPLING_DEFAULTS:
    "Where a request that omits a sampling parameter gets it: the model's published per-mode recommendation, then its generation_config.json, then the API default (model), or the API default only (api). A value in the request always wins.",
  YUNSHU_DEFAULT_MAX_TOKENS:
    "Completion length when a chat or responses request omits `max_tokens`; the context budget still clamps it.",
  YUNSHU_MAX_PREFILL_TOKENS:
    "Reject prompts longer than this many tokens (0: no limit beyond the model context).",
  YUNSHU_STARTUP_TIMEOUT:
    "Seconds to wait for the model to load before startup fails.",
  YUNSHU_DRAIN_TIMEOUT: "Seconds to wait for in-flight requests on shutdown.",
  YUNSHU_KEEP_ALIVE_TIMEOUT: "Seconds an idle HTTP connection stays open.",
  YUNSHU_UDS:
    "Serve on this Unix domain socket instead of a TCP port (same app; `curl --unix-socket`, httpx `uds=`).",
  YUNSHU_WS_MAX_INFLIGHT:
    "Text WebSocket (`/v1/stream`, wss `/v1/responses`): maximum concurrent requests per connection.",
  YUNSHU_WS_PING_INTERVAL:
    "Text WebSocket: seconds between server heartbeat pings (0 disables).",
  YUNSHU_WS_SEND_QUEUE:
    "Text WebSocket: outbound events buffered per connection before generation is paused (backpressure).",
  YUNSHU_MAX_REQUEST_SIZE: "Maximum request body size in bytes.",
  YUNSHU_PROGRESS_INTERVAL_S:
    "Streaming chat/completions: seconds between `: yunshu-progress` SSE comments (queue and prefill progress, ETA) before the first token; 0 turns them off. Strict SSE clients ignore comment lines.",
  YUNSHU_SLOW_REQUEST_THRESHOLD:
    "Log a warning for requests slower than this many seconds.",
  YUNSHU_CORS_ORIGINS:
    "Comma-separated allowed CORS origins (`*` for any); also checked against the Realtime WebSocket Origin header.",
  YUNSHU_RESPONSE_CACHE: "Cache identical non-streaming responses in memory.",
  YUNSHU_REPLAY_TOKEN_IDS:
    "Include the exact token_id in requested chat logprobs for local lossless replay verification. Off by default; token IDs are never written to the serve log.",
  YUNSHU_RESEARCH_ACTIVITY_FILE:
    "Opt-in local gpuq pause handshake file (set the same file in gpuq serving.json activity_files). No request content is written. Requests wait for a fresh safe acknowledgement before inference; a timeout returns 503.",
  YUNSHU_RESEARCH_PAUSE_TIMEOUT_S:
    "Maximum wait, in seconds, for the gpuq pause acknowledgement before a request is admitted.",
  YUNSHU_BATCH_MAX_ITEMS: "Batch API: maximum requests per batch.",
  YUNSHU_BATCH_TIMEOUT:
    "Batch API: timeout in seconds for each request a batch runs (0: no timeout).",
  YUNSHU_ALLOW_LOCAL_FILES:
    "Allow requests to reference any local file path (default: only under `YUNSHU_MEDIA_DIR`).",
  YUNSHU_MEDIA_DIR:
    "Directory that local media paths must live under. Unset: `$TMPDIR/yunshu_media`.",
  YUNSHU_FILES_DIR:
    "Directory of the local Files / Batch API store. Unset: `~/.yunshu/files`.",
  YUNSHU_FILES_MAX_BYTES:
    "Files API: maximum size of one uploaded file in bytes (default 512 MB).",
  YUNSHU_FILES_TTL_DAYS:
    "Files API: delete uploaded files after this many days. Unset: keep forever.",
  YUNSHU_FILES_MAX_TOTAL_BYTES:
    "Files API: total bytes the store may hold; an upload that would exceed it fails with 413 `storage_quota_exceeded` (expired files are reaped first). 0: unlimited.",
  YUNSHU_CONVERSATIONS_DIR:
    "Directory of the Conversations API store (JSON, one file per conversation). Unset: `~/.yunshu/conversations`.",
  YUNSHU_CHAT_COMPLETIONS_DIR:
    "Directory of stored chat completions (`store=true`; JSON, one file per completion). Unset: `~/.yunshu/chat_completions`.",
  YUNSHU_CHAT_COMPLETIONS_MAX:
    "Stored chat completions kept; the oldest are evicted past this count.",
  YUNSHU_CONVERSATION_MAX_ITEMS:
    "Conversations API: maximum number of items one conversation may hold.",
  YUNSHU_COMPACT_MAX_TOKENS:
    "Responses compaction: maximum tokens of the model-written summary.",
  YUNSHU_AUTH_TOKEN:
    "Bearer token. When set, every request except health, version and docs needs it; unset: inference is open and operational endpoints are denied.",
  YUNSHU_ADMIN_WRITE_EXEC_SETTINGS:
    "Let `PATCH /v1/yunshu/config` (the console settings editor) change settings that run host code or touch arbitrary host paths: every path setting, `YUNSHU_MCP_SERVERS`, `YUNSHU_TRUST_REMOTE_CODE`, `YUNSHU_CODE_EXECUTION`, `YUNSHU_ALLOW_LOCAL_FILES`. Off (default): they are read-only over HTTP; edit the config file on the host. Not writable over HTTP itself.",
  YUNSHU_AUTH_DISABLED:
    "Disable auth entirely (operational endpoints open too). Local development only.",
  YUNSHU_DEBUG_TREE_PROFILE:
    "Debugging aid: time each stage of the DFlash tree verify (GDN mixer, attention, MLP, norms, commit) and log per-round means when a request ends. Adds a sync after every stage, so it slows decoding; use only to find the dominant stage.",
  YUNSHU_OBSERVE:
    "Observe mode (`yunshu serve --observe`): turns on every observability feature you did not set yourself: `/debug/*` routes, host telemetry, the serve log, the audit log file, token ids in logprobs and the generation capture file. An explicit value wins. Telemetry costs about +1.8% follow-up TTFT at 1K, so keep it off for speed benchmarks. Without a token, `/debug/*` answers this Mac only.",
  YUNSHU_DEBUG_ROUTES:
    "Mount the `/debug/*` diagnostic routes (engine, system, kv-cache, spec-decode, ...). They need the auth token or `YUNSHU_AUTH_DISABLED`. `/metrics` is always mounted.",
  YUNSHU_DEBUG_STREAM_CAPTURE:
    "Debugging aid: append one JSON line per VLM-runner generation to this file, with the generated token ids, the text pieces handed to the gateway and their joined text, so a delivered answer can be compared with what was generated. Off when unset.",
  YUNSHU_ACTOR_IDENTITY:
    "Identity recorded for authenticated requests in the audit log.",
  YUNSHU_RATE_LIMIT_RPM:
    "Per-client request rate limit in requests per minute; 0 (default) turns it off. A local single-user engine does not need it; set it when the server is exposed to other machines.",
  YUNSHU_TRUSTED_PROXIES:
    "Comma-separated proxy IPs whose `X-Forwarded-For` header is trusted.",
  YUNSHU_ALLOWED_HOSTS:
    "Comma-separated Host names this server answers, besides loopback names. Empty (default): a server bound to a loopback address answers only loopback Host headers (localhost, 127.0.0.1, [::1]; this stops DNS rebinding) and one bound to 0.0.0.0 checks nothing. Set it to turn the check on for any bind address; '*' turns it off.",
  YUNSHU_FOOTPRINT_SAMPLE_MS:
    "Sample this process’s `phys_footprint` every N ms on a background thread and export the peak as `yunshu_process_footprint_bytes` on `/metrics`. 0 (default) = off.",
  YUNSHU_MAX_MEMORY_GB:
    "Memory ceiling in GiB, e.g. `48` or `48GB` (multi-model mode, and the batch runner's load-time budget and request admission: a request waits in the queue instead of growing past the ceiling); `disabled` turns the enforcer off. Unset: 80% of unified memory.",
  YUNSHU_MEMORY_ADMISSION:
    "batch runner: hold a new request in the queue while the host has no memory headroom for its KV and prefill workspace (live macOS available memory, kernel pressure, swap growth, the memory ceiling), shed APC RAM entries when available memory falls below the reserve, and shrink the APC budget at load to fit the weights. The first request of an idle server is always admitted. Scheduling only; outputs are unchanged. 0 turns it off.",
  YUNSHU_MEMORY_RESERVE_GB:
    "Memory kept free for macOS in GiB. Unset: 5% of physical RAM, at least 4 GiB. Also the line below which APC RAM entries are shed.",
  YUNSHU_SSD_CACHE: "Text engine: persist prefix KV to SSD.",
  YUNSHU_SSD_CACHE_DIR: "Text engine: SSD prefix-cache directory.",
  YUNSHU_SSD_CACHE_MAX_GB:
    "Text engine: SSD prefix-cache size cap in GiB, one budget for the whole directory (all models together).",
  YUNSHU_CACHE_RESERVE_PCT:
    "SSD prefix caches (APC and text): free space, as a percentage of the volume, that no cache write may eat into. The reserve is the larger of this and `YUNSHU_CACHE_RESERVE_GB`, and also limits a cache root’s effective cap.",
  YUNSHU_CACHE_RESERVE_GB:
    "SSD prefix caches (APC and text): minimum free space in GiB left on the volume (see `YUNSHU_CACHE_RESERVE_PCT`). A write that would leave less is dropped and spilling pauses until space is back.",
  YUNSHU_CACHE_STALE_DAYS:
    "SSD prefix caches (APC and text): a checkpoint namespace unused for this many days, or whose checkpoint no longer exists or has changed, is removed before anything else is evicted (0 = never by age).",
  YUNSHU_ESTREAM_RESIDENT:
    "MoE expert streaming: the share of each layer's routed experts kept resident in a slot arena; the rest are read from the checkpoint files when the router picks them. -1 (default): automatic, streaming only when the weights plus the KV cache for `YUNSHU_ESTREAM_CONTEXT_TOKENS` do not fit the memory budget. 0: never stream. 0.05 to 1: that share, always (1.0 loads a full arena up front). Lossless: outputs equal the fully resident run bit for bit; the cost is speed and TTFT. Needs a checkpoint that stores stacked experts (switch_mlp tensors).",
  YUNSHU_ESTREAM_CONTEXT_TOKENS:
    "Context length that automatic expert streaming plans memory for: when the weights plus the KV cache of this many tokens do not fit, experts are streamed. Raise it to serve longer prompts on a model that barely fits (more experts are then streamed). 0: the minimum context.",
  YUNSHU_ESTREAM_PRUNE_COVERAGE:
    "LOSSY, off by default. MoE expert streaming: drop each layer's cold routed experts. The value is the share of a layer's profiled routing traffic the kept experts must cover (0.97 = the most used experts that carry 97% of the picks); 0 = off. Dropped experts are masked out of the router (its top-k renormalizes over the kept ones) and never loaded, so the weights shrink. Not the checkpoint's output: measure the KL divergence first. Needs a routing profile; hash-routed layers stay whole.",
  YUNSHU_APC_DRAFT_WINDOW_GB:
    "RAM budget (GiB) for the DFlash drafter context windows kept beside APC checkpoints (about 0.1 GiB each). On a prefix hit the drafter starts with the stored window, restoring its acceptance. Lossless: the target verifies every draft. 0 disables.",
  YUNSHU_APC_CONVERSATION_IDLE_S:
    "How long a conversation stays active protects its newest checkpoint (tip) from APC budget eviction: the conversation's last store or exact serve refreshes the bound. Default 1800 s covers production turn gaps of 3-17 min; under memory pressure protected tips are still released (write-behind to SSD) before admission refuses anyone. 0 disables the protection.",
  YUNSHU_CHINESE_ENGLISH_PENALTY:
    "Keep stray English words and Simplified characters out of Chinese answers: lower-case English word tokens the prompt does not use (inside Chinese prose) and, for a Traditional Chinese prompt, tokens with a Simplified-only character are made less likely by this much. Names, units, code, math, tool calls, thinking and requests with a schema or grammar are untouched, and drafting stays on. 0 (default) is off; a request sets its own with chinese_english_penalty.",
  YUNSHU_REPEAT_STOP_TOKENS:
    "End a reply that has repeated one block (a word up to a paragraph) at least three times over this many tokens; finish_reason stays length and x_yunshu.stopped_by says repeat. 0 (default) never does. 512 is a sensible value: 64 and 128 cut code and tables with many equal lines, 256 still cuts long runs of zeros or of equal rows.",
  YUNSHU_PREVENT_SLEEP:
    "Keeps the Mac from idle-sleeping while a reply is being generated, so that a remote client's reply is not cut off. The display may still sleep. 0 turns it off.",
  YUNSHU_VISION_CACHE_GB:
    "RAM for the encoded features of images, kept by content: a turn of a conversation with images encodes only the new ones. Unset: room for 64 screenshots of the loaded model, at most 2% of the Mac's RAM. Given back first under memory pressure. 0 encodes every image in every request.",
  YUNSHU_TTS_CACHE_DIR:
    "Folder for the language data a speech model needs (Kokoro's English reader). It is downloaded once, before the first English speech.",
  YUNSHU_APC_MEMORY_GB:
    "batch runner prefix cache (APC) RAM budget in GiB; 0 disables it. Unset: half of the memory left after weights and an OS/activation reserve, capped at a quarter of the machine and 1 GiB (32 GiB when the SSD tier is off or its volume is nearly full), and off when under 1 GiB would be left. A 27B checkpoint costs about 130 KiB per cached token.",
  YUNSHU_APC_DISK:
    "APC SSD tier: prefix checkpoints that RAM evicts (and, at shutdown, those still resident) are written to disk and read back instead of re-prefilling (bit-exact, lossless; a 27B checkpoint reloads about 20x faster than it prefills). Set 0 to keep the prefix cache in RAM only.",
  YUNSHU_APC_DISK_DIR:
    "Directory of the APC SSD tier. Unset: `~/.yunshu/cache/apc` (internal disk). Put it on a fast volume to keep the internal disk clean.",
  YUNSHU_KV_PRECISION:
    "KV cache precision of the Qwen3.5-family runner’s decode rows: `bf16` (lossless) or `int8` (about 0.53x the KV memory and read bandwidth for a small attention error; memory vs quality). With int8 every decode row’s KV is int8, a lone request and concurrent rows alike, and speculative drafting and verification read it, so a reply never depends on whether other requests overlapped it. Prefill and the prefix cache stay bf16. On text-only checkpoints it also takes `auto` (8-bit once the KV passes about 2 GiB) and `q2` / `q3` / `q4` (that many bits); every value but `bf16` is lossy.",
  YUNSHU_DECODE_ATTN_QUANT:
    "Decode-only quantized copies of the dense attention projections of an Inkling-2 model (lossy; speed vs quality): `off` (default, exact dense weights) or `8` / `6` bits (affine, group 64) for the single-token decode step. Prefill, verify blocks and the prefix cache keep the dense weights; the copies cost 8/16 or 6/16 of the attention weights again in memory. Measured on Inkling-2-Mini: decode +7 to +13%, mean KL about 1e-3 against the dense decode.",
  YUNSHU_APC_RESERVE_GB:
    "Memory in GiB the prefix cache (APC) keeps free under the Metal working set when it decides whether to store a checkpoint in RAM (a checkpoint that would leave less is skipped, `memory_skips`). Unset: where the model's prefill workspace was measured at load (the generic layer), what the gate estimates the next request at the checkpoint's own context needs (its KV, expansion and measured prefill workspace), so a checkpoint is stored whenever the conversation's next turn still fits; elsewhere the upstream default of a tenth of the working set. Lossless; scheduling only.",
  YUNSHU_APC_PERSIST:
    "When a prefix checkpoint reaches the APC SSD tier. 'store' (default): it is queued to the disk writer thread as soon as it is stored (off the request path, atomic temp file + rename, the disk cap and free-space reserve apply; a newer checkpoint of the same conversation replaces it), so a killed or crashed server restarts with its cache. 'evict': written only when RAM evicts it and at a clean shutdown (fewest SSD writes; a kill loses what was still in RAM).",
  YUNSHU_APC_DISK_CHUNKS:
    "Prefix cache SSD tier: store a checkpoint of at least 32768 tokens as shared chunks. Each full 16384-token range of its per-token arrays goes to a chunk file named by the hash of its bytes, so the next turn of a long conversation writes only its new ranges instead of the whole context again, and the SSD keeps one copy of a conversation instead of one per turn. Chunks are shared only when the bytes are identical: a restore is the stored checkpoint bit for bit. Off: one file per checkpoint. Not used with extra storage tiers.",
  YUNSHU_APC_DISK_PREFETCH:
    "Prefix cache SSD tier: when a request's prefix-cache hit lives on the SSD tier and other requests are decoding, a worker thread reads the checkpoint file (and its shared chunks) into the OS page cache first, and the request is admitted once they are in memory, so the restore no longer blocks every decoding request on the disk. The wait is bounded (60 s) and applies only while other requests run; a file the page cache already holds is not read again. Lossless: file bytes are only read. Off: the restore reads the file itself.",
  YUNSHU_SHARED_PREFIX:
    "Concurrent requests that restore the same prefix-cache checkpoint share its attention K/V rows instead of each holding a private copy (Qwen4 and Flash-Next models, 4096+ cached tokens). Lossless: the same bits are read through two pointers. Experimental. Off: every request gets a private padded copy.",
  YUNSHU_APC_DISK_GB:
    "Size cap of the APC SSD tier in GiB, one budget for the whole directory (least recently used files go first across namespaces; 0 = no configured cap, the free-space reserve still applies). Unset: a quarter of the volume, at most 64 GiB. A 27B checkpoint costs about 130 KiB per token, so 64 GiB holds about 500K tokens.",
  YUNSHU_PREFILL_MATMUL:
    "Qwen3.5-family VLM prefill matmul. On the qualified Qwen3.8-27B / M5 Max / MLX 0.32.3-or-newer path, stock selects native NAX for every prompt piece (short pieces pad input rows to 64 and crop output); narrow gates and the vocabulary head keep their row-invariant lane arithmetic. Decode and speculative verify keep their existing kernels. Other configurations retain the legacy stock dispatch above 512 rows. lane keeps lane matmul throughout. Prefill arithmetic is isolated by APC kernel_id and SSD namespace.",
  YUNSHU_GIL_SWITCH_MS:
    "Serving process: how long (ms) a Python thread may hold the GIL before another thread that wants it gets it. CPython's 5 ms made the event loop wake up to 5 ms late while the generation thread ran Python (27B decode: loop lag p99 5.3 ms, 0.5 ms gives 2.0 ms; tokens/s unchanged). Scheduling only; output unchanged. 0 = CPython default.",
  YUNSHU_PLE_READ_THREADS:
    "Qwen3.8-Flash-Next with the n-gram embedding (PLE) read from SSD: threads that read a token's 48 PLE rows in parallel instead of one after another (about 7 ms per token on fresh text). Rows are byte-identical, so output is unchanged. 0 = upstream serial reads.",
  YUNSHU_PLE_ROW_CACHE:
    "Qwen3.8-Flash-Next: rows of the PLE table kept in a small in-memory cache for decode and MTP drafts (about 100 MB at the default 200000). 0 turns it off.",
  YUNSHU_PLE_ROWS_DIR:
    "Qwen3.8-Flash-Next with ssd-rows: directory of the repacked PLE table (about 32 GB per model). Unset: ~/.yunshu/cache/ple.",
  YUNSHU_PLE_STORAGE:
    "Qwen3.8-Flash-Next: where the n-gram embedding (PLE) table lives. auto (default): ssd-rows when `yunshu prepare` has repacked the model, else ssd. ssd reads its rows from the checkpoint files, so the ~30 GB table never enters memory (peak 82.9 → 54.5 GB on oQ2.5e, output unchanged); memory loads it like any weight.",
  YUNSHU_PREFILL_BUFFER_CACHE_GB:
    "batch runner: GiB of MLX’s freed-buffer cache kept across prefill steps. Unset: 5% of physical RAM, at most 6 GiB, but 0.5 GiB when the resident weights leave little memory headroom (cuts the long-prefill peak of very large models). Keeps long-prefix restore buffers warm across requests; 0 = upstream clear after every chunk. Allocator only; output unchanged.",
  YUNSHU_PREFILL_GDN:
    "Qwen3.5-family VLM prefill recurrence. chunked uses mx.fast.gated_delta_update; the qualified split-invariant 27B path uses it for every prompt piece, padding short tails to 64 with identity updates that preserve fp32 state. Checkpoints and resumable cuts are absolute 64-token boundaries. step retains the per-token kernel and disables split-invariant mode. Decode and speculative verify retain their existing kernels. Part of the APC arithmetic namespace.",
  YUNSHU_PREFILL_ATTENTION:
    "Qwen3.5-family VLM prefill attention on the qualified M5 Max / MLX 0.32.3-or-newer pair (bf16, D=256, causal, plain KV). tile uses BQ32 NAX attention; the qualified split-invariant 27B path uses it for every query length, including unaligned short tails. Other configurations retain the 1024-row threshold. stock disables split-invariant mode. Decode and speculative verify retain their kernels. Split-invariant attention is included in the APC arithmetic namespace.",
  YUNSHU_APC_DISK_TIERS:
    "Further APC storage tiers below the SSD directory, comma-separated `PATH[@GiB]` (external SSD, HDD, NAS). Volumes are profiled at startup and ordered by read speed; evicted checkpoints move down instead of being deleted, and a tier serves a hit only when restoring beats re-prefilling. Unmounted tiers are skipped. Lossless; unset: SSD only.",
  YUNSHU_APC_DISK_ENCODING:
    "How lower APC storage tiers (`YUNSHU_APC_DISK_TIERS`) hold a checkpoint: `raw` (copy of the SSD file), `zstd` (lossless byte-plane shuffle plus zstd), or `auto` (zstd only where it measurably raises effective read bandwidth, such as slow disks and network shares). Never lossy.",
  YUNSHU_APC_WARM:
    "APC WARM tier: what happens to a prefix checkpoint leaving the RAM (HOT) tier before it goes to SSD. `off`: straight to SSD; `lossless`: kept compressed in RAM (bit-exact, costs CPU); `int8` / `int4`: attention K/V kept as quantized codes (lossy; the SSD tier keeps exact states). The WARM tier takes `YUNSHU_APC_WARM_SHARE` of the APC RAM budget.",
  YUNSHU_APC_WARM_SHARE:
    "Share of the APC RAM budget (`YUNSHU_APC_MEMORY_GB`) taken by the WARM tier when `YUNSHU_APC_WARM` is on; the HOT tier keeps the rest. Total APC RAM does not grow.",
  YUNSHU_MEDIA_MAX_IMAGE_BYTES:
    "Largest image a request may reference by URL, in bytes.",
  YUNSHU_MEDIA_INSECURE_SSL:
    "Retry image downloads without TLS verification when verification fails.",
  YUNSHU_MTP:
    "Qwen3.5-family VLMs: draft with the checkpoint’s MTP head (batch-invariant; speculative on equals off).",
  YUNSHU_DRAFT:
    "Qwen3.5-family VLMs: speculative draft override. A DFlash drafter directory; `mtp` forces the checkpoint MTP head; `dmtp` runs the MTP head and a matching DFlash2 drafter together (each round takes whichever measures faster; training-free, not the paper's trained adapter); `off` (default) disables drafting. Unset: a matching DFlash2 drafter in the models dir or Hugging Face cache is used automatically, else the MTP head.",
  YUNSHU_SPEC_CALIBRATE:
    "Qwen3.5-family VLMs: when the automatic choice would be the checkpoint MTP head, decode a short greedy request with and without the head at the first warm-up (in this process, no second model load), keep the faster one and remember it per device and checkpoint. Speculative on equals off, so the choice is lossless. Off: a static per-shape table decides.",
  YUNSHU_MTP_BLOCK_SIZE:
    "Draft block size (for DFlash, the ceiling its acceptance-driven depth stays under). Unset: 2 for Flash-Next (qwen4) MTP, 6 for other MTP, the drafter’s trained block for DFlash.",
  YUNSHU_SPEC_COPY_ROWS:
    "Dense and MoE Qwen3.5-family DFlash drafts on the round driver (Flash-Next DFlash rows have no copy drafter): verify rows a prompt-copy round may use (copy drafts = rows - 1; values below 3 turn copy rounds off). A copy round proposes the continuation of the longest earlier occurrence of the current tail in the request's prompt plus its generated text; the copied drafts are checked by the same verify, so output is unchanged (greedy: identical to plain decode; sampled: keyed-sampler exact). Agent, code-editing and multi-turn traffic that quotes its context commits several times more tokens per round. Rows under a plain guide or a forced token do not copy. The width is capped to the backend's certified verify width (32 for dense lane projections with compatible tile attention, 8 otherwise) and to the driver's 32-row pack. Default 32 rows (2026-10-20 32K screen, DFlash code +14.5%, identical output). MTP-drafted rows on the round driver have no prompt-copy drafter, so this value does not change them.",
  YUNSHU_DRAFT_BITS:
    "Qwen3.5-family DFlash drafter weight bits: 8 (default), 4, or 0 to keep the shipped bf16. Drafts are verified by the target, so output is token-identical for every value; fewer bits cut the drafter’s bytes per round but can lower acceptance.",
  YUNSHU_DFLASH_POSITIONS:
    "Qwen4 (Flash-Next) DFlash2: the most drafter positions a round may use. The depth that actually runs is chosen from measured tokens per millisecond for each batch shape; this only caps it. 0 = the drafter’s trained block minus one (7).",
  YUNSHU_SPEC_TREE:
    "Qwen3.5-family DFlash speculative trees: the round driver builds the draft tree for every DFlash row itself, and this value does not choose whether it does. auto (default) also pre-compiles the fast-tree verify kernels at load when prompt-copy is engaged on a supported dense 27B lane, so the first long request skips those Metal compiles; off and tree add nothing to the served path (tree installs hooks into mlx-vlm's single-request loop, which the served path does not call). With the same seed, speculative tokens and requested logprobs match plain decode.",
  YUNSHU_NGRAM_DEFAULT:
    "Text models: lossless n-gram speculation on greedy requests by default (per-request `spec_decode` also enables it). Wins on repetitive output.",
  YUNSHU_SPEC_PROPOSER:
    "Text models: speculative proposer family for n-gram speculation.",
  YUNSHU_GENERIC_HEAD:
    "Round-driver generic layer: the draft head the served checkpoint ships (DeepSeek-V4-Flash DSpark). `off` (default) does not load it; `request` drafts for requests with spec_decode; `default` also drafts for every greedy row.",
  YUNSHU_GEMMA4_ASSISTANT:
    "Text Gemma-4 models: assistant drafter directory (KV-shared speculative drafter).",
  YUNSHU_BG_STREAM_MAX_FRAMES:
    "Responses background streams: SSE frames kept per stream for a reconnect (default covers a 64K-token reply). Past the cap the oldest frames go and a reconnect older than them gets a 410 error.",
  YUNSHU_BG_STREAMS_MAX_LIVE:
    "Responses background streams that may run at once; a new one at the cap is refused with a 429 error.",
  YUNSHU_STREAM_STALL_S:
    "Seconds one response write may stay blocked before the client counts as disconnected (a client that holds its socket open but stops reading). The request then takes the normal disconnect path: its row is cancelled and its KV released. A slow client whose writes finish under the bound is never cut; 0 = no bound.",
  YUNSHU_SDPA_CHUNK:
    "M1-M4, head_dim 256: chunk the stock long-prefill attention fallback by query rows so its score tensor stays under 1 GiB (opt-in: not bit-identical on causal masks, about 1 bf16 ulp).",
  YUNSHU_JUMP_FORWARD:
    "Text models: emit grammar-forced structural tokens of JSON-schema output without a forward pass.",
  YUNSHU_JSON_SCHEMA_ENGINE:
    "Engine that masks JSON-schema and `json_object` constrained decoding: `llguidance` (about 0.25 ms median per-token mask on a 248K vocabulary; properties in schema order) or `inhouse` (Python state machine, about 3 ms median; any property order). A schema llguidance cannot compile falls back to the in-house engine when it supports it.",
  YUNSHU_GRAMMAR_PREWARM:
    "Build the llguidance token tables in the background when a model loads, so the first constrained request does not spend about a second walking the vocabulary. Costs about 0.45 GiB of native heap per mask width; 0 builds them on first use.",
  YUNSHU_QUANT_MODE:
    "Quantize weights in memory at load (lossy; memory vs quality): `mxfp4`, `nvfp4`, `mxfp8` or `affine` (empty keeps the checkpoint).",
  YUNSHU_QUANT_CONFIG:
    "Bits and group size for `affine` in-memory quantization: JSON (with `bits` and `group_size` keys) or `bits` / `bits,group`.",
  YUNSHU_GC_POLICY:
    "Python cyclic-collector policy of the batch runner: `defer` (default) freezes the startup heap and holds the collector from request arrival to the first token, so a generation-2 pass cannot delay the first token; `freeze` only freezes; `default` is Python's own. Output is unchanged.",
  YUNSHU_NEXT_TURN_PREFILL:
    "VLM plain-text chats: while idle after a reply, prefill its rendered assistant text and store APC checkpoints; decode-time KV is never reused. Default stride on qualified split-invariant 27B stops at the last absolute 64-token boundary at or before assistant end; without split-invariant kernels it retains the full prefill-atom grid. A matching arriving request adopts in-flight work; other requests cancel at a preemptible boundary. off disables rehearsal. boundary/exact retain the legacy assistant-end split policy on unsupported configurations and may change their cold rounding. Costs idle GPU time and one cached prefix.",
  YUNSHU_NEXT_TURN_DELAY_S:
    "Seconds between a finished reply and next-turn rehearsal. Default 0.3 lets an immediate follow-up (agent loops) arrive before rehearsal starts and prefill once, while a later one adopts running work; 0 starts as soon as idle, which costs an immediate follow-up about 0.15-0.25 s (rehearsal plus a short tail request). No GPU work is started while foreground requests are waiting.",
  YUNSHU_APC_REFERENCE_MIN_GB:
    "Prefix cache: store the final planned checkpoint of a prompt whose K/V is at least this many GiB as a reference checkpoint: the finished row's own buffers move into the cache, so the checkpoint needs no second copy (a 1M-token Qwen4 conversation would otherwise copy 25 GiB and swap). The entry holds the same bytes as a copied one. 0 always copies; a cache type not yet supported (the 27B) copies as before.",
  YUNSHU_QSA_SPARSE_PREFILL:
    "Qwen3.8-Flash-Next (qwen4_exp), M5-class GPUs: run the prompt rows’ indexed-sparse QSA attention on the tensor units, one threadgroup per (row, key head) with the 12 query heads that share a key head as one matmul operand and the selected keys read once, instead of upstream’s scalar kernel that re-reads the selected keys for every query head. Each row’s result depends on that row alone, so prefill stays independent of chunking; the arithmetic differs from upstream’s (fp32 accumulate in a different order, not a quality change). Decode and speculative verify are untouched. On by default: cold TTFT at 8K/32K/128K drops 25/24/20% on Flash-Next oQ2.5e, spec on == off and cache hit == miss hold, and the output is closer to an fp32-attention reference than the stock kernel (KLD 0.0685 vs 0.0731). Off: upstream’s scalar kernel.",
  YUNSHU_QSA_ZEN_SELECT:
    "Qwen4 / Qwen3.8-Flash-Next (qwen4_exp) QSA indexer prefill (prompt rows of at least 64 tokens, more blocks than the top-k): the pooled blocks are scored and picked by the ported ZenQSA-Metal block indexer instead of an fp32 matmul plus one 1024-thread threadgroup per row. The score runs on the M5 tensor units with 64 query rows per threadgroup sharing each staged tile of 32 pooled keys, so a key tile is read from memory once per 64 rows instead of once per row, and the selection is a 12-bit histogram pass plus a ballot pass that refines the cut bin inside threadgroup memory. Same picks apart from scores that differ in their last bits, which can flip a near tie at the cut. Decode and speculative verify are untouched. On by default: 1.27-1.34x the fp32-matmul select at 32K-128K, -7.2% 128K cold TTFT with identical output, quality gate PASS bit-identical on all nine paths. The leftover rows and ineligible shapes (under 64 rows, no more blocks than the top-k, non-bf16) always run the fp32 matmul path. Off: the fp32 matmul path.",
  YUNSHU_QWEN4_OMLX_DECODE:
    "Qwen3.8-Flash-Next / Qwen4: plain decode of one packed row runs the oMLX hyper-connection and routed-MoE decode kernels instead of the engine's own. Several concurrent rows, verify windows and prefill keep the engine's kernels. The arithmetic is oMLX's; quality is judged by yunshu-verify quality. Off: the engine's own kernels (for A/B only).",
  YUNSHU_DRAFT_MODEL:
    "External mlx-lm draft checkpoint (an ordinary LM draft, not a trained EAGLE head).",
  YUNSHU_REALTIME_OMNI:
    "Native Qwen3-Omni speech on the Realtime socket: `auto` when a speakable model is served, `on`, or `off` (ASR, LLM, TTS cascade).",
  YUNSHU_OMNI_MODEL:
    "Voice path model when it differs from the served model (an omni served model is reused automatically).",
  YUNSHU_OMNI_PRELOAD:
    "Warm the omni model at boot so the first voice request is not cold.",
  YUNSHU_OMNI_THINKER_MAX:
    "Maximum tokens the omni Thinker writes per voice turn (the spoken reply’s length cap).",
  YUNSHU_OMNI_PERSONA:
    "Realtime system persona when the request has none; empty string disables it. Unset: a built-in concise spoken style.",
  YUNSHU_REALTIME_SILENCE_MS:
    "Server VAD: pause before the model answers, in ms.",
  YUNSHU_REALTIME_BARGE_IN_MS:
    "Sustained speech needed to interrupt the model mid-reply, in ms.",
  YUNSHU_REALTIME_VAD_THRESHOLD: "Server VAD speech-detection threshold.",
  YUNSHU_REALTIME_PREFIX_PADDING_MS:
    "Server VAD: audio kept before detected speech, in ms.",
  YUNSHU_REALTIME_VAD: "Server VAD implementation: `energy` or `silero`.",
  YUNSHU_REALTIME_VAD_MODEL:
    "Silero VAD model id when `YUNSHU_REALTIME_VAD=silero`.",
  YUNSHU_REALTIME_TURN_MODEL:
    "Converted Fish ATD checkpoint: `semantic_vad` turn detection (turn start/end, backchannels, held drafts) uses it. Unset: `semantic_vad` runs on the energy VAD.",
  YUNSHU_REALTIME_AUDIO_INPUT:
    "Realtime cascade, for a chat model that declares audio input: `direct` sends it the committed audio, `transcript` the ASR model's words. `auto` is `transcript` until a measurement supports hearing. A session may override it with `input_audio_mode`.",
  YUNSHU_REALTIME_TURN_SESSIONS:
    "Realtime sessions that may use the turn model at once, 0 for no limit; a session beyond the limit uses the energy VAD, is told so, and takes the next free place. Each holds up to about 0.65 GB and runs every 320 ms on the shared GPU thread.",
  YUNSHU_TTS_STREAM_INTERVAL:
    "Seconds of audio per chunk of streamed speech (Qwen3-TTS, Orpheus, CSM, Drama-3), at least 0.08. Shorter starts and stops sooner; 0 sends one chunk per segment.",
  YUNSHU_REALTIME_MAX_INPUT_AUDIO_BYTES:
    "Realtime: largest buffered input audio, in bytes.",
  YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS:
    "Realtime: conversation items kept per session.",
  YUNSHU_DIFFUSION_SCHEDULER:
    "Image generation sampler override (empty uses the pipeline’s own).",
  YUNSHU_IMAGE_QUANTIZE:
    "Bits a picture model is quantized to as it loads (0 = as the files are). Lossy, so off by default: 8 keeps composition and colour, 4 composes differently. A part already quantized in its files keeps that.",
  YUNSHU_IMAGE_METADATA:
    "Write the prompt, seed, steps, size and model names of a generated picture into the picture. Off by default: whoever opens a shared picture can read the prompt.",
  YUNSHU_MCP_CONFIG:
    "MCP client config file (JSON) listing tool servers. Unset: `~/.yunshu/mcp.json` when it exists.",
  YUNSHU_MCP_SERVERS:
    "MCP tool servers as a JSON array (alternative to `YUNSHU_MCP_CONFIG`).",
  YUNSHU_WEB_SEARCH_PROVIDER:
    "Search backend for the server-side `web_search` tool. `auto` picks the first configured of searxng, brave, tavily, exa; `none` disables. Unconfigured: requests get the API’s `unavailable` error with a hint.",
  YUNSHU_SEARXNG_URL:
    "Base URL of a self-hosted SearXNG instance (JSON output enabled), e.g. `http://127.0.0.1:8080`. The recommended privacy-friendly default.",
  YUNSHU_BRAVE_API_KEY: "Brave Search API key.",
  YUNSHU_TAVILY_API_KEY: "Tavily API key.",
  YUNSHU_EXA_API_KEY: "Exa API key.",
  YUNSHU_WEB_SEARCH_RESULTS: "Results returned per `web_search` call.",
  YUNSHU_WEB_SEARCH_CACHE_TTL:
    "Seconds an identical `web_search` query is answered from memory before the backend is asked again. 0 disables the cache.",
  YUNSHU_WEB_FETCH:
    "Serve the server-side `web_fetch` tool (needs no provider). Off: `web_fetch` requests get an `unavailable` error.",
  YUNSHU_WEB_FETCH_ALLOW_PRIVATE:
    "Let `web_fetch` reach private, loopback and link-local addresses. Off (default) blocks them, including after redirects and DNS resolution (SSRF protection).",
  YUNSHU_WEB_FETCH_MAX_BYTES: "Largest response body `web_fetch` downloads.",
  YUNSHU_WEB_FETCH_TIMEOUT: "Seconds `web_fetch` waits for a page.",
  YUNSHU_WEB_FETCH_MAX_TEXT_CHARS:
    "Extracted page text handed to the model is cut to this many characters (a request’s `max_content_tokens` can lower it).",
  YUNSHU_CODE_EXECUTION:
    "Serve the code execution tools (Anthropic `code_execution_*`, OpenAI Responses `code_interpreter` and hosted `shell`, the OpenAI `/v1/containers` API) on this machine inside the Anthropic sandbox-runtime (srt; optional, needs Node 22.12 or newer). Off: requests that declare them get a 400. On without srt: 503, never an unsandboxed run.",
  YUNSHU_CODE_EXECUTION_ROOT:
    "Directory holding the code execution containers (one sub-directory each, mode 0700).",
  YUNSHU_CODE_EXECUTION_TIMEOUT:
    "Wall-clock seconds one code execution call may run before it is killed. Also the CPU-time limit. A Python cell waiting for the client’s tool results does not count.",
  YUNSHU_CODE_EXECUTION_MEMORY_MB:
    "Resident memory (MB) a code execution call may use, sampled over its whole process group; above it the call is killed. An OpenAI container’s `memory_limit` can only lower it.",
  YUNSHU_CODE_EXECUTION_NETWORK_ALLOW:
    "Comma-separated hosts the sandbox may reach (`example.com`, `*.example.com`, `host:443`). Empty: no network at all, loopback included. An OpenAI container’s `network_policy` can only narrow this list.",
  YUNSHU_CODE_EXECUTION_TTL_MIN:
    "Minutes a code execution container may sit unused before it and its files are deleted. An OpenAI container’s `expires_after.minutes` can only shorten it.",
  YUNSHU_MCP_CONNECTOR:
    "Serve the MCP connector: Anthropic `mcp_servers` and OpenAI Responses `mcp` tools are executed by this server, which connects to the named MCP servers over streamable HTTP / SSE.",
  YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE:
    "Let the MCP connector reach private and loopback MCP servers (local tool servers are the common case). Off: only public addresses.",
  YUNSHU_MCP_CONNECTOR_TIMEOUT:
    "Seconds an MCP connector call (initialize, `tools/list`, `tools/call`) may take, DNS included.",
  YUNSHU_MCP_CONNECTOR_MAX_BYTES:
    "Largest single reply (JSON body, or one SSE event) an MCP connector server may send, after decompression.",
  YUNSHU_SERVER_TOOL_MAX_ITERATIONS:
    "Most generate, run-tool, continue rounds one request may take. The round that reaches it runs without the server tools, so the model answers from what it gathered.",
  YUNSHU_MODEL_ALIASES:
    "Multi-model mode: map model names agents ask for (`claude-sonnet-4-5`, `opus`, `gpt-5`) onto a served model, as a JSON object of pattern to served model id; patterns are exact names, `prefix*` or `*` (first match wins; a real model name always wins). Single-model mode answers to every name already.",
  YUNSHU_LOG_LEVEL:
    "Log level for Yunshu’s loggers (third-party loggers stay at WARNING).",
  YUNSHU_AUDIT_LOG_FILE: "Also write the audit log to this file.",
  YUNSHU_LOG_MAX_MB:
    "Service log (launchd): rotate the log file at this size in MiB; 0 turns size rotation off.",
  YUNSHU_LOG_ROTATE_HOURS:
    "Service log: also rotate when this many hours have passed since the last rotation; 0 turns time rotation off.",
  YUNSHU_LOG_KEEP:
    "Service log: number of rotated files kept (gzip, secrets redacted).",
  YUNSHU_LOG_RETENTION_DAYS:
    "Service log: delete rotated files older than this many days; 0 keeps them until `YUNSHU_LOG_KEEP` prunes them.",
  YUNSHU_SERVE_LOG:
    "Write one numbers-only JSON line per finished generation request (timings, token counts, speculative acceptance, cache tier, concurrency, arm, build) to a local, size-capped, rotated file. Never prompts, outputs or token ids. Off by default; nothing leaves the machine.",
  YUNSHU_SERVE_LOG_DIR: "Directory of the serve log. Unset: `~/.yunshu/logs`.",
  YUNSHU_SERVE_LOG_MAX_MB:
    "Serve log: rotate at this size in MiB; with `YUNSHU_SERVE_LOG_KEEP` the directory is capped at max * (keep + 1).",
  YUNSHU_SERVE_LOG_KEEP: "Serve log: number of rotated files kept.",
  YUNSHU_ARM:
    "Label recorded in the serve log for the configuration arm this server runs (for offline A/B analysis); it changes no behaviour.",
  YUNSHU_GATEWAY_URL: "Server URL used by the `yunshu` CLI client commands.",
  YUNSHU_API_KEY:
    "Client side: the Bearer key the `yunshu` CLI sends to the server (`yunshu statusline`) and passes to the coding agents `yunshu launch` starts (Codex reads it as its provider key). The server never reads it; set `YUNSHU_AUTH_TOKEN` there.",
  YUNSHU_HF_ENDPOINT:
    "Hugging Face Hub endpoint for `yunshu serve` (exported as `HF_ENDPOINT`).",
  YUNSHU_HISTORY_INTERVAL_S:
    "Console history: seconds between samples of the in-memory ring behind GET /v1/yunshu/history (throughput, request counts, memory, TTFT percentiles); 0 turns sampling off. The ring has a fixed size and never grows.",
  YUNSHU_HISTORY_HOURS:
    "Console history: hours the history ring keeps (capacity = hours × 3600 ÷ sample interval, allocated once; 12 h at 5 s is about 0.4 MiB).",
  YUNSHU_EVALS_DIR:
    "Folder of the local Evals API JSON store; unset: `~/.yunshu/evals`.",
  YUNSHU_MEDIA_MAX_VIDEO_BYTES:
    "Largest video a request may reference by URL, in bytes.",
  YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT:
    "Per-provider deadline of the combined web search, in seconds; a slow provider cannot hold up the whole query.",
  YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT:
    "Calls per day each paid search provider (Tavily, Brave, Exa, Serper, Perplexity, Mojeek) may take; 0 = no cap. Auto search asks paid providers only when the free sources return fewer than 3 results.",
  YUNSHU_WEB_SEARCH_HEALTH_FILE:
    "Small snapshot of provider health (no queries, results or credentials) read by `yunshu config`.",
  YUNSHU_WEB_SEARCH_DISABLED:
    "Search providers left out of automatic web search, as a comma-separated list such as ddg_html,mwmbl, whatever keys are set. The console's search providers page writes it.",
  YUNSHU_WEB_DDG:
    "Opts in to DuckDuckGo's HTML endpoint in automatic web search. It answered a bot challenge to every request from the test host, so it is off by default; asking for provider=ddg_html also opts in.",
  YUNSHU_WEB_MWMBL:
    "Adds Mwmbl's open small-web index to automatic web search (CC-BY-NC-SA 4.0 data, noncommercial); asking for provider=mwmbl also opts in.",
  YUNSHU_WEB_KEYLESS:
    "Allows keyless DuckDuckGo (best effort, may be blocked) and Wikipedia search; the query text and IP leave this machine.",
  YUNSHU_MOJEEK_API_KEY:
    "API key for Mojeek's independent index; once set it joins automatic web search.",
  YUNSHU_MARGINALIA_API_KEY:
    "Explicit opt-in to Marginalia small-web search; public API data is CC-BY-NC-SA 4.0 (noncommercial), commercial keys have their own terms, and there is no implicit public key.",
  YUNSHU_SERPER_API_KEY: "API key for Serper (Google search results).",
  YUNSHU_PERPLEXITY_API_KEY:
    "API key for Perplexity Search (raw results, not Sonar).",
  YUNSHU_WEB_RESEARCH:
    "Enriches search snippets with origin pages, untrusted excerpts and local ranking; a stable opt-in pending quality evaluation; fetched URLs leave this machine.",
  YUNSHU_WEB_RENDER:
    "Local Chromium fallback for pages that are only a JavaScript shell in advanced Tavily extract/crawl/map (needs the web-render extra and an installed Playwright Chromium; same-origin GET only, no cookies, never downloads a browser).",
  YUNSHU_WEB_RESEARCH_BUDGET:
    "Overall deadline for enriching search snippets, in seconds (at most 4).",
  YUNSHU_WEB_RESEARCH_PAGES:
    "Most origin pages used per enrichment (capped at 6).",
  YUNSHU_WEB_RESEARCH_MODEL:
    "Id of an already-loaded local embedding model; it never loads one, and without it ranking is BM25 only. Qwen3-Embedding-0.6B is recommended.",
  YUNSHU_TELEMETRY:
    "Unprivileged Apple power, GPU and temperature sampler (`on` or `off`); restart required.",
  YUNSHU_TELEMETRY_INTERVAL_S:
    "Host telemetry sampling interval in seconds (restart required).",
  YUNSHU_SERVE_LOG_RETENTION_DAYS:
    "History API metadata retention window in days; 0 disables age filtering.",
  YUNSHU_CONSOLE:
    "`yunshu serve` also starts the console process (web console, docs, history recorder) as a sibling. It never loads MLX and keeps running when the engine restarts or crashes. `--no-console` turns it off.",
  YUNSHU_CONSOLE_HTTPS_PORT:
    "Port on which the console also answers in HTTPS, with a certificate it makes itself. Opened from another device, a browser gives the microphone, the camera and notifications only to HTTPS. Unset: the next port when the console listens on the network; 0 turns it off.",
  YUNSHU_CONSOLE_PORT:
    "Port of the console process. 8100 stays clear of the engine's 8000 and of common dev servers.",
  YUNSHU_HOST:
    "Bind host of the engine (--host wins). 127.0.0.1 serves this Mac only; 0.0.0.0 also serves the local network (set an auth token then).",
  YUNSHU_CONSOLE_HOST:
    "Bind host of the console process. Unset: the engine's host for the sibling, 127.0.0.1 standalone (0.0.0.0 also serves the local network).",
  YUNSHU_CONSOLE_ENGINE:
    "Engine URL the console process watches and proxies to. Unset: the engine that started it, else http://127.0.0.1:8000.",
  YUNSHU_HOME:
    "State directory: API keys, console tokens, stored objects, logs and config. A second instance with its own value leaves the first one's alone. Unset: ~/.yunshu.",
  YUNSHU_OPEN_LAN_TOOLS:
    "With no token and no API key: let callers from other machines use paid web search, code execution and MCP servers. Off (default): this Mac only.",
  YUNSHU_BEHIND_PROXY:
    "A reverse proxy or tunnel stands in front of the engine or the console: no address makes a caller the owner, and keys, settings, model files and the coding agent ask for the admin token or an admin key, also from this Mac. Off (default): a direct caller on this Mac is the owner.",
  YUNSHU_AGENT_FROM_LAN:
    "Let another machine drive the console's coding agent with an admin credential. Off (default): the agent answers only this Mac, where it edits files and runs commands.",
  YUNSHU_AGENT_ROOTS:
    "Directories the console's embedded coding agent may work in, comma-separated (default ~/Projects). The agent opens a project inside one of them and can touch nothing outside; every file write and shell command asks first. Listing a directory lets any console user with the admin scope work under it.",
  YUNSHU_CONSOLE_ENGINE_TOKEN:
    "Bearer token the console process uses to read the engine while recording history. Unset: YUNSHU_AUTH_TOKEN.",
  YUNSHU_CONSOLE_DISCOVER_PORTS:
    "Where the console looks for Yunshu engines with --engine auto: all (default) = every listening port on this Mac, minus consoles; or a comma list and ranges on 127.0.0.1. Only a /health that answers like Yunshu counts.",
  YUNSHU_CONSOLE_DISCOVER_S:
    "Seconds between the console's engine discovery probes with --engine auto.",
  YUNSHU_CONSOLE_PAUSE_FILE:
    "Path of a JSON pause file (pause, until, reason). While it exists and is not stale the console sends no request to any engine (no polling, no discovery probes), so a timing A/B is not perturbed. gpuq writes it for timing jobs.",
  YUNSHU_CONSOLE_POLL_S:
    "Seconds between the console process's reads of the engine; 1 s gives the 1 s history resolution.",
  YUNSHU_CONSOLE_DRAIN_TIMEOUT:
    "Seconds open proxied streams get to finish after SIGTERM before the console cancels them and exits.",
  YUNSHU_CONSOLE_HISTORY:
    "Record metrics history and the request log (metadata only) to ~/.yunshu/console-history.sqlite, with engine outages kept as gaps and events.",
  YUNSHU_CONSOLE_RETENTION_DAYS:
    "Days the console keeps 1-minute history, the request log and engine events.",
  YUNSHU_CONSOLE_DB_MAX_MB:
    "Size cap of the console history file in MiB; the oldest rows are dropped when it is exceeded.",
  YUNSHU_CONSOLE_DB:
    "Where the console process keeps its history (SQLite). Unset: ~/.yunshu/console-history.sqlite.",
  YUNSHU_VERIFY_RESULTS:
    "Directory of the verification result store (`yunshu-verify` writes it; the console's QA page reads it through its QA routes). Unset: those routes answer 404 and say so. The same variable moves the store the `yunshu-verify` command writes to.",
  YUNSHU_VERIFY_GOLDEN:
    "Directory of the recorded golden outputs the verification quality cells compare against, per checkpoint. Unset: `golden` inside the verification result store.",
  YUNSHU_ANE_FFN_SPLIT:
    "Qwen3.5-family prefill (lossy, off by default): `splash` splits each dense FFN layer by intermediate channel between the GPU and the Apple Neural Engine, which runs a W8A8 share through the private AppleNeuralEngine API on IOSurface memory shared with Metal, ordered by a shared event. The ANE's part differs from the GPU's by about 2-3% RMS, so outputs differ slightly from off; prefix-cache states are kept apart. Share and least step are calibrated at first start. Any ANE failure stops it and the GPU reruns the step. About 3 GiB extra memory.",
  YUNSHU_ANE_FFN_SHARE:
    "With the ANE FFN split: fixed fraction (0-1) of intermediate channels the ANE takes, skipping calibration (512-channel units). Unset: calibrated.",
  YUNSHU_ANE_FFN_MIN_ROWS:
    "With a fixed ANE FFN share: least prompt-step rows that take the split (512-2048). Unset: 512.",
  YUNSHU_ANE_FFN_CACHE:
    "Directory of the compiled ANE programs' sources and the remembered calibration. Unset: ~/.yunshu/ane_cache/ffn.",
  YUNSHU_ANE_FFN_TRACE:
    "Log, per split prompt step, the ANE's milliseconds per layer and the GPU-side gap between layers (diagnostics).",
  YUNSHU_BF16_ACTIVATIONS:
    "For checkpoints that store fp32 norms (the converted Fish Thinker): run activations in bf16. Faster decoding, slightly less exact. Off by default.",
  YUNSHU_YARN_FACTOR:
    "YaRN context extension factor for Qwen3.5-family models (quality option, read at model load). 1 = the checkpoint's native rope; 4 = declare YaRN factor 4 (262144 -> 1048576 on Qwen3.8-27B). Every request then runs the YaRN arithmetic (a small loss on short text).",
  YUNSHU_RESPONSES_STORE_MAX_BYTES:
    "Byte cap of the in-memory Responses API store behind store: true / previous_response_id. Least recently used responses are evicted past it (the newest is always kept). 0 = no byte cap.",
  YUNSHU_VIDEO_FPS:
    "Frames per second sampled from a video input of models whose processor takes whole videos (Qwen3-VL family). 0 = the processor's own rate.",
  YUNSHU_VIDEO_MAX_FRAMES:
    "Most frames sampled from one video. 0 = the processor's own limit, still capped by the decode memory bound. More frames mean more prompt tokens and a longer prefill.",
  YUNSHU_VIDEO_DECODE_MB:
    "Memory bound of one decoded video in MiB of 8-bit RGB frames; the sampled frame count is cut so the clip fits.",
  YUNSHU_MLX_MAX_OPS_PER_BUFFER:
    "Metal command-buffer op cap (4-400). Unset: the loading family's declared value, or MLX's own. Read once before the first GPU op, so it holds for the first model a process loads.",
  YUNSHU_MLX_INT8_QMM:
    "MLX's int8 activation path for quantized matmul on prefill. Off (default) keeps full-precision activations: bit-identical to the earlier MLX and faster on Qwen4 prefill; on is MLX's lossy int8 path; auto follows the environment, else MLX's own default. Read once before the first GPU op.",
  YUNSHU_MLX_MAX_MB_PER_BUFFER:
    "Metal command-buffer size cap in MB. MLX commits a command buffer once the inputs bound to it pass this size, so a MoE layer's stacked expert weights ended one per layer. Unset: the environment's value, else 65536 (no size commits). Read once before the first GPU op, so it holds for the first model a process loads. Scheduling only.",
  YUNSHU_ESTREAM_PRUNE_MODE:
    "Lossy, only with a prune coverage above 0. What a pick of a dropped expert does: mask (router picks the next best kept expert), alias (run the most similar kept expert) or skip (add nothing).",
  YUNSHU_ESTREAM_PRUNE_CRITERION:
    "Lossy, only with a prune coverage above 0. Which experts survive: frequency (most picked), reap (highest mean saliency) or contribution (saliency times picks). reap and contribution need a calibrated profile.",
  YUNSHU_SERVER_TOOL_DEADLINE:
    "Wall-clock seconds one server-side tool call (web search / fetch, MCP connector, code execution, shell) may take in total. Past it the call ends with a typed error the model reads.",
  YUNSHU_QSA_SCORE_BUDGET_MB:
    "Qwen4 long-context prefill: the working memory (MiB) the sparse-attention block indexer may use per call. Bigger batches mean fewer host syncs, but past the measured 256 MiB the allocation cost wins. Lossless: the picked blocks do not depend on it.",
  YUNSHU_AUX_PLACEMENT:
    "Where each non-LLM engine runs, as modality=device pairs (ocr, asr, tts, embedding, rerank, image; gpu, ane, cpu), e.g. `rerank=ane,ocr=ane`. `ane` runs embedding / rerank on the native Neural Engine (fp16, slightly lossy) and `ocr=ane` uses Apple Vision, so they no longer share the GPU with the main LLM. Unset: everything on the GPU.",
  YUNSHU_AUX_SLICE_MS:
    "Fairness between helper models and the main LLM: embedding, rerank, speech, OCR vision and image calls run as small GPU tasks of about this many milliseconds, so the main model keeps decoding between them instead of freezing. Outputs do not change. 0 = one task per call.",
};
export default settingdesc;
