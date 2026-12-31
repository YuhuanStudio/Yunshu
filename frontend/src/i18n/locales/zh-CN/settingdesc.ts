const settingdesc = {
  YUNSHU_DOCS_ASK_MAX_QUESTION:
    "本地文档 AI 问答的问题与每条历史消息字数上限。",
  YUNSHU_DOCS_ASK_MAX_HISTORY:
    "文档 AI 问答接受的用户／助手历史消息数量上限，另受模型上下文限制。",
  YUNSHU_DOCS_ASK_MAX_TOKENS:
    "本地文档 AI 问答的回答 token 上限。仅使用已加载模型；测量暂停时不接受提问。",

  YUNSHU_MODEL:
    "单模型模式下提供服务的模型路径或 Hugging Face id；所有请求的模型名称都会映射到它。",
  YUNSHU_MULTI_MODEL:
    "多模型模式：发现 `YUNSHU_MODELS_DIR` 下的模型并按需加载；设置了 `YUNSHU_MODEL` 时忽略。",
  YUNSHU_MODELS_DIR:
    "多模型模式的模型文件夹目录（文件夹名称即模型 id）；未设置时为 `~/.yunshu/models`，也是 `yunshu pull` 的下载位置。",
  YUNSHU_ICON_LOOKUP: "从公开网站获取缺少的模型和供应商图标，并缓存在本地。",
  YUNSHU_HUB_LOOKUP:
    "到 Hugging Face Hub 查询本机模型：谁用什么方式做的，以及原模型的介绍、许可和语言。只发送公开的仓库名称。",
  YUNSHU_HF_CACHE_MODELS:
    "多模型模式：同时提供 Hugging Face 缓存中已有的模型（名称冲突时以模型目录为准）；`yunshu serve -m org/name` 无论如何都会使用缓存副本。",
  YUNSHU_MODEL_TTL_SECONDS:
    "多模型模式：模型空闲达此秒数后卸载；未设置则永不卸载。",
  YUNSHU_ALLOW_AUTO_LOAD:
    "多模型模式：允许音频请求加载尚未加载的模型（否则会被拒绝）。",
  YUNSHU_MAX_LORAS: "同时保持加载的 LoRA 适配器数量上限（文本模型）。",
  YUNSHU_TRUST_REMOTE_CODE:
    "允许需要 `trust_remote_code` 的 Hugging Face 分词器和处理器。",
  YUNSHU_WARM_PROMPTS:
    "启动时预填充以预热前缀缓存的提示词：以 `||` 分隔的文本或文件路径。",
  YUNSHU_CONFIG: "包含 `YUNSHU_*` 设置的 TOML 配置文件（优先级低于环境变量）。",
  YUNSHU_DECODE_TAIL_SHARE:
    "新请求预填时，每个预填原子之后要还给正在回复的请求多少 GPU 时间（对方已输出超过 48 个 token 后才适用）。调高让正在回复的请求更快，调低让新请求更早拿到第一个 token。27B 实测：0.25 为 5.0 tok/s，0.5（默认）为 7.6 tok/s，4K 新请求的第一个 token 约晚 0.8 秒。",
  YUNSHU_BACKGROUND_LINGER_S:
    "最后一次交互请求之后，要等待多少秒才可开始新的后台回合，为代理程序下一次工具调用保留空闲 GPU。已在运行的后台回复会在没有交互请求接受服务时继续。0 表示立即开始。",
  YUNSHU_QUEUE_LIMIT:
    "同时进行的生成请求数（运行中与等待中合计，交互与后台各自计算）；超出时立即以 429 拒绝，并在 `error.x_yunshu` 中附带 `Retry-After` 和队列深度。0 表示不限制。",
  YUNSHU_ORPHAN_GRACE_SECONDS:
    "客户端在生成途中断开（例如代理程序对长流式回复超时）时，把该生成再保留这么多秒。窗口内相同的请求（流式或非流式）会直接接手：已生成的 token 立即重放，其余实时接续，不重复计算。无人接手则在窗口结束时取消；明确的取消仍立即停止。0 表示断开即取消。",
  YUNSHU_ORPHAN_MAX:
    "同时保留的孤儿生成上限；每个都占用解码行与 KV，直到被接手或超时。超出时取消最旧的。",
  YUNSHU_MEMORY_PRESSURE_REJECT:
    "Metal 工作集使用比例的阈值；超过时若仍有其他请求在运行，新的生成请求会以 503 和 `Retry-After` 拒绝，以避免内存不足。空闲的服务器不会拒绝。0 表示关闭。",
  YUNSHU_SAMPLING_DEFAULTS:
    "请求未带采样参数时的默认来源：model 依次采用模型公布的各模式建议、generation_config.json、API 默认；api 只用 API 默认。请求带的值永远优先。",
  YUNSHU_DEFAULT_MAX_TOKENS:
    "聊天或 responses 请求省略 `max_tokens` 时的生成长度；仍受上下文预算限制。",
  YUNSHU_MAX_PREFILL_TOKENS:
    "拒绝超过此 token 数的提示词（0 表示除模型上下文外不设限）。",
  YUNSHU_STARTUP_TIMEOUT: "等待模型加载的秒数，超时则启动失败。",
  YUNSHU_DRAIN_TIMEOUT: "关闭时等待进行中请求完成的秒数。",
  YUNSHU_KEEP_ALIVE_TIMEOUT: "空闲 HTTP 连接保持打开的秒数。",
  YUNSHU_UDS:
    "改在此 Unix domain socket 上提供服务，而非 TCP 端口（同一个应用；可用 `curl --unix-socket`、httpx `uds=`）。",
  YUNSHU_WS_MAX_INFLIGHT:
    "文本 WebSocket（`/v1/stream`、wss `/v1/responses`）：每个连接的并发请求上限。",
  YUNSHU_WS_PING_INTERVAL:
    "文本 WebSocket：服务器心跳 ping 的间隔秒数（0 表示禁用）。",
  YUNSHU_WS_SEND_QUEUE:
    "文本 WebSocket：每个连接在暂停生成（背压）前可缓冲的出站事件数。",
  YUNSHU_MAX_REQUEST_SIZE: "请求体大小上限（字节）。",
  YUNSHU_PROGRESS_INTERVAL_S:
    "流式聊天／补全：首个 token 之前，`: yunshu-progress` SSE 注释（队列和预填充进度、预计时间）的间隔秒数；0 表示关闭。严格的 SSE 客户端会忽略注释行。",
  YUNSHU_SLOW_REQUEST_THRESHOLD: "请求耗时超过此秒数时记录警告。",
  YUNSHU_CORS_ORIGINS:
    "以逗号分隔的允许 CORS 来源（`*` 表示任意）；同时用于检查 Realtime WebSocket 的 Origin 头。",
  YUNSHU_RESPONSE_CACHE: "在内存中缓存相同的非流式响应。",
  YUNSHU_REPLAY_TOKEN_IDS:
    "在请求的 chat logprobs 中附上精确的 token_id，供本机无损重放验证；默认关闭，token ID 永不写入服务日志。",
  YUNSHU_RESEARCH_ACTIVITY_FILE:
    "可选的本机 gpuq 暂停握手文件（在 gpuq serving.json 的 activity_files 设置同一个文件）；不写入任何请求内容。请求在推理前等待新的安全确认，超时返回 503。",
  YUNSHU_RESEARCH_PAUSE_TIMEOUT_S:
    "请求进入推理前，等待 gpuq 暂停确认的最长秒数。",
  YUNSHU_BATCH_MAX_ITEMS: "Batch API：每个批次的请求数上限。",
  YUNSHU_BATCH_TIMEOUT: "Batch API：批次中每个请求的超时秒数（0：不限）。",
  YUNSHU_ALLOW_LOCAL_FILES:
    "允许请求引用任意本地文件路径（默认仅限 `YUNSHU_MEDIA_DIR` 之下）。",
  YUNSHU_MEDIA_DIR:
    "本地媒体路径必须位于的目录；未设置时为 `$TMPDIR/yunshu_media`。",
  YUNSHU_FILES_DIR:
    "本地 Files／Batch API 存储目录；未设置时为 `~/.yunshu/files`。",
  YUNSHU_FILES_MAX_BYTES:
    "Files API：单个上传文件的大小上限（字节，默认 512 MB）。",
  YUNSHU_FILES_TTL_DAYS:
    "Files API：上传的文件超过此天数后删除；未设置则永久保留。",
  YUNSHU_FILES_MAX_TOTAL_BYTES:
    "Files API：存储区可容纳的总字节数；超出的上传会以 413 `storage_quota_exceeded` 失败（会先清除过期文件）。0 表示不限。",
  YUNSHU_CONVERSATIONS_DIR:
    "Conversations API 存储目录（JSON，每个对话一个文件）；未设置时为 `~/.yunshu/conversations`。",
  YUNSHU_CHAT_COMPLETIONS_DIR:
    "已存储聊天补全的目录（`store=true`；JSON，每条补全一个文件）；未设置时为 `~/.yunshu/chat_completions`。",
  YUNSHU_CHAT_COMPLETIONS_MAX: "保留的已存储聊天补全数量；超过时淘汰最旧的。",
  YUNSHU_CONVERSATION_MAX_ITEMS:
    "Conversations API：单个对话可容纳的条目数上限。",
  YUNSHU_COMPACT_MAX_TOKENS: "Responses 压缩：模型所写摘要的 token 数上限。",
  YUNSHU_AUTH_TOKEN:
    "Bearer 令牌。设置后，除 health、version 和 docs 外的所有请求都需要它；未设置时推理开放，但运维类端点被拒绝。",
  YUNSHU_ADMIN_WRITE_EXEC_SETTINGS:
    "允许 `PATCH /v1/yunshu/config`（控制台设置编辑器）修改会执行主机代码或访问任意主机路径的设置：所有路径类设置、`YUNSHU_MCP_SERVERS`、`YUNSHU_TRUST_REMOTE_CODE`、`YUNSHU_CODE_EXECUTION`、`YUNSHU_ALLOW_LOCAL_FILES`。默认关闭：这些设置经 HTTP 只读，请在主机上编辑配置文件；本设置本身也无法经 HTTP 修改。",
  YUNSHU_AUTH_DISABLED:
    "完全禁用认证（运维类端点也会开放），仅供本地开发使用。",
  YUNSHU_DEBUG_TREE_PROFILE:
    "调试用：为 DFlash 树验证的每个阶段（GDN、注意力、MLP、归一化、提交）计时，请求结束时记录每轮平均。每个阶段后都会同步，因此会拖慢解码；只用来找出最耗时的阶段。",
  YUNSHU_OBSERVE:
    "观察模式（`yunshu serve --observe`）：未明确设置的观测功能一次全开——/debug/* 路由、主机遥测、服务日志、审计日志文件、logprobs 的 token id、生成捕获文件。明确设置的值优先。遥测约使 1K 后续 TTFT 增加 1.8%；速度基准测试请关闭。无令牌时 /debug/* 仅限本机。",
  YUNSHU_DEBUG_ROUTES:
    "挂载 `/debug/*` 诊断路由（engine、system、kv-cache、spec-decode 等），需要认证令牌或 `YUNSHU_AUTH_DISABLED`；`/metrics` 始终挂载。",
  YUNSHU_DEBUG_STREAM_CAPTURE:
    "调试辅助：每次 VLM 运行器生成都在此文件追加一行 JSON，包含生成的 token id、交给网关的文本片段及其拼接结果，以便比对送出的回答与实际生成内容；未设置则关闭。",
  YUNSHU_ACTOR_IDENTITY: "审计日志中为已认证请求记录的身份。",
  YUNSHU_RATE_LIMIT_RPM:
    "每个客户端的请求速率上限（每分钟请求数）；0（默认）表示关闭。本地单用户的引擎不需要，服务器对其他机器开放时再设置。",
  YUNSHU_TRUSTED_PROXIES:
    "以逗号分隔的代理 IP，其 `X-Forwarded-For` 头会被信任。",
  YUNSHU_ALLOWED_HOSTS:
    "除了回环地址名称外，本服务器接受的 Host 名称（以逗号分隔）。留空（默认）：绑定在回环地址的服务器只接受回环地址的 Host 头（localhost、127.0.0.1、[::1]；可防 DNS rebinding），绑定 0.0.0.0 则不检查。设置后，任何绑定地址都会检查；'*' 表示关闭检查。",
  YUNSHU_FOOTPRINT_SAMPLE_MS:
    "在后台线程中每 N ms 采样本进程的 `phys_footprint`，并将峰值以 `yunshu_process_footprint_bytes` 导出到 `/metrics`；0（默认）表示关闭。",
  YUNSHU_MAX_MEMORY_GB:
    "内存上限（GiB），例如 `48` 或 `48GB`（多模型模式，以及 batch runner 的加载预算与请求准入：请求会在队列等待，而不是超出上限）；`disabled` 会关闭强制机制。未设置时为统一内存的 80%。",
  YUNSHU_MEMORY_ADMISSION:
    "batch runner：主机没有足够内存余量容纳新请求的 KV 与预填工作区时（实时 macOS 可用内存、内核压力、swap 增长、内存上限），请求留在队列等待；可用内存低于保留量时释放 APC RAM 条目；加载时按权重缩小 APC 预算。空闲服务器的第一个请求一律放行。只影响调度，输出不变。0 表示关闭。",
  YUNSHU_MEMORY_RESERVE_GB:
    "为 macOS 保留的空闲内存（GiB）。未设置时为物理内存的 5%，至少 4 GiB。也是释放 APC RAM 条目的阈值。",
  YUNSHU_SSD_CACHE: "文本引擎：将前缀 KV 持久化到 SSD。",
  YUNSHU_SSD_CACHE_DIR: "文本引擎：SSD 前缀缓存目录。",
  YUNSHU_SSD_CACHE_MAX_GB:
    "文本引擎：SSD 前缀缓存的大小上限（GiB），整个目录（所有模型合计）共用一份预算。",
  YUNSHU_CACHE_RESERVE_PCT:
    "SSD 前缀缓存（APC 和文本）：缓存写入不得占用的剩余空间，以卷百分比计。保留量取此值与 `YUNSHU_CACHE_RESERVE_GB` 中较大者，也会限制缓存根目录的实际上限。",
  YUNSHU_CACHE_RESERVE_GB:
    "SSD 前缀缓存（APC 和文本）：卷上至少保留的剩余空间（GiB，见 `YUNSHU_CACHE_RESERVE_PCT`）。会使剩余空间低于此值的写入将被丢弃，溢写暂停直到空间恢复。",
  YUNSHU_CACHE_STALE_DAYS:
    "SSD 前缀缓存（APC 和文本）：检查点命名空间超过此天数未使用，或其检查点已不存在或已变更，会在淘汰其他内容之前先被移除（0 表示不按时间清除）。",
  YUNSHU_ESTREAM_RESIDENT:
    "MoE 专家流式加载：每层路由专家中常驻在内存（slot arena）的比例；其余专家在路由器选中时从 checkpoint 文件读取。-1（默认）为自动：仅当权重加上 `YUNSHU_ESTREAM_CONTEXT_TOKENS` 对应的 KV 缓存放不进内存预算时才流式加载。0 表示从不流式加载；0.05 至 1 表示固定使用该比例（1.0 会预先加载完整 arena）。无损：输出与完全常驻时逐位相同，代价是速度与 TTFT 变慢。需要 checkpoint 以堆叠专家（switch_mlp 张量）存储。",
  YUNSHU_ESTREAM_CONTEXT_TOKENS:
    "自动专家流式加载规划内存时采用的上下文长度：权重加上此 token 数的 KV 缓存放不进时就流式加载专家。若模型勉强放得下，调高可服务更长的提示（会流式加载更多专家）。0 表示最小上下文。",
  YUNSHU_ESTREAM_PRUNE_COVERAGE:
    "有损，默认关闭。MoE 专家流式加载：丢弃每层的冷门路由专家。数值是保留的专家必须覆盖该层已记录路由流量的比例（0.97 = 用量最高、合计承载 97% 选择的专家）；0 = 关闭。被丢弃的专家会从路由器屏蔽（top-k 在保留的专家上重新归一化）且不再加载，权重因此变小。输出不再等同于检查点：请先量测 KL 散度。需要路由配置文件；哈希路由层保持完整。",
  YUNSHU_APC_DRAFT_WINDOW_GB:
    "在 APC 检查点旁保留 DFlash 草稿模型上下文窗口的内存预算（GiB，每份约 0.1 GiB）。前缀命中时草稿模型直接使用保存的窗口，恢复接受率。无损：每个草稿都由主模型验证。0 表示关闭。",
  YUNSHU_APC_CONVERSATION_IDLE_S:
    "对话在此时长内保持活跃，窗口内最新的检查点（tip）受 APC 预算逐出保护：最近一次存储或精确命中会刷新界限。默认 1800 秒覆盖生产对话间隔 3-17 分钟；内存压力下受保护的 tip 仍会在准入拒绝任何人之前写回 SSD 释放。0 禁用保护。",
  YUNSHU_CHINESE_ENGLISH_PENALTY:
    "避免中文回答夹杂英文单词与简体字：回答正在写中文叙述时，把提示中没出现过的小写英文单词 token 的分数降低这么多；提示以繁体中文撰写时，含简体专用字的 token 也一并降低。名称、单位、代码、数学式、工具调用、思考内容，以及带 schema 或语法的请求都不受影响，draft 仍照常运行。0（默认）为关闭；单个请求可用 chinese_english_penalty 自行设置。",
  YUNSHU_REPEAT_STOP_TOKENS:
    "回复把同一段内容（一个词到一个段落）重复至少三次、累计达到这么多 token 时就结束；finish_reason 仍是 length，x_yunshu.stopped_by 会写 repeat。0（默认）表示从不。建议值 512：64 与 128 会误切有许多相同行的代码与表格，256 仍会切掉很长的零或相同行。",
  YUNSHU_PREVENT_SLEEP:
    "生成回复时不让 Mac 因闲置而睡眠，远程客户端的回复才不会中断；屏幕仍可关闭。设为 0 则停用。",
  YUNSHU_VISION_CACHE_GB:
    "已编码图片特征的内存（GiB），按图片内容保存：含图片的对话每一轮只需编码新的图片。未设置时约可容纳当前模型的 64 张截图，且不超过物理内存的 2%；内存吃紧时最先释放。设为 0 则每次请求都重新编码所有图片。",
  YUNSHU_TTS_CACHE_DIR:
    "语音模型所需语言数据的文件夹（Kokoro 念英文用）。第一次念英文之前下载一次。",
  YUNSHU_APC_MEMORY_GB:
    "VLM 运行器前缀缓存（APC）的内存预算（GiB）；0 表示禁用。未设置时取扣除权重与系统／激活值保留后剩余内存的一半，上限为机器的四分之一和 1 GiB（SSD 层关闭或其卷快满时为 32 GiB），剩余不足 1 GiB 时关闭。27B 检查点每个缓存 token 约需 130 KiB。",
  YUNSHU_APC_DISK:
    "APC 的 SSD 层：被内存淘汰的前缀检查点（以及关闭时仍在内存中的）会写入磁盘，之后读回而非重新预填充（按位精确、无损；27B 检查点加载比预填充快约 20 倍）。设为 0 则前缀缓存只放内存。",
  YUNSHU_APC_DISK_DIR:
    "APC SSD 层的目录；未设置时为 `~/.yunshu/cache/apc`（内置磁盘）。可放到高速卷上以保持内置磁盘干净。",
  YUNSHU_KV_PRECISION:
    "Qwen3.5 系列运行器解码行的 KV 缓存精度：`bf16`（无损）或 `int8`（KV 内存和读取带宽约为 0.53 倍，注意力有小幅误差，以质量换内存）。选 int8 时每个解码行的 KV 都是 int8，单个请求与并发请求一样，推测解码的草稿与验证也读取 int8 KV，所以回复不会因为有没有其他请求重叠而不同。预填与前缀缓存保持 bf16。 文本 checkpoint 另可用 `auto`（KV 超过约 2 GiB 时改用 8 位）与 `q2` / `q3` / `q4`（对应位数）；除 `bf16` 外都是有损的。",
  YUNSHU_DECODE_ATTN_QUANT:
    "Inkling-2 模型稠密注意力投影的仅解码量化副本（有损；速度对质量）：`off`（默认，使用精确的稠密权重）或 `8` / `6` 位（affine，group 64），只用于单 token 解码步骤。Prefill、verify 块与前缀缓存仍用稠密权重；副本额外占用注意力权重的 8/16 或 6/16 内存。在 Inkling-2-Mini 上实测：解码快 7 至 13%，对稠密解码的平均 KL 约 1e-3。",
  YUNSHU_APC_RESERVE_GB:
    "前缀缓存（APC）判断是否把检查点存入 RAM 时，要在 Metal 工作集之外保留的空闲内存（GiB）。会使剩余空间低于此值的检查点被跳过（`memory_skips`）。未设置时：若模型的预填工作区在加载时已测量（通用层），则依下一个请求在该检查点的上下文所需（KV、展开与测得的预填工作区）估算，只要对话的下一轮仍放得下就会存入；其余情况为工作集的十分之一（上游默认）。无损，仅影响调度。",
  YUNSHU_APC_PERSIST:
    "前缀检查点何时写入 APC SSD 层。'store'（默认）：存入后立即交给磁盘写入线程（不在请求路径上，以临时文件加 rename 原子写入，受磁盘上限与剩余空间保留限制；同一对话较新的检查点会取代旧的），所以服务器被强制结束或崩溃后重启仍保有缓存。'evict'：只在 RAM 淘汰它时以及正常关闭时写入（SSD 写入最少；强制结束会丢失仍在 RAM 中的部分）。",
  YUNSHU_APC_DISK_CHUNKS:
    "前缀缓存 SSD 层：至少 32768 token 的检查点改存为共享分段。逐 token 数组中每个完整的 16384 token 分段存成一个以字节哈希命名的分段文件，长对话的下一轮只写新增的分段，不必整份重写；SSD 上一个对话只保留一份，而不是每轮一份。只有字节完全相同才共享：还原结果与存入时逐位一致。关闭：每个检查点一个文件。配置额外存储层时不使用。",
  YUNSHU_APC_DISK_PREFETCH:
    "前缀缓存 SSD 层：当请求命中的前缀缓存在 SSD 层、且其他请求正在解码时，先由后台线程把检查点文件（及其共享块）读入操作系统页缓存，读完才让请求进入，恢复时就不再让所有解码中的请求卡在磁盘上。等待有上限（60 秒），且只在其他请求运行时生效；已在页缓存中的文件不会重读。无损：只读取文件字节。关闭：由恢复流程自己读文件。",
  YUNSHU_SHARED_PREFIX:
    "恢复同一个前缀缓存检查点的并发请求，共享其注意力 K/V 行，而不是各持一份私有副本（Qwen4 与 Flash-Next 模型，已缓存 4096 个 token 以上）。无损：以两个指针读取完全相同的位。实验性。关闭：每个请求各得到一份私有补齐副本。",
  YUNSHU_APC_DISK_GB:
    "APC SSD 层的大小上限（GiB），整个目录共用一份预算（跨命名空间先淘汰最久未使用的文件；0 表示不设上限，仍受剩余空间保留限制）。未设置时为卷的四分之一，最多 64 GiB。27B 检查点每个 token 约 130 KiB，因此 64 GiB 约可容纳 500K token。",
  YUNSHU_PREFILL_MATMUL:
    "VLM prefill 矩阵乘法。通过资格的 27B／M5 Max／MLX 0.32.3 及以上路径在 stock 下，每段都使用 NAX；短段补至 64 行再裁切，窄门与词汇 head 保留逐行不变的 lane 算术。lane 使用全 lane 路径。decode／verify 保留原 kernel，APC 以独立算术 namespace 隔离。",
  YUNSHU_GIL_SWITCH_MS:
    "服务进程：一个 Python 线程持有 GIL 多久（毫秒）后，要让给其他想用的线程。CPython 默认的 5 ms 会让事件循环在生成线程运行 Python 时最多晚 5 ms 才醒（27B 解码：循环延迟 p99 5.3 ms，0.5 ms 降为 2.0 ms；tokens/s 不变）。仅影响调度，输出不变；0 表示沿用 CPython 默认。",
  YUNSHU_PLE_READ_THREADS:
    "Qwen3.8-Flash-Next 从 SSD 读取 n-gram 嵌入（PLE）时，用多少线程并行读取每个 token 的 48 行 PLE，而不是逐行读取（新文本每个 token 约省 7 ms）。读出的数据逐位相同，输出不变；0 表示沿用上游逐行读取。",
  YUNSHU_PLE_ROW_CACHE:
    "Qwen3.8-Flash-Next：decode 与 MTP 草稿重复读取的 PLE 行保留在内存缓存中（默认 200000 行，约 100 MB）。设为 0 关闭。",
  YUNSHU_PLE_ROWS_DIR:
    "Qwen3.8-Flash-Next 搭配 ssd-rows：重新排列后的 PLE 表所在目录（每个模型约 32 GB）。未设置时用 ~/.yunshu/cache/ple。",
  YUNSHU_PLE_STORAGE:
    "Qwen3.8-Flash-Next 的 n-gram 嵌入（PLE）表放在哪里。auto（默认）：已用 `yunshu prepare` 准备过就用 ssd-rows，否则 ssd。ssd 直接从模型文件读取需要的行，约 30 GB 的表不进内存（oQ2.5e 峰值 82.9 → 54.5 GB，输出不变）；memory 则像普通权重一样加载。",
  YUNSHU_PREFILL_BUFFER_CACHE_GB:
    "VLM 运行器：在预填充步骤之间保留的 MLX 已释放缓冲缓存大小（GiB）。未设置时为物理内存的 5%，最多 6 GiB；常驻权重使内存余量很少时改为 0.5 GiB（可压低超大模型长预填充的峰值）。可让长前缀恢复的缓冲在请求之间保持热状态；0 表示沿用上游每个块之后清除。仅影响分配器，输出不变。",
  YUNSHU_PREFILL_GDN:
    "VLM prefill 递归。chunked 在通过资格的 27B 路径，对每段都使用 chunked GDN，短尾以 identity updates 补至 64 行且保留 fp32 state；可续算切点只允许绝对 64 对齐。step 停用 split-invariant 模式；decode／verify 不变。",
  YUNSHU_PREFILL_ATTENTION:
    "VLM prefill attention。通过资格的 27B／M5 Max／MLX 0.32.3 及以上路径，tile 对所有 query 长度使用 BQ32，包含非对齐短尾；其他设置保留 1024 行门槛。stock 停用 split-invariant 模式。APC namespace 纳入此算术；decode／verify 不变。",
  YUNSHU_APC_DISK_TIERS:
    "SSD 目录之下的其他 APC 存储层，以逗号分隔的 `PATH[@GiB]`（外接 SSD、HDD、NAS）。启动时会测量各卷并按读取速度排序；被淘汰的检查点会下移而非删除，且仅在恢复比重新预填充更快时才由该层服务命中。未挂载的层会跳过。无损；未设置则只用 SSD。",
  YUNSHU_APC_DISK_ENCODING:
    "较低层 APC 存储（`YUNSHU_APC_DISK_TIERS`）保存检查点的方式：`raw`（SSD 文件的副本）、`zstd`（无损的字节平面重排加 zstd），或 `auto`（仅在实测能提升有效读取带宽时使用 zstd，例如慢速磁盘和网络共享）。绝不有损。",
  YUNSHU_APC_WARM:
    "APC WARM 层：前缀检查点离开内存（HOT）层、进入 SSD 之前的处理方式。`off`：直接写入 SSD；`lossless`：压缩后留在内存（按位精确，消耗 CPU）；`int8`／`int4`：注意力 K/V 以量化码保存（有损；SSD 层仍保留精确状态）。WARM 层占用 APC 内存预算中 `YUNSHU_APC_WARM_SHARE` 的比例。",
  YUNSHU_APC_WARM_SHARE:
    "启用 `YUNSHU_APC_WARM` 时，WARM 层占 APC 内存预算（`YUNSHU_APC_MEMORY_GB`）的比例，其余由 HOT 层使用；APC 内存总量不会增加。",
  YUNSHU_MEDIA_MAX_IMAGE_BYTES: "请求可通过 URL 引用的图片大小上限（字节）。",
  YUNSHU_MEDIA_INSECURE_SSL: "TLS 验证失败时，改用不验证的方式重试图片下载。",
  YUNSHU_MTP:
    "Qwen3.5 系列 VLM：使用检查点的 MTP 头进行草稿（批不变；开启与关闭推测解码结果相同）。",
  YUNSHU_DRAFT:
    "Qwen3.5 系列 VLM：推测解码草稿覆盖。可填 DFlash 草稿模型目录；`mtp` 强制使用检查点的 MTP 头；`dmtp` 同时使用 MTP 头与匹配的 DFlash2 草稿模型（每一轮采用量测较快者；免训练，不是论文中训练的转接器）；`off` 禁用草稿。未设置时，若模型目录或 Hugging Face 缓存中有匹配的 DFlash2 草稿模型则自动使用，否则使用 MTP 头。",
  YUNSHU_SPEC_CALIBRATE:
    "Qwen3.5 系列 VLM：自动选择会用检查点 MTP 头时，首次预热以一段短的贪婪请求分别在有头与无头下解码（在本进程内，不再加载第二份模型），采用较快者并按设备与检查点记住。推测解码开启与关闭输出相同，因此该选择不影响输出。关闭时改由静态的各规格表决定。",
  YUNSHU_MTP_BLOCK_SIZE:
    "草稿块大小（对 DFlash 而言是其按接受率调整的深度上限）。未设置时，Flash-Next（qwen4）的 MTP 为 2，其他 MTP 为 6，DFlash 为草稿模型训练时的块大小。",
  YUNSHU_SPEC_COPY_ROWS:
    "Qwen3.5 系列 round driver 上的 DFlash 草稿：提示词复制回合可使用的验证行数（复制草稿数 = 行数 - 1；低于 3 时关闭复制回合）。复制回合会在提示词和已生成文本中找出当前尾部最长的先前出现处，提出其后续内容；复制的草稿由同一次验证检查，因此输出不变（贪婪：与普通解码相同；采样：keyed-sampler 精确）。引用上下文的代理、代码编辑与多轮流量，每回合可提交数倍的 token。受普通 guide 约束或强制 token 的行不做复制。宽度受后端认证验证宽度限制（密集通道投影且兼容 tile attention 为 32，否则为 8），也受 driver 的 32 行批次上限限制。默认 32 行（2026-10-20 32K 筛选，DFlash code +14.5%，输出相同）。MTP 草稿的行在 round driver 上没有提示词复制草稿器，因此不受此值影响。",
  YUNSHU_DRAFT_BITS:
    "Qwen3.5 系列 DFlash 草稿模型的权重位数：8（默认）、4，或 0 表示保留原出厂的 bf16。草稿由目标模型验证，因此任何值的输出 token 都相同；位数越少，草稿模型每回合读取的字节越少，但接受率可能下降。",
  YUNSHU_DFLASH_POSITIONS:
    "Qwen4（Flash-Next）DFlash2：每回合最多可用的草稿位置数。实际深度按每种批次形状实测的每毫秒 token 数自动选择，这个值只是上限。0 表示草稿模型训练时的区块减一（7）。",
  YUNSHU_SPEC_TREE:
    "Qwen3.5 系列 DFlash 推测树：round driver 会为每个 DFlash 行自行建立草稿树，此值不决定是否建树。`auto`（默认）另外会在加载时预先编译快速树验证内核（需提示词复制已启用且支持的密集 27B 通道），使第一个长请求不必再等待这些 Metal 编译；`off` 与 `tree` 对服务路径没有额外作用（`tree` 会把钩子装进 mlx-vlm 的单请求循环，服务路径不会调用该循环）。相同 seed 下，推测与普通解码的 token 和请求的 logprobs 保持一致。",
  YUNSHU_NGRAM_DEFAULT:
    "文本模型：默认对贪婪请求启用无损的 n-gram 推测解码（也可由单次请求的 `spec_decode` 启用）。在重复性高的输出上有优势。",
  YUNSHU_SPEC_PROPOSER: "文本模型：n-gram 推测解码所用的提案器类型。",
  YUNSHU_GENERIC_HEAD:
    "通用层（round driver）：所服务模型附带的草稿头（DeepSeek-V4-Flash DSpark）。`off`（默认）不加载；`request` 对带 spec_decode 的请求进行草拟；`default` 另对每个贪婪行进行草拟。",
  YUNSHU_GEMMA4_ASSISTANT:
    "文本 Gemma-4 模型：辅助草稿模型目录（共享 KV 的推测解码草稿模型）。",
  YUNSHU_BG_STREAM_MAX_FRAMES:
    "Responses 后台流：每条流保留在内存中、供重新连接的 SSE frame 数（默认可覆盖 64K token 的回复）。超过上限时丢弃最旧的 frame，比它更早的重新连接会收到 410 错误。",
  YUNSHU_BG_STREAMS_MAX_LIVE:
    "可同时运行的 Responses 后台流数；达到上限时新的后台流会收到 429 错误。",
  YUNSHU_STREAM_STALL_S:
    "单次响应写入可被阻塞的秒数，超过即视为客户端已断开（客户端保持连接但不再读取）。该请求随即走正常的断开流程：取消其 row 并释放 KV。每次写入都在上限内完成的慢速客户端不会被切断；0 = 不设上限。",
  YUNSHU_SDPA_CHUNK:
    "M1–M4、head_dim 256：将原生长 prefill 注意力的后备路径按查询行分块，使分数张量保持在 1 GiB 以下（选用：与原生路径不完全逐位相同，因果遮罩约差 1 个 bf16 ulp）。",
  YUNSHU_JUMP_FORWARD:
    "文本模型：JSON schema 输出中由语法强制决定的结构性 token 直接输出，不经过前向传递。",
  YUNSHU_JSON_SCHEMA_ENGINE:
    "负责 JSON schema 和 `json_object` 约束解码掩码的引擎：`llguidance`（248K 词表上每 token 掩码中位数约 0.25 ms；属性按 schema 顺序）或 `inhouse`（Python 状态机，中位数约 3 ms；属性顺序不限）。llguidance 无法编译的 schema，在内置引擎支持时会回退到内置引擎。",
  YUNSHU_GRAMMAR_PREWARM:
    "模型加载时在后台构建 llguidance 词元表，使第一个约束请求不必花约一秒遍历词表。每种掩码宽度约占用 0.45 GiB 原生堆；设为 0 则在首次使用时构建。",
  YUNSHU_QUANT_MODE:
    "加载时在内存中量化权重（有损，以质量换内存）：`mxfp4`、`nvfp4`、`mxfp8` 或 `affine`（留空则保持检查点原样）。",
  YUNSHU_QUANT_CONFIG:
    "`affine` 内存内量化的位数和分组大小：JSON（含 `bits` 和 `group_size` 键）或 `bits`／`bits,group` 格式。",
  YUNSHU_GC_POLICY:
    "VLM 运行器的 Python 循环回收策略：`defer`（默认）冻结启动堆，并在请求到达至第一个 token 之间暂停回收，避免第 2 代回收延迟首个 token；`freeze` 仅冻结；`default` 为 Python 原生行为。输出不变。",
  YUNSHU_NEXT_TURN_PREFILL:
    "回复后空闲时，以 prefill 算术预演下一轮 assistant 文字并存 APC，不重用 decode KV。默认 stride 在通过资格的 27B 路径停在 assistant 结束前最后的绝对 64 对齐位置；其他路径保留完整 atom。相同对话可接手执行中预演，其他请求取消。off 停用；boundary／exact 在旧路径保留额外 assistant-end 切分且可能改变浮点舍入。",
  YUNSHU_NEXT_TURN_DELAY_S:
    "回复后至开始下一轮预演的秒数。默认 0.3，让立即追问（代理循环）在预演开始前抵达而只需预填一次，较晚的相符追问则接手执行中的工作；0 表示空闲即开始，立即追问会多花约 0.15–0.25 秒（预演加一次短尾请求）。有前台请求等待时不启动预演。",
  YUNSHU_APC_REFERENCE_MIN_GB:
    "前缀缓存：K/V 至少达到此 GiB 的提示，其最后一个规划检查点改以“引用检查点”保存：已结束的行把自己的缓冲区移入缓存，检查点不需要第二份拷贝（1M token 的 Qwen4 对话否则要拷贝 25 GiB 并使用 swap）。内容与拷贝版逐字节相同。0 一律拷贝；尚未支持的缓存类型（27B）照旧拷贝。",
  YUNSHU_QSA_SPARSE_PREFILL:
    "Qwen3.8-Flash-Next（qwen4_exp），M5 级 GPU：在张量单元上执行提示行的索引稀疏 QSA 注意力，每个（行，key 头）一个线程组，共享同一 key 头的 12 个 query 头作为一个矩阵乘操作数，选中的 key 只读一次，取代上游对每个 query 头重复读取选中 key 的标量核心。每一行的结果只取决于该行，因此预填与分块方式无关；算术与上游不同（fp32 累加顺序不同，并非质量变化）。解码与推测验证不受影响。默认开启：Flash-Next oQ2.5e 的 8K/32K/128K 冷 TTFT 分别降低 25/24/20%，推测开关一致与缓存命中一致仍成立，输出比原生核心更接近 fp32 注意力参考（KLD 0.0685 对 0.0731）。关闭：使用上游纯量核心。",
  YUNSHU_QSA_ZEN_SELECT:
    "Qwen4 / Qwen3.8-Flash-Next（qwen4_exp）QSA 索引器 prefill（提示行至少 64 token、block 数多于 top-k）：改用移植的 ZenQSA-Metal block indexer 评分并挑选 pooled block，而非 fp32 矩阵乘加每行一个 1024 线程组。评分在 M5 张量单元上执行，每线程组 64 行共用每块 32 个 pooled key，所以一块 key 每 64 行只读一次；挑选是 12-bit 直方图，加上只在线程组内存中细分切割 bin 的 ballot pass。除了末位不同的分数可能翻转切割处的近平手之外，挑选结果相同。解码与投机验证不受影响。默认开启：32K–128K 的 fp32 矩阵乘挑选加速 1.27–1.34 倍、128K 冷 TTFT 减少 7.2% 且输出相同，质量闸门九条路径全部 bit-identical 通过。剩余行与不合规形状（少于 64 行、block 数不多于 top-k、非 bf16）一律走 fp32 矩阵乘路径。关闭时全部行走 fp32 路径。",
  YUNSHU_QWEN4_OMLX_DECODE:
    "Qwen3.8-Flash-Next / Qwen4：单行（one packed row）的纯解码改用 oMLX 的 hyper-connection 与路由 MoE 解码 kernel，取代引擎自己的 kernel。多行并发、验证窗口与预填仍使用引擎自己的 kernel。算术为 oMLX 的，质量由 yunshu-verify quality 判定。关闭：使用引擎自己的 kernel（仅供 A/B）。",
  YUNSHU_DRAFT_MODEL:
    "外部 mlx-lm 草稿检查点（普通语言模型草稿，而非训练过的 EAGLE 头）。",
  YUNSHU_REALTIME_OMNI:
    "Realtime 连接上的原生 Qwen3-Omni 语音：`auto`（提供可说话的模型时启用）、`on` 或 `off`（改用 ASR、LLM、TTS 级联流程）。",
  YUNSHU_OMNI_MODEL:
    "语音路径所用的模型（与所服务模型不同时设置；omni 模型作为服务模型时会自动复用）。",
  YUNSHU_OMNI_PRELOAD: "启动时预热 omni 模型，让第一个语音请求不必冷启动。",
  YUNSHU_OMNI_THINKER_MAX:
    "omni Thinker 每个语音回合最多写出的 token 数（口语回复的长度上限）。",
  YUNSHU_OMNI_PERSONA:
    "请求未提供时使用的 Realtime 系统角色设定；空字符串表示禁用。未设置时使用内置的简洁口语风格。",
  YUNSHU_REALTIME_SILENCE_MS: "服务端 VAD：模型回答前的停顿时间（ms）。",
  YUNSHU_REALTIME_BARGE_IN_MS: "在模型回复途中打断它所需的持续说话时间（ms）。",
  YUNSHU_REALTIME_VAD_THRESHOLD: "服务端 VAD 的语音检测阈值。",
  YUNSHU_REALTIME_PREFIX_PADDING_MS:
    "服务端 VAD：检测到语音之前保留的音频长度（ms）。",
  YUNSHU_REALTIME_VAD: "服务端 VAD 实现：`energy` 或 `silero`。",
  YUNSHU_REALTIME_VAD_MODEL:
    "`YUNSHU_REALTIME_VAD=silero` 时使用的 Silero VAD 模型 id。",
  YUNSHU_REALTIME_TURN_MODEL:
    "已转换的 Fish ATD 检查点：`semantic_vad` 回合检测（回合开始与结束、附和语、暂存草稿回复）使用它。未设置时 `semantic_vad` 使用能量 VAD。",
  YUNSHU_REALTIME_AUDIO_INPUT:
    "Realtime 级联模式下，针对声明支持音频输入的聊天模型：`direct` 直接把提交的音频交给它，`transcript` 交给它 ASR 模型的文字。在测量支持直接收听之前，`auto` 等同 `transcript`。会话可用 `input_audio_mode` 覆盖。",
  YUNSHU_REALTIME_TURN_SESSIONS:
    "可同时使用回合模型的 Realtime 会话数，0 表示不限制；超出限制的会话使用能量 VAD、会收到通知，并在有空位时使用回合模型。每个会话最多占用约 0.65 GB，并在共享的 GPU 线程上每 320 ms 运行一次。",
  YUNSHU_TTS_STREAM_INTERVAL:
    "流式语音（Qwen3-TTS、Orpheus、CSM、Drama-3）每块音频的秒数，最小 0.08。越短开始和停止越快；0 表示每段只发送一块。",
  YUNSHU_REALTIME_MAX_INPUT_AUDIO_BYTES:
    "Realtime：可缓冲的输入音频大小上限（字节）。",
  YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS:
    "Realtime：每个会话保留的对话条目数。",
  YUNSHU_DIFFUSION_SCHEDULER: "图像生成采样器覆盖（留空则使用管线自带的）。",
  YUNSHU_IMAGE_QUANTIZE:
    "图片模型加载时量化成几位（0 = 按文件原样）。有损，所以默认关闭：8 能保持构图与颜色，4 画出的构图会不同。文件本身已量化的部分以文件为准。",
  YUNSHU_IMAGE_METADATA:
    "把生成图片用的提示词、种子、步数、尺寸与模型名称写进图片本身。默认关闭：图片分享出去时，里面的提示词任何人都能看到。",
  YUNSHU_MCP_CONFIG:
    "列出工具服务器的 MCP 客户端配置文件（JSON）。未设置时读取 `~/.yunshu/mcp.json`（如果存在）。",
  YUNSHU_MCP_SERVERS:
    "以 JSON 数组指定的 MCP 工具服务器（`YUNSHU_MCP_CONFIG` 的替代方式）。",
  YUNSHU_WEB_SEARCH_PROVIDER:
    "服务端 `web_search` 工具的搜索后端。`auto` 依次选用第一个已配置的 searxng、brave、tavily、exa；`none` 表示禁用。未配置时，请求会收到 API 的 `unavailable` 错误并附带提示。",
  YUNSHU_SEARXNG_URL:
    "自行部署的 SearXNG 实例的基础 URL（需启用 JSON 输出），例如 `http://127.0.0.1:8080`；是推荐的注重隐私的默认选择。",
  YUNSHU_BRAVE_API_KEY: "Brave Search API 密钥。",
  YUNSHU_TAVILY_API_KEY: "Tavily API 密钥。",
  YUNSHU_EXA_API_KEY: "Exa API 密钥。",
  YUNSHU_WEB_SEARCH_RESULTS: "每次 `web_search` 调用返回的结果数。",
  YUNSHU_WEB_SEARCH_CACHE_TTL:
    "同一 `web_search` 查询在内存中直接回应、不再询问后端的秒数。0 表示停用缓存。",
  YUNSHU_WEB_FETCH:
    "提供服务端 `web_fetch` 工具（不需要搜索提供方）。关闭时，`web_fetch` 请求会收到 `unavailable` 错误。",
  YUNSHU_WEB_FETCH_ALLOW_PRIVATE:
    "允许 `web_fetch` 访问私有、回环和链路本地地址。关闭（默认）时会拦截这些地址，包括重定向和 DNS 解析之后（SSRF 防护）。",
  YUNSHU_WEB_FETCH_MAX_BYTES: "`web_fetch` 下载的响应体大小上限。",
  YUNSHU_WEB_FETCH_TIMEOUT: "`web_fetch` 等待网页的秒数。",
  YUNSHU_WEB_FETCH_MAX_TEXT_CHARS:
    "交给模型的提取网页文本会截断至此字符数（请求的 `max_content_tokens` 可进一步调低）。",
  YUNSHU_CODE_EXECUTION:
    "在本机于 Anthropic sandbox-runtime（srt；可选，需要 Node 22.12 以上）内提供代码执行工具（Anthropic `code_execution_*`、OpenAI Responses 的 `code_interpreter` 与托管 `shell`、OpenAI `/v1/containers` API）。关闭时声明这些工具的请求返回 400；开启但没有 srt 时返回 503，绝不在沙盒外执行。",
  YUNSHU_CODE_EXECUTION_ROOT:
    "存放代码执行容器的目录（每个容器一个子目录，权限 0700）。",
  YUNSHU_CODE_EXECUTION_TIMEOUT:
    "单次代码执行调用可运行的挂钟秒数，超过即终止；同时作为 CPU 时间上限。Python cell 等待客户端工具结果的时间不计入。",
  YUNSHU_CODE_EXECUTION_MEMORY_MB:
    "单次代码执行调用可使用的常驻内存（MB），按整个进程组采样；超过即终止。OpenAI 容器的 `memory_limit` 只能再往下调。",
  YUNSHU_CODE_EXECUTION_NETWORK_ALLOW:
    "沙盒可连接的主机，以逗号分隔（`example.com`、`*.example.com`、`host:443`）。留空：完全没有网络，包括 loopback。OpenAI 容器的 `network_policy` 只能缩小这份清单。",
  YUNSHU_CODE_EXECUTION_TTL_MIN:
    "代码执行容器闲置多少分钟后，连同其文件一并删除。OpenAI 容器的 `expires_after.minutes` 只能缩短。",
  YUNSHU_MCP_CONNECTOR:
    "提供 MCP 连接器：Anthropic 的 `mcp_servers` 和 OpenAI Responses 的 `mcp` 工具由本服务器执行，并通过可流式 HTTP／SSE 连接到指定的 MCP 服务器。",
  YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE:
    "允许 MCP 连接器访问私有和回环的 MCP 服务器（本地工具服务器是常见情况）。关闭时仅限公网地址。",
  YUNSHU_MCP_CONNECTOR_TIMEOUT:
    "MCP 连接器单次调用（initialize、`tools/list`、`tools/call`）可耗用的秒数，含 DNS 解析。",
  YUNSHU_MCP_CONNECTOR_MAX_BYTES:
    "MCP 连接器服务器单次回复（JSON 体或单个 SSE 事件）解压缩后的大小上限。",
  YUNSHU_SERVER_TOOL_MAX_ITERATIONS:
    "单个请求最多可进行的“生成、运行工具、继续”回合数。到达上限的该回合不再提供服务器工具，模型会从已收集的结果作答。",
  YUNSHU_MODEL_ALIASES:
    "多模型模式：将代理请求的模型名称（`claude-sonnet-4-5`、`opus`、`gpt-5`）映射到实际提供的模型，格式为“模式到模型 id”的 JSON 对象；模式可为完整名称、`prefix*` 或 `*`（先匹配者优先；真实模型名称始终优先）。单模型模式本来就会响应所有名称。",
  YUNSHU_LOG_LEVEL: "Yunshu日志记录器的日志级别（第三方记录器保持 WARNING）。",
  YUNSHU_AUDIT_LOG_FILE: "同时将审计日志写入此文件。",
  YUNSHU_LOG_MAX_MB:
    "服务日志（launchd）：日志文件达到此大小（MiB）时轮转；0 表示关闭按大小轮转。",
  YUNSHU_LOG_ROTATE_HOURS:
    "服务日志：距上次轮转超过此小时数时也进行轮转；0 表示关闭按时间轮转。",
  YUNSHU_LOG_KEEP: "服务日志：保留的已轮转文件数（gzip 压缩，机密已脱敏）。",
  YUNSHU_LOG_RETENTION_DAYS:
    "服务日志：删除超过此天数的已轮转文件；0 表示保留到 `YUNSHU_LOG_KEEP` 将其清除为止。",
  YUNSHU_SERVE_LOG:
    "每完成一次生成请求，就将一行仅含数字的 JSON（耗时、token 数、推测解码接受率、缓存层、并发度、arm、build）写入本地有大小上限并会轮转的文件。绝不包含提示词、输出或 token id。默认关闭，数据不会离开本机。",
  YUNSHU_SERVE_LOG_DIR:
    "服务记录（serve log）的目录；未设置时为 `~/.yunshu/logs`。",
  YUNSHU_SERVE_LOG_MAX_MB:
    "服务记录：达到此大小（MiB）时轮转；配合 `YUNSHU_SERVE_LOG_KEEP`，目录大小上限为 max * (keep + 1)。",
  YUNSHU_SERVE_LOG_KEEP: "服务记录：保留的已轮转文件数。",
  YUNSHU_ARM:
    "在服务记录中记录本服务器所运行配置组（arm）的标签，用于离线 A/B 分析；不会改变任何行为。",
  YUNSHU_GATEWAY_URL: "`yunshu` CLI 客户端命令所使用的服务器 URL。",
  YUNSHU_API_KEY:
    "客户端：`yunshu` CLI 发送给服务器的 Bearer 密钥（`yunshu statusline`），也会传给 `yunshu launch` 启动的编程代理（Codex 以它作为供应商密钥）。服务器不会读取它；服务器端请设置 `YUNSHU_AUTH_TOKEN`。",
  YUNSHU_HF_ENDPOINT:
    "`yunshu serve` 使用的 Hugging Face Hub 端点（会导出为 `HF_ENDPOINT`）。",
  YUNSHU_HISTORY_INTERVAL_S:
    "控制台历史：内存中历史环的采样间隔（秒），数据包括吞吐、请求数、内存、TTFT 百分位，供 GET /v1/yunshu/history 使用；0 表示关闭采样。环的大小固定，不会增长。",
  YUNSHU_HISTORY_HOURS:
    "控制台历史：历史环保留的小时数（容量 = 小时数 × 3600 ÷ 采样间隔，启动时一次分配；5 秒间隔下 12 小时约 0.4 MiB）。",
  YUNSHU_EVALS_DIR:
    "Evals API 本地 JSON 存储的文件夹；未设置时为 `~/.yunshu/evals`。",
  YUNSHU_MEDIA_MAX_VIDEO_BYTES: "请求通过网址引用的视频大小上限（字节）。",
  YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT:
    "聚合搜索每个来源的期限（秒）；慢的来源不会拖住整个查询。",
  YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT:
    "每个付费搜索服务（Tavily、Brave、Exa、Serper、Perplexity、Mojeek）每天最多调用几次；0 = 不设上限。自动搜索只在免费来源少于 3 条结果时才使用付费服务。",
  YUNSHU_WEB_SEARCH_HEALTH_FILE:
    "搜索来源健康状态的小型快照文件（不含查询、搜索结果或凭证），供 `yunshu config` 读取。",
  YUNSHU_WEB_SEARCH_DISABLED:
    "自动联网搜索中要排除的搜索来源，以逗号分隔（例如 ddg_html,mwmbl），不论有没有设置密钥。控制台的搜索来源页会写入。",
  YUNSHU_WEB_DDG:
    "在自动联网搜索中加入 DuckDuckGo HTML。测试主机上每个请求都被要求机器人验证，因此默认关闭；明确指定 provider=ddg_html 也算启用。",
  YUNSHU_WEB_MWMBL:
    "在自动聚合搜索中加入 Mwmbl 开放小型网站索引（数据为 CC-BY-NC-SA 4.0，限非商业）；明确指定 provider=mwmbl 也算同意。",
  YUNSHU_WEB_KEYLESS:
    "允许不需密钥的 DuckDuckGo（尽力而为，可能被封锁）与 Wikipedia 搜索；查询文字与 IP 会离开这台机器。",
  YUNSHU_MOJEEK_API_KEY:
    "Mojeek 独立索引的 API 密钥；设置后会加入自动聚合搜索。",
  YUNSHU_MARGINALIA_API_KEY:
    "明确选用 Marginalia 小型网站搜索；公开 API 数据为 CC-BY-NC-SA 4.0（非商业），商业密钥另有条款，没有默认的公用密钥。",
  YUNSHU_SERPER_API_KEY: "Serper（Google 搜索结果）的 API 密钥。",
  YUNSHU_PERPLEXITY_API_KEY:
    "Perplexity Search 的 API 密钥（原始搜索结果，不是 Sonar）。",
  YUNSHU_WEB_RESEARCH:
    "用来源页面、不受信任的摘录与本地排序补强搜索摘要；稳定的可选功能，质量评估前不默认开启；抓取的网址会离开这台机器。",
  YUNSHU_WEB_RENDER:
    "高级 Tavily 抓取／爬取／地图在遇到只有 JavaScript 外壳的页面时，改用本地 Chromium 后备（需 web-render 包与已安装的 Playwright Chromium；只发同源 GET，不带 cookie，不会自动下载浏览器）。",
  YUNSHU_WEB_RESEARCH_BUDGET: "补强搜索摘要的整体期限（秒，最多 4）。",
  YUNSHU_WEB_RESEARCH_PAGES: "每次补强最多取用的来源页面数（上限 6）。",
  YUNSHU_WEB_RESEARCH_MODEL:
    "已加载的本地嵌入模型 id；不会自动加载模型，没有或不可用时只用 BM25。建议 Qwen3-Embedding-0.6B。",
  YUNSHU_TELEMETRY:
    "免权限的 Apple 功耗、GPU 与温度采样器（`on` 或 `off`）；需重启。",
  YUNSHU_TELEMETRY_INTERVAL_S: "主机遥测采样间隔（秒）；需重启。",
  YUNSHU_SERVE_LOG_RETENTION_DAYS:
    "历史 API 元数据的保留天数；0 表示不按时间过滤。",
  YUNSHU_CONSOLE:
    "`yunshu serve` 同时以并行进程启动主控台进程（网页主控台、文档、历史记录器）。它不加载 MLX，引擎重启或崩溃时仍持续运行。`--no-console` 可关闭。",
  YUNSHU_CONSOLE_HTTPS_PORT:
    "主控台同时以 HTTPS 提供的端口，证书由主控台自己制作。从其他设备打开时，浏览器只在 HTTPS 网页提供麦克风、摄像头和通知。未设置：主控台对局域网开放时使用下一个端口；0 为关闭。",
  YUNSHU_CONSOLE_PORT:
    "主控台进程的端口。8100 避开引擎的 8000 与常见的开发服务器。",
  YUNSHU_HOST:
    "引擎的绑定主机（--host 优先）。127.0.0.1 只服务本机；0.0.0.0 也服务局域网（此时请设置认证令牌）。",
  YUNSHU_CONSOLE_HOST:
    "主控台进程的绑定主机。未设置时：并行启动沿用引擎的主机，单独运行为 127.0.0.1（0.0.0.0 也服务局域网）。",
  YUNSHU_CONSOLE_ENGINE:
    "主控台进程监看并转发请求的引擎地址。未设置时：启动它的引擎，否则为 http://127.0.0.1:8000。",
  YUNSHU_HOME:
    "状态目录：API 密钥、控制台令牌、已保存的对象、日志与配置。第二个实例使用自己的值时不会动到第一个的数据。未设置：~/.yunshu。",
  YUNSHU_OPEN_LAN_TOOLS:
    "没有令牌也没有 API 密钥时：允许其他机器使用付费网页搜索、代码执行与 MCP 服务器。关闭（默认）：仅限这台 Mac。",
  YUNSHU_BEHIND_PROXY:
    "引擎或控制台前面有反向代理或隧道时开启：任何来源地址都不算所有者，密钥、设置、模型文件与编程代理在这台 Mac 上也要管理员令牌或管理员密钥。关闭（默认）：这台 Mac 上直接连入的调用者就是所有者。",
  YUNSHU_AGENT_FROM_LAN:
    "允许其他机器以管理员凭证操作控制台的编程代理。关闭（默认）：代理只响应这台 Mac，它会在这里改文件、运行命令。",
  YUNSHU_AGENT_ROOTS:
    "控制台内嵌编程代理可以工作的目录，用逗号分隔（默认 ~/Projects）。代理只能打开这些目录内的项目，不能碰外面；每次写文件与运行命令都先询问。列入的目录，任何具 admin 权限的控制台用户都能在其中工作。",
  YUNSHU_CONSOLE_ENGINE_TOKEN:
    "主控台进程记录历史时读取引擎所用的 Bearer 令牌。未设置时使用 YUNSHU_AUTH_TOKEN。",
  YUNSHU_CONSOLE_DISCOVER_PORTS:
    "--engine auto 时控制台寻找 Yunshu 引擎的范围：all（默认）＝本机所有监听中的端口（排除控制台）；或 127.0.0.1 上的逗号与范围列表。只有 /health 响应符合 Yunshu 才算。",
  YUNSHU_CONSOLE_DISCOVER_S: "--engine auto 时控制台探测引擎的间隔秒数。",
  YUNSHU_CONSOLE_PAUSE_FILE:
    "暂停文件路径（JSON：pause/until/reason）。文件存在且未过期时，控制台不向任何引擎发送请求，避免干扰计时测量。",
  YUNSHU_CONSOLE_POLL_S:
    "主控台进程读取引擎的间隔（秒）；1 秒对应 1 秒的历史分辨率。",
  YUNSHU_CONSOLE_DRAIN_TIMEOUT:
    "收到 SIGTERM 后，打开中的代理流有多少秒可以完成，超时主控台会取消并退出。",
  YUNSHU_CONSOLE_HISTORY:
    "把指标历史与请求记录（仅元数据）写入 ~/.yunshu/console-history.sqlite，引擎离线期间保留为缺口与事件。",
  YUNSHU_CONSOLE_RETENTION_DAYS:
    "主控台保留 1 分钟历史、请求记录与引擎事件的天数。",
  YUNSHU_CONSOLE_DB_MAX_MB:
    "主控台历史文件的大小上限（MiB）；超过时删除最旧的数据。",
  YUNSHU_CONSOLE_DB:
    "主控台进程保存历史的位置（SQLite）。未设置时为 ~/.yunshu/console-history.sqlite。",
  YUNSHU_VERIFY_RESULTS:
    "验证结果目录（`yunshu-verify` 写入；主控台的质量验证页通过其 QA 路由读取）。未设置时这些路由返回 404 并说明原因。`yunshu-verify` 命令写入的位置也由此变量决定。",
  YUNSHU_VERIFY_GOLDEN:
    "验证质量 cell 比对所用的黄金输出目录（按模型权重分开存放）。未设置时使用验证结果目录内的 `golden`。",
  YUNSHU_ANE_FFN_SPLIT:
    "Qwen3.5 系列 prefill（有损，默认关闭）：splash 按 intermediate 通道把每层稠密 FFN 分给 GPU 与 Apple Neural Engine；ANE 通过私有 AppleNeuralEngine API，在与 Metal 共用的 IOSurface 内存上以共享事件排序执行 W8A8 部分。ANE 部分与 GPU 约差 2 至 3% RMS，输出与 off 略有不同；前缀缓存状态另行区隔。分担比例与最小步长在首次启动校准。ANE 任何失败即停用，该步由 GPU 重跑。额外约 3 GiB 内存。",
  YUNSHU_ANE_FFN_SHARE:
    "配合 ANE FFN 分担：ANE 负责的 intermediate 通道比例（0 至 1），跳过校准（以 512 通道为单位）。未设置：由校准决定。",
  YUNSHU_ANE_FFN_MIN_ROWS:
    "配合固定 ANE 比例：采用分担的最小 prompt 步长行数（512 至 2048）。未设置：512。",
  YUNSHU_ANE_FFN_CACHE:
    "已编译 ANE 程序源码与校准记录的目录。未设置：~/.yunshu/ane_cache/ffn。",
  YUNSHU_ANE_FFN_TRACE:
    "对每个分担的 prompt 步长记录 ANE 每层毫秒与 GPU 层间空档（诊断用）。",
  YUNSHU_BF16_ACTIVATIONS:
    "用于以 fp32 保存 norm 的检查点（转换后的 Fish Thinker）：激活值改用 bf16 运算。解码更快，精度略低。默认关闭。",
  YUNSHU_YARN_FACTOR:
    "以 YaRN 延伸 Qwen3.5 系列的上下文（质量选项，加载模型时读取）。1＝检查点原生 rope；4＝声明 YaRN 系数 4（Qwen3.8-27B：262144 → 1048576）。之后每个请求都走 YaRN 运算（短文本略有损失）。",
  YUNSHU_RESPONSES_STORE_MAX_BYTES:
    "Responses API 内存存储区（store: true / previous_response_id）的字节上限。超过时淘汰最久未用的响应（最新一条始终保留）。0＝不设字节上限。",
  YUNSHU_VIDEO_FPS:
    "对处理器可直接吃整段视频的模型（Qwen3-VL 系列）每秒采样的帧数。0＝使用处理器自己的采样率。",
  YUNSHU_VIDEO_MAX_FRAMES:
    "单个视频最多采样的帧数。0＝使用处理器自己的上限（仍受解码内存上限约束）。帧越多，提示词 token 越多、预填越久。",
  YUNSHU_VIDEO_DECODE_MB:
    "单个解码后视频的内存上限（8 位 RGB 帧，单位 MiB）；采样帧数会被裁到刚好放得下。",
  YUNSHU_MLX_MAX_OPS_PER_BUFFER:
    "Metal 命令缓冲区的运算数上限（4-400）。未设置：采用加载模型家族声明的值，否则用 MLX 默认。在第一个 GPU 运算前读取一次，仅对进程加载的第一个模型有效。",
  YUNSHU_MLX_INT8_QMM:
    "MLX 在预填阶段对量化矩阵乘法使用 int8 激活的路径。关闭（默认）保留完整精度激活：与较早的 MLX 比特一致，且 Qwen4 预填更快；开启为 MLX 有损的 int8 路径；auto 采用环境变量，否则为 MLX 默认值。在第一个 GPU 运算前读取一次。",
  YUNSHU_MLX_MAX_MB_PER_BUFFER:
    "Metal 命令缓冲区的大小上限（MB）。MLX 在绑定的输入超过此大小时就提交命令缓冲区，MoE 每层堆叠的专家权重因此每层各结束一个缓冲区。未设置：采用环境变量的值，否则 65536（不因大小提交）。在第一个 GPU 运算前读取一次，仅对进程加载的第一个模型有效。只影响调度。",
  YUNSHU_ESTREAM_PRUNE_MODE:
    "有损，仅在剪枝覆盖率大于 0 时有效。被剪掉的专家被选中时的处理：mask（路由改选次佳的保留专家）、alias（改跑最相似的保留专家）、skip（不加任何贡献）。",
  YUNSHU_ESTREAM_PRUNE_CRITERION:
    "有损，仅在剪枝覆盖率大于 0 时有效。保留哪些专家：frequency（最常被选）、reap（平均显著度最高）、contribution（显著度乘以选取次数）。reap 与 contribution 需要已校准的配置文件。",
  YUNSHU_SERVER_TOOL_DEADLINE:
    "单次服务器端工具调用（网页搜索／抓取、MCP 连接器、代码执行、shell）总共可用的实际秒数。超过后该调用以类型化错误结束，由模型读取。",
  YUNSHU_QSA_SCORE_BUDGET_MB:
    "Qwen4 长上下文预填：稀疏注意力块索引器每次调用可用的工作内存（MiB）。批次越大、主机同步越少，但超过实测的 256 MiB 后分配成本反而更高。无损：选出的块与此值无关。",
  YUNSHU_AUX_PLACEMENT:
    "各个非 LLM 引擎在哪里运行，以「模态=设备」成对设置（ocr、asr、tts、embedding、rerank、image；gpu、ane、cpu），例如 `rerank=ane,ocr=ane`。`ane` 让 embedding／rerank 在原生 Neural Engine 上运行（fp16，略有损），`ocr=ane` 改用 Apple Vision，它们就不再和主 LLM 抢 GPU。未设置：全部在 GPU。",
  YUNSHU_AUX_SLICE_MS:
    "辅助模型与主 LLM 之间的公平性：embedding、rerank、语音、OCR 视觉与生图的计算切成约这么多毫秒的小段 GPU 任务，主模型在段与段之间继续解码，不会被卡住。输出不变。0 = 每次调用一整段。",
};
export default settingdesc;
