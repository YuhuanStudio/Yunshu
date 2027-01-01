const settingdesc = {
  YUNSHU_DOCS_ASK_MAX_QUESTION: "文档问答助手接受的最长问题（字符）。",
  YUNSHU_DOCS_ASK_MAX_HISTORY: "文档问答助手记得几条之前的消息。",
  YUNSHU_DOCS_ASK_MAX_TOKENS: "文档问答助手回答的长度上限（token）。",

  YUNSHU_MODEL:
    "服务器只服务的那一个模型。填文件夹路径或 Hugging Face id。不论请求指定什么模型名称，都由它回答。",
  YUNSHU_MULTI_MODEL:
    "服务模型文件夹里的所有模型，第一次用到时才加载。设置了 `YUNSHU_MODEL` 时会忽略。",
  YUNSHU_MODELS_DIR:
    "模型存放的位置，一个模型一个文件夹。未设置时是 `~/.yunshu/models`，`yunshu pull` 也下载到这里。想省内置磁盘空间就指到其他硬盘。",
  YUNSHU_ICON_LOOKUP:
    "自动下载缺少的模型与供应商图标并存在本机。不想联网抓图标就关掉。",
  YUNSHU_HUB_LOOKUP:
    "到 Hugging Face 查询你的模型，显示制作者、许可证和语言。只发送公开的模型名称。",
  YUNSHU_HF_CACHE_MODELS:
    "把 Hugging Face 缓存里已有的模型也列出来。只想看模型文件夹里的就关掉。",
  YUNSHU_MODEL_TTL_SECONDS:
    "模型空闲超过这个秒数就卸载，释放内存。未设置则一直保留。只在服务多个模型时有作用。",
  YUNSHU_ALLOW_AUTO_LOAD:
    "多模型模式：允许音频请求加载尚未加载的模型（否则会被拒绝）。",
  YUNSHU_MAX_LORAS:
    "文字模型同时保留几个 LoRA 附加权重。经常在很多个之间切换时可以调高。",
  YUNSHU_TRUST_REMOTE_CODE:
    "允许模型运行自带的 Python 代码来处理分词或输入。只对你信任来源的模型开启。",
  YUNSHU_WARM_PROMPTS:
    "服务器启动时先读过的内容，之后开头相同的请求会更快开始回答。填文字或文件路径，用 `||` 分隔。",
  YUNSHU_CONFIG: "要读取的 TOML 配置文件。环境变量和命令参数的优先级比它高。",
  YUNSHU_DECODE_TAIL_SHARE:
    "回复还在生成时有新请求进来，这个值决定两边怎么分 GPU。调高让进行中的回复保持速度，调低让新请求早点开始。",
  YUNSHU_BACKGROUND_LINGER_S:
    "后台任务在你最后一次交互请求之后要等几秒才开始，让代理的下一步不用排队。0 表示立即开始。",
  YUNSHU_QUEUE_LIMIT:
    "同时允许几个生成请求运行或排队。超出的会返回错误，让程序稍后再试。0 表示不限制。",
  YUNSHU_ORPHAN_GRACE_SECONDS:
    "程序在回复途中断开时，服务器还会继续生成这么多秒。同样的请求再发来会直接接上。0 表示立即停止。",
  YUNSHU_ORPHAN_MAX:
    "最多同时保留几个已断线的回复。每个都占内存，超出时先丢掉最旧的。",
  YUNSHU_MEMORY_PRESSURE_REJECT:
    "其他请求运行中、GPU 内存用到这个比例时拒绝新请求，避免服务器崩溃。范围 0 到 1，0 表示停用。",
  YUNSHU_SAMPLING_DEFAULTS:
    "请求没给 temperature 这类参数时用哪里的默认值。`model` 用模型推荐值。`api` 用 API 标准值，例如 temperature 1.0。",
  YUNSHU_DEFAULT_MAX_TOKENS:
    "请求没给 `max_tokens` 时回复最长多少 token。0 用模型自己的输出上限。想避免回复过长再设置。",
  YUNSHU_MAX_PREFILL_TOKENS:
    "拒绝超过这个 token 数的提示词。0 表示只受模型自身上限限制。",
  YUNSHU_STARTUP_TIMEOUT:
    "模型加载超过这个秒数就算启动失败。模型很大或硬盘很慢时调高。",
  YUNSHU_DRAIN_TIMEOUT: "服务器关闭时，进行中的请求有几秒可以完成。",
  YUNSHU_KEEP_ALIVE_TIMEOUT: "空闲的 HTTP 连接保留几秒。",
  YUNSHU_UDS: "改用 Unix socket 文件而不开网络端口，给这台 Mac 上的程序用。",
  YUNSHU_WS_MAX_INFLIGHT: "一条 WebSocket 连接最多同时运行几个请求。",
  YUNSHU_WS_PING_INTERVAL:
    "服务器在 WebSocket 上发心跳的间隔秒数。0 表示停用。",
  YUNSHU_WS_SEND_QUEUE:
    "WebSocket 上最多累积几条待发消息，超过时为慢速客户端暂停生成。",
  YUNSHU_MAX_REQUEST_SIZE:
    "请求内容的大小上限（字节），默认 32 MiB。带图片的长对话被拒绝时再调高。",
  YUNSHU_PROGRESS_INTERVAL_S:
    "流式回复开始前，每隔几秒发一次进度消息。0 表示不发。",
  YUNSHU_SLOW_REQUEST_THRESHOLD: "请求超过这个秒数就在日志里记警告。",
  YUNSHU_CORS_ORIGINS:
    "允许哪些网页从浏览器调用服务器，用逗号分隔，`*` 表示全部。浏览器拦截你的网页程序时，把它的地址加进来。",
  YUNSHU_RESPONSE_CACHE:
    "把非流式的回答记在内存里，完全相同的请求直接返回同一份。",
  YUNSHU_REPLAY_TOKEN_IDS:
    "在请求的 logprobs 里附上确切的 token 编号，用来核对回复能否复现。",
  YUNSHU_RESEARCH_ACTIVITY_FILE:
    "供这台 Mac 上的性能测试队列暂停服务器用的文件。没有运行测试队列就不用设置。",
  YUNSHU_RESEARCH_PAUSE_TIMEOUT_S: "请求等待暂停确认最多几秒，超时就拒绝。",
  YUNSHU_BATCH_MAX_ITEMS:
    "一个批次最多几条请求。API 自身的上限 50,000 与 100,000 仍然有效。",
  YUNSHU_BATCH_TIMEOUT:
    "批次里每个请求最多可运行几秒，超过记为失败。0 表示不限。",
  YUNSHU_ALLOW_LOCAL_FILES:
    "允许请求指定这台 Mac 上任何文件。关闭时只能读媒体文件夹里的文件。只有调用者都是你自己时才开。",
  YUNSHU_MEDIA_DIR:
    "请求引用本机图片、音频、视频时，文件必须放在这个文件夹下。未设置时使用系统临时目录里的文件夹。",
  YUNSHU_FILES_DIR:
    "通过 Files 与 Batch API 上传的文件存放位置。未设置时是 `~/.yunshu/files`。",
  YUNSHU_FILES_MAX_BYTES: "单个上传文件的大小上限（字节）。",
  YUNSHU_FILES_TTL_DAYS:
    "超过这个天数就删除上传的文件，以及已完成的批次和它的结果。未设置表示永久保留。",
  YUNSHU_FILES_MAX_TOTAL_BYTES:
    "文件存储最多可用的空间（字节）。超出就拒绝上传。0 表示不限。",
  YUNSHU_CONVERSATIONS_DIR:
    "Conversations API 数据的存放位置。未设置时是 `~/.yunshu/conversations`。",
  YUNSHU_CHAT_COMPLETIONS_DIR:
    "用 `store` 保存的对话回复存放位置。未设置时是 `~/.yunshu/chat_completions`。",
  YUNSHU_CHAT_COMPLETIONS_MAX: "最多保留几条保存的对话回复，超出时先删最旧的。",
  YUNSHU_CONVERSATION_MAX_ITEMS: "一个保存的对话最多几个条目。",
  YUNSHU_COMPACT_MAX_TOKENS: "压缩长对话时生成的摘要最长多少 token。",
  YUNSHU_AUTH_TOKEN:
    "像密码一样的令牌，除了健康检查、版本和文档页面，每个请求都要带。开放给局域网前请先设置。",
  YUNSHU_ADMIN_WRITE_EXEC_SETTINGS:
    "允许控制台修改能运行程序或读写任意文件的设置。关闭时请到这台 Mac 的配置文件修改。",
  YUNSHU_AUTH_DISABLED: "关闭所有访问检查，包括管理功能。只在本机开发时用。",
  YUNSHU_DEBUG_TREE_PROFILE: "记录 DFlash 验证每一步的耗时。会变慢，开发用。",
  YUNSHU_OBSERVE:
    "把下面你没有自己设置的记录功能全部打开，排查问题用。不记录提示词与回复。",
  YUNSHU_DEBUG_ROUTES: "在服务器上加入 `/debug/` 诊断端点。",
  YUNSHU_DEBUG_STREAM_CAPTURE:
    "把每个回复的完整内容写进这个文件，调试用。文件含私人内容。",
  YUNSHU_ACTOR_IDENTITY: "以所有者身份发出的请求，在审计日志里记什么名字。",
  YUNSHU_RATE_LIMIT_RPM:
    "限制每个客户端每分钟最多发几个请求。0 表示不限。别人也能连到服务器时再设。",
  YUNSHU_TRUSTED_PROXIES:
    "可信任的代理 IP（逗号分隔），服务器会相信它们转发的客户端地址。",
  YUNSHU_ALLOWED_HOSTS:
    "服务器额外接受哪些主机名（逗号分隔）。监听 `127.0.0.1` 时默认只接受本机名称。`*` 表示不检查。",
  YUNSHU_FOOTPRINT_SAMPLE_MS:
    "每隔多少毫秒测一次服务器内存，峰值出现在 `/metrics`。0 表示停用，测量时才需要。",
  YUNSHU_MAX_MEMORY_GB:
    "模型最多能用多少内存（GiB），例如 `48`。超出时请求会排队。未设置是整机的 80%，`disabled` 表示不因上限卸载模型。",
  YUNSHU_MEMORY_ADMISSION:
    "内存不足时让新请求先排队，避免大量使用交换空间或崩溃。服务器空闲时的第一个请求一定会执行。建议保持开启。",
  YUNSHU_MEMORY_RESERVE_GB:
    "上一项排队机制为 macOS 和其他程序保留的内存（GiB）。未设置是整机的 5%，至少 4 GiB。电脑卡顿时调高。",
  YUNSHU_SSD_CACHE: "文本引擎：将前缀 KV 持久化到 SSD。",
  YUNSHU_SSD_CACHE_DIR: "文本引擎：SSD 前缀缓存目录。",
  YUNSHU_SSD_CACHE_MAX_GB:
    "文本引擎：SSD 前缀缓存的大小上限（GiB），整个目录（所有模型合计）共用一份预算。",
  YUNSHU_CACHE_RESERVE_PCT:
    "磁盘缓存永远不会占用的剩余空间（整盘的百分比）。和下面的 GiB 值取较大者。",
  YUNSHU_CACHE_RESERVE_GB:
    "磁盘缓存一定在磁盘上留下的最少剩余空间（GiB）。会低于它的写入会跳过。",
  YUNSHU_CACHE_STALE_DAYS:
    "某个模型超过这些天没用，或已经不存在，就删掉它的缓存。0 表示不按时间删除。",
  YUNSHU_ESTREAM_RESIDENT:
    "给放不进内存的大型专家混合（MoE）模型，决定有多少比例的专家常驻。其余用到时才从磁盘读，较慢但输出相同。-1 自动决定，0 从不这么做。",
  YUNSHU_ESTREAM_CONTEXT_TOKENS:
    "自动专家流式读取规划内存时假设的提示词长度。想处理更长的提示词就调高，会有更多专家改从磁盘读。0 按最短长度规划。",
  YUNSHU_ESTREAM_PRUNE_COVERAGE:
    "大型 MoE 模型最少用到的专家直接不加载，省内存，但输出会改变。0 表示关闭。例如 0.97 是保留覆盖过去 97% 选用次数的常用专家。依赖它之前请先比较质量。",
  YUNSHU_APC_DRAFT_WINDOW_GB:
    "复用对话时让 DFlash 辅助模型保持效果所需的内存（GiB）。0 表示停用。",
  YUNSHU_APC_CONVERSATION_IDLE_S:
    "对话在这个秒数内有动静，最新的缓存就尽量留在内存。两次消息间隔很长时调高。",
  YUNSHU_CHINESE_ENGLISH_PENALTY:
    "让中文回答少夹英文单词和简体字。0 表示关闭。名称、代码和数学式不受影响。",
  YUNSHU_REPEAT_STOP_TOKENS:
    "回复在这么多 token 内一直重复同一段就提前结束。0 表示不做。512 是合理的值。",
  YUNSHU_PREVENT_SLEEP:
    "生成回复时不让 Mac 进入睡眠，屏幕仍可关闭。希望照常睡眠就关掉。",
  YUNSHU_VISION_CACHE_GB:
    "已处理图片占用的内存，让每一轮只处理新图片。未设置按模型决定，0 表示每次全部重做。",
  YUNSHU_TTS_CACHE_DIR: "语音所需语言数据的存放位置。",
  YUNSHU_APC_MEMORY_GB:
    "用来记住读过内容的内存（GiB），让后续消息更快开始回答。未设置由 Yunshu 决定，0 表示停用。",
  YUNSHU_APC_DISK:
    "把读过内容的记录也存到磁盘，重启后还能用。只想放在内存就关掉。",
  YUNSHU_APC_DISK_DIR:
    "磁盘缓存的文件夹。未设置是 `~/.yunshu/cache/apc`。想保护内置磁盘就放到另一块快速硬盘。",
  YUNSHU_KV_PRECISION:
    "模型用多高的精度保存读过的对话。`bf16` 是完整质量。`int8`、`auto`、`q2`、`q3`、`q4` 省内存但有损（lossy）。只在长提示词内存不够时调低。",
  YUNSHU_DECODE_ATTN_QUANT:
    "只适用 Inkling-2 模型：生成回复时改用缩小的部分权重加速。`8` 或 `6` 位会损失质量，`off` 保持完整质量。",
  YUNSHU_APC_RESERVE_GB:
    "要把读过的内容留在内存前，必须保有多少剩余内存（GiB）。未设置时由 Yunshu 按模型估算。",
  YUNSHU_APC_PERSIST:
    "读过的内容什么时候写到磁盘。`store` 生成后很快写入，崩溃也能保住大部分。`evict` 只在内存满了或关闭时写，对硬盘损耗更小。",
  YUNSHU_APC_DISK_CHUNKS: "长对话按共享分块存放，每一轮只把新增部分写入磁盘。",
  YUNSHU_APC_DISK_PREFETCH:
    "在后台把磁盘上的对话缓存读进来，其他回复不会因此停顿。建议保持开启。",
  YUNSHU_SHARED_PREFIX:
    "恢复同一个前缀缓存检查点的并发请求，共享其注意力 K/V 行，而不是各持一份私有副本（Qwen4 与 Flash-Next 模型，已缓存 4096 个 token 以上）。无损：以两个指针读取完全相同的位。实验性。关闭：每个请求各得到一份私有补齐副本。",
  YUNSHU_APC_DISK_GB:
    "磁盘缓存最多占用几 GiB，先删最旧的。未设置是磁盘的四分之一，最多 64 GiB。0 表示不设上限。",
  YUNSHU_PREFILL_MATMUL:
    "Qwen3.5 系列读提示词时用哪一种运算方式。`stock` 较快。只在排查问题时更改。",
  YUNSHU_GIL_SWITCH_MS:
    "服务器内部切换任务的频率（毫秒）。一般不需要改。0 用 Python 自己的值。",
  YUNSHU_PLE_READ_THREADS: "同时用几个线程从磁盘读词表。0 表示一次读一条。",
  YUNSHU_PLE_ROW_CACHE:
    "内存里记住几行词表，避免重复读取，每行约 0.5 KB。0 表示停用。",
  YUNSHU_PLE_ROWS_DIR:
    "词表整理副本的文件夹，每个模型约 32 GB。未设置是 `~/.yunshu/cache/ple`。",
  YUNSHU_PLE_STORAGE:
    "Qwen3.8-Flash-Next 的大型词表放在哪里。`auto` 按内存决定，`memory` 全部加载，`ssd` 用到才从磁盘读，`ssd-rows` 用事先整理好的更快副本。回复内容相同。",
  YUNSHU_PREFILL_BUFFER_CACHE_GB:
    "读提示词时 GPU 库可以保留复用的内存（GiB）。未设置按你的 Mac 决定，0 表示每步都释放。",
  YUNSHU_PREFILL_GDN:
    "Qwen3.5 系列与 Flash-Next 处理提示词中递归部分的方式。`step` 是准确的默认值。`chunked` 每层较快但较不准，`off` 用普通读法。",
  YUNSHU_PREFILL_ATTENTION:
    "支持的 Mac 上读提示词用哪一种注意力运算。`tile` 较快。只在排查问题时更改。",
  YUNSHU_APC_DISK_TIERS:
    "旧缓存不删除而是搬去的其他较慢位置，例如外接硬盘。格式是逗号分隔的 `PATH@GiB`。未设置只用主缓存。",
  YUNSHU_APC_DISK_ENCODING:
    "其他存储位置怎么存放。`raw` 原样复制，`zstd` 无损压缩，`auto` 只在有帮助时压缩。",
  YUNSHU_APC_WARM:
    "写到磁盘前多一层内存压缩缓存。`off` 不用，`lossless` 无损压缩，`int8`、`int4` 压得更小但可能改变回复。",
  YUNSHU_APC_WARM_SHARE: "压缩层可用的缓存内存比例（0 到 1），总量不会增加。",
  YUNSHU_MEDIA_MAX_IMAGE_BYTES: "请求用网址引用的图片大小上限（字节）。",
  YUNSHU_MEDIA_INSECURE_SSL:
    "图片下载的证书检查失败时，改为不检查再试一次。只用于信任的网站。",
  YUNSHU_MTP:
    "让 Qwen3.5 系列模型用内置的辅助部分先猜几个字再验证，速度更快。想对比时可关掉。每次回复可能略有不同。",
  YUNSHU_DRAFT:
    "用哪种辅助方式猜字：`mtp`、`dmtp`、DFlash 辅助模型文件夹，或 `off`。未设置由 Yunshu 决定。`yunshu tune spec MODEL --write` 会测量并保存最好的。",
  YUNSHU_SPEC_CALIBRATE:
    "让服务器空闲时测试猜字加速在这台 Mac 上对这个模型是否有用，并记住结果。",
  YUNSHU_MTP_BLOCK_SIZE:
    "一次猜几个字。未设置时 Flash-Next（qwen4）的 MTP 是 2，其他 MTP 是 6，DFlash 用辅助模型自己的大小。",
  YUNSHU_SPEC_COPY_ROWS:
    "回复重复引用对话里的内容（例如改代码）时加速。数值是一次最多向前抄多少，小于 3 表示停用。",
  YUNSHU_DRAFT_BITS:
    "Qwen3.5 系列 DFlash 辅助模型的精度：8 位、4 位，或 0 保持原样。回复不变，只影响速度和内存。",
  YUNSHU_DFLASH_POSITIONS:
    "只适用 Flash-Next：DFlash 每一轮最多猜几个。0 表示用辅助模型自己的大小。",
  YUNSHU_SPEC_TREE:
    "`auto` 在加载时先备好额外的 GPU 程序，第一个长请求不用等。`off` 和 `tree` 跳过这步。回复不变。",
  YUNSHU_NGRAM_DEFAULT:
    "不需要辅助模型，直接抄前面出现过的文字来猜。对重复性高的输出有帮助，普通写作反而可能变慢。",
  YUNSHU_SPEC_PROPOSER: "文本模型：n-gram 推测解码所用的提案器类型。",
  YUNSHU_GENERIC_HEAD:
    "让其他模型系列使用自带的猜字辅助部分。`off` 不加载，`request` 在请求要求时用，`default` 所有确定性回复都用。",
  YUNSHU_GEMMA4_ASSISTANT: "Gemma 4 用来猜字的辅助模型文件夹。",
  YUNSHU_BG_STREAM_MAX_FRAMES:
    "后台流式回复保留多少内容供断线后重连。超出的旧内容会丢掉。",
  YUNSHU_BG_STREAMS_MAX_LIVE:
    "最多同时运行几个后台流式回复。超出时拒绝，直到有一个完成。",
  YUNSHU_STREAM_STALL_S:
    "客户端停止读取超过这个秒数就视为断开，释放它占用的内存。0 表示一直等。",
  YUNSHU_SDPA_CHUNK:
    "在没有新款 GPU 的 Mac（M1 到 M4）上降低某些长提示词的内存峰值。结果可能有极小差异。",
  YUNSHU_JUMP_FORWARD:
    "格式规则已经确定的文字一次写完，速度更快，但部分模型的结果可能略有差异。",
  YUNSHU_JSON_SCHEMA_ENGINE:
    "用哪个引擎让回复符合你的 JSON schema。`llguidance` 较快。`inhouse` 较慢，但字段顺序不限。",
  YUNSHU_GRAMMAR_PREWARM:
    "模型加载时先准备好结构化输出，第一个这类请求才不会慢。想省内存可关掉。",
  YUNSHU_QUANT_MODE:
    "加载时把模型权重缩小以省内存，属于有损（lossy），质量可能下降。留空保持原样，可选 `mxfp4`、`nvfp4`、`mxfp8`、`affine`。",
  YUNSHU_QUANT_CONFIG:
    "`affine` 量化的位数与分组大小，写成 `bits` 或 `bits,group`。也可以用含 `bits`、`group_size` 字段的 JSON。",
  YUNSHU_GC_POLICY:
    "Python 清理无用对象的时机。`defer` 避免在回复开始前清理。`freeze` 和 `default` 供排查问题时使用。",
  YUNSHU_NEXT_TURN_PREFILL:
    "回复怎么记住，让下一条消息更快开始。`decode` 把生成时的状态直接存下。`stride`、`boundary`、`exact` 在空闲时重新读一遍。`off` 都不做。",
  YUNSHU_NEXT_TURN_DELAY_S:
    "回复完成后几秒才开始在空闲时重读。只影响重读模式。",
  YUNSHU_APC_REFERENCE_MIN_GB:
    "超长提示词的缓存超过这个大小（GiB）时不另外复制一份，省内存。0 表示总是复制。",
  YUNSHU_QSA_SPARSE_PREFILL:
    "Flash-Next 在 M5 级 Mac 上读提示词的更快方式。只在排查问题时关闭。",
  YUNSHU_QSA_ZEN_SELECT:
    "Flash-Next 与 Qwen4 挑选长提示词要关注哪些部分的更快方式。只在排查问题时关闭。",
  YUNSHU_QWEN4_OMLX_DECODE:
    "Flash-Next 与 Qwen4 单个回复时使用另一套 GPU 程序。只在对比或排查时关闭。",
  YUNSHU_DRAFT_MODEL:
    "另外指定一个小模型，供要求猜字加速的请求使用。词表必须和主模型相同。",
  YUNSHU_REALTIME_OMNI:
    "实时语音是否用能直接听和说的模型。`auto` 在有这种模型时使用。`off` 改用分开的语音识别与语音合成。",
  YUNSHU_OMNI_MODEL:
    "语音另外使用的模型。未设置时，服务中的模型若能说话就直接用它。",
  YUNSHU_OMNI_PRELOAD: "启动时就加载语音模型，第一次语音请求不用等。",
  YUNSHU_OMNI_THINKER_MAX: "每一轮语音回复最长多少 token。",
  YUNSHU_OMNI_PERSONA:
    "会话没给指示时语音助手的说话方式。留空表示不要，未设置则用简洁口语风格。",
  YUNSHU_REALTIME_SILENCE_MS:
    "你停顿多久助手才开始回答（毫秒）。如果它常打断你，就调高。",
  YUNSHU_REALTIME_BARGE_IN_MS:
    "你要说多久才会打断助手（毫秒）。杂音常打断它时调高。",
  YUNSHU_REALTIME_VAD_THRESHOLD: "声音要多明显才算是说话。环境嘈杂时调高。",
  YUNSHU_REALTIME_PREFIX_PADDING_MS:
    "检测到说话前多保留多少毫秒的声音，避免第一个字被截掉。",
  YUNSHU_REALTIME_VAD:
    "用什么检测说话。`energy` 看音量。`silero` 用小模型，更抗杂音。",
  YUNSHU_REALTIME_VAD_MODEL: "语音检测选 `silero` 时使用的模型。",
  YUNSHU_REALTIME_TURN_MODEL:
    "转换好的 Fish 话轮检测模型文件夹，用来判断你讲完了没有。未设置时按音量判断。",
  YUNSHU_REALTIME_AUDIO_INPUT:
    "分开模型的语音模式中，能听音频的聊天模型收到你的声音（`direct`）还是转写文字（`transcript`）。`auto` 目前发转写文字。",
  YUNSHU_REALTIME_TURN_SESSIONS:
    "同时几个语音会话可以用话轮检测模型。0 表示不限。其余改按音量判断。",
  YUNSHU_TTS_STREAM_INTERVAL:
    "流式语音每段多少秒。越短越早开始播放，打断时也停得快。0 表示整段一次发。",
  YUNSHU_REALTIME_MAX_INPUT_AUDIO_BYTES: "语音会话最多暂存多少音频（字节）。",
  YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS: "每个语音会话保留几个对话条目。",
  YUNSHU_DIFFUSION_SCHEDULER: "图像生成采样器覆盖（留空则使用管线自带的）。",
  YUNSHU_IMAGE_QUANTIZE:
    "加载时缩小生图模型以省内存，属于有损。8 接近原版，4 画面差异较大，0 保持原样。",
  YUNSHU_IMAGE_METADATA:
    "把提示词和设置写进生成的图片文件。拿到文件的人都能看到。",
  YUNSHU_MCP_CONFIG:
    "列出 MCP 工具服务器的文件。未设置时，若有 `~/.yunshu/mcp.json` 就用它。",
  YUNSHU_MCP_SERVERS: "直接用 JSON 列表写 MCP 工具服务器，代替配置文件。",
  YUNSHU_WEB_SEARCH_PROVIDER:
    "网页搜索用哪个服务。`auto` 合并免费来源和你有密钥的服务，`none` 关闭搜索，也可指定 `tavily`、`searxng` 等。搜索词会传出你的 Mac。",
  YUNSHU_SEARXNG_URL:
    "你自建的 SearXNG 地址，例如 `http://127.0.0.1:8080`，要开启 JSON 输出。非必需。",
  YUNSHU_BRAVE_API_KEY: "你的 Brave Search API 密钥。",
  YUNSHU_TAVILY_API_KEY: "你的 Tavily API 密钥，让网页搜索可以使用 Tavily。",
  YUNSHU_EXA_API_KEY: "你的 Exa API 密钥。",
  YUNSHU_WEB_SEARCH_RESULTS: "每次搜索返回几条结果。",
  YUNSHU_WEB_SEARCH_CACHE_TTL:
    "同样的搜索在几秒内直接用记住的结果。0 表示每次重搜。",
  YUNSHU_WEB_FETCH: "让模型能用网址读网页。不想让模型抓网页就关掉。",
  YUNSHU_WEB_FETCH_ALLOW_PRIVATE:
    "让网页抓取可以访问本机和局域网。非必要请保持关闭。",
  YUNSHU_WEB_FETCH_MAX_BYTES: "下载网页的大小上限（字节）。",
  YUNSHU_WEB_FETCH_TIMEOUT: "等待网页的秒数。",
  YUNSHU_WEB_FETCH_MAX_TEXT_CHARS: "交给模型的网页文字上限（字符）。",
  YUNSHU_CODE_EXECUTION:
    "让模型在这台 Mac 的沙盒里运行代码。需要先安装沙盒运行环境，没装时会拒绝而不是裸跑。沙盒读不到你的主目录。",
  YUNSHU_CODE_EXECUTION_ROOT: "沙盒工作目录存放的文件夹。",
  YUNSHU_CODE_EXECUTION_TIMEOUT: "每次运行代码最多几秒，超时就停止。",
  YUNSHU_CODE_EXECUTION_MEMORY_MB: "每次运行代码可用的内存（MB），超出就停止。",
  YUNSHU_CODE_EXECUTION_NETWORK_ALLOW:
    "沙盒可以访问的主机，用逗号分隔。未设置表示完全不能联网。",
  YUNSHU_CODE_EXECUTION_TTL_MIN: "沙盒空闲几分钟后连同文件删除。",
  YUNSHU_MCP_CONNECTOR: "让 API 请求指定 MCP 服务器，由本服务器代为调用工具。",
  YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE:
    "让这类请求可以连接本机或局域网的 MCP 服务器。你自己配置的服务器一律允许。",
  YUNSHU_MCP_CONNECTOR_TIMEOUT: "调用这类服务器每次最多几秒。",
  YUNSHU_MCP_CONNECTOR_MAX_BYTES: "MCP 服务器单次回复的大小上限（字节）。",
  YUNSHU_SERVER_TOOL_MAX_ITERATIONS:
    "单个请求最多几轮工具使用，之后模型必须回答。",
  YUNSHU_MODEL_ALIASES:
    "把程序指定的模型名称对应到你实际服务的模型，写成“名称对模型”的 JSON 对象。名称可以用 `*` 结尾，例如 `claude-*`。程序只认固定名称时用。",
  YUNSHU_LOG_LEVEL:
    "Yunshu 日志的详细程度：`DEBUG`、`INFO`、`WARNING` 或 `ERROR`。",
  YUNSHU_AUDIT_LOG_FILE: "把“谁做了什么”的审计日志另外写到这个文件。",
  YUNSHU_LOG_MAX_MB:
    "后台服务的日志到这个大小（MiB）就换新文件。0 表示不按大小切换。",
  YUNSHU_LOG_ROTATE_HOURS: "每隔这么多小时也换新日志文件。0 表示不按时间切换。",
  YUNSHU_LOG_KEEP: "保留几个旧日志文件，压缩并移除机密内容。",
  YUNSHU_LOG_RETENTION_DAYS:
    "旧日志超过这些天就删除。0 表示只受上面的个数限制。",
  YUNSHU_SERVE_LOG:
    "在本机为每个请求记一行数字，例如耗时和 token 数。不保存提示词和回复。",
  YUNSHU_SERVE_LOG_DIR: "请求日志的文件夹。未设置是 `~/.yunshu/logs`。",
  YUNSHU_SERVE_LOG_MAX_MB: "请求日志到多少 MiB 就换新文件。",
  YUNSHU_SERVE_LOG_KEEP: "保留几个旧的请求日志文件。",
  YUNSHU_ARM: "写进请求日志的标签，用来区分不同测试配置，不影响其他行为。",
  YUNSHU_GATEWAY_URL: "`yunshu` 命令要连接的服务器。",
  YUNSHU_API_KEY:
    "`yunshu` 命令发给服务器、也交给编程工具的密钥。服务器本身不读它，服务器端请设 `YUNSHU_AUTH_TOKEN`。",
  YUNSHU_HF_ENDPOINT:
    "`yunshu serve` 下载时改用的 Hugging Face 地址，例如镜像站。",
  YUNSHU_HISTORY_INTERVAL_S: "服务器近期动态图表的采样间隔（秒）。0 表示停用。",
  YUNSHU_HISTORY_HOURS: "内存里保留几小时的采样。",
  YUNSHU_EVALS_DIR: "Evals API 数据的存放位置。未设置时是 `~/.yunshu/evals`。",
  YUNSHU_MEDIA_MAX_VIDEO_BYTES: "请求用网址引用的视频大小上限（字节）。",
  YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT: "等待每个搜索服务的秒数。",
  YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT:
    "`auto` 模式下每个付费搜索服务每天最多调用几次，避免超支。0 表示不限。",
  YUNSHU_WEB_SEARCH_HEALTH_FILE:
    "搜索服务状态记录的位置，供 `yunshu config` 显示。不保存搜索内容。",
  YUNSHU_WEB_SEARCH_DISABLED:
    "`auto` 模式不使用的搜索服务，用逗号分隔，例如 `ddg_html,mwmbl`。",
  YUNSHU_WEB_DDG: "把 DuckDuckGo 加进 `auto` 搜索。它常拦截自动请求。",
  YUNSHU_WEB_MWMBL:
    "把 Mwmbl 索引加进 `auto` 搜索。它的数据只能用于非商业用途。",
  YUNSHU_WEB_KEYLESS:
    "让 `auto` 搜索使用无需密钥的来源，例如维基百科、天气与新闻。搜索词和你的 IP 会传出去。",
  YUNSHU_MOJEEK_API_KEY: "你的 Mojeek 搜索 API 密钥。",
  YUNSHU_MARGINALIA_API_KEY:
    "你的 Marginalia 搜索 API 密钥。公开数据只能用于非商业用途。",
  YUNSHU_SERPER_API_KEY: "你的 Serper（Google 结果）API 密钥。",
  YUNSHU_PERPLEXITY_API_KEY: "你的 Perplexity Search API 密钥。",
  YUNSHU_WEB_RESEARCH:
    "搜索后再打开结果网页，让模型拿到更好的摘录。这些网址会由你的 Mac 抓取。",
  YUNSHU_WEB_RENDER:
    "在 Tavily 兼容的提取与爬取功能中，用本机浏览器读需要 JavaScript 的网页。需要自行安装。",
  YUNSHU_WEB_RESEARCH_BUDGET: "打开结果网页的总时间上限（秒），最多 4。",
  YUNSHU_WEB_RESEARCH_PAGES: "最多打开几个结果网页，上限 6。",
  YUNSHU_WEB_RESEARCH_MODEL:
    "挑选摘录用的已加载本机向量模型。没有的话用关键词匹配。",
  YUNSHU_TELEMETRY:
    "采样 GPU、功耗与温度供控制台图表使用。`on` 可能让后续回复略慢。",
  YUNSHU_TELEMETRY_INTERVAL_S: "采样间隔秒数。",
  YUNSHU_SERVE_LOG_RETENTION_DAYS:
    "历史 API 返回几天内的请求记录。0 表示所有还存着的。",
  YUNSHU_CONSOLE: "`yunshu serve` 一并启动网页控制台。只想运行服务器就关掉。",
  YUNSHU_CONSOLE_HTTPS_PORT:
    "控制台的 HTTPS 端口，其他设备要用麦克风和摄像头需要它。未设置时，开放给其他设备会用下一个端口。0 表示停用。",
  YUNSHU_CONSOLE_PORT: "网页控制台的端口。8100 被占用时更改。",
  YUNSHU_HOST:
    "服务器监听的地址。`127.0.0.1` 只有这台 Mac 能连。`0.0.0.0` 让局域网也能连，请先设置令牌或 API 密钥。",
  YUNSHU_CONSOLE_HOST:
    "控制台监听的地址。未设置时跟随服务器，单独运行时是 `127.0.0.1`。`0.0.0.0` 开放给局域网。",
  YUNSHU_CONSOLE_ENGINE:
    "控制台显示哪个服务器。未设置是启动它的那个，否则 `http://127.0.0.1:8000`。`auto` 跟随本机正在运行的服务器。",
  YUNSHU_HOME:
    "存放 API 密钥、对话、文件与日志的文件夹。只能用环境变量设置。第二个服务器用自己的文件夹，就不会动到第一个。",
  YUNSHU_OPEN_LAN_TOOLS:
    "只在没有任何令牌或 API 密钥时起作用。开启后，其他电脑也能使用付费网页搜索、代码执行和 MCP 服务器。",
  YUNSHU_BEHIND_PROXY:
    "服务器前面有反向代理或隧道时开启。之后即使从本机操作，管理功能也需要管理令牌或密钥。",
  YUNSHU_AGENT_FROM_LAN:
    "让其他电脑用管理令牌或密钥操作控制台的编程代理。代理会在这台 Mac 上改文件、执行命令，非必要请关闭。",
  YUNSHU_AGENT_ROOTS:
    "控制台的编程代理可以在哪些文件夹启动（逗号分隔）。这只是起点，不是限制范围，代理仍能读其他文件。",
  YUNSHU_CONSOLE_ENGINE_TOKEN:
    "控制台读取有保护的服务器时用的令牌。未设置时改用 `YUNSHU_AUTH_TOKEN` 或 `yunshu service install` 保存的那个。",
  YUNSHU_CONSOLE_DISCOVER_PORTS:
    "`auto` 模式去哪里找服务器：`all` 表示所有开放端口，或指定如 `8000,18990-18999`。",
  YUNSHU_CONSOLE_DISCOVER_S: "查找服务器的间隔秒数。",
  YUNSHU_CONSOLE_PAUSE_FILE:
    "让控制台暂停向服务器查询的文件，测速时使用。平时不用设置。",
  YUNSHU_CONSOLE_POLL_S: "控制台读取服务器的间隔秒数。",
  YUNSHU_CONSOLE_DRAIN_TIMEOUT:
    "控制台停止时让进行中的流多久完成（秒）。0 表示立即中断。",
  YUNSHU_CONSOLE_HISTORY:
    "把图表与请求列表存到磁盘，不含提示词和回复。只想看实时画面就关掉。",
  YUNSHU_CONSOLE_RETENTION_DAYS: "控制台保留历史记录与请求列表几天。",
  YUNSHU_CONSOLE_DB_MAX_MB:
    "控制台历史文件的大小上限（MiB），超出时先删最旧的。",
  YUNSHU_CONSOLE_DB:
    "控制台历史记录的位置。未设置是 `~/.yunshu/console-history.sqlite`。",
  YUNSHU_VERIFY_RESULTS:
    "开发用：`yunshu-verify` 结果的文件夹，显示在控制台的 QA 页面。",
  YUNSHU_VERIFY_GOLDEN: "开发用：质量检查比对用的参考输出文件夹。",
  YUNSHU_ANE_FFN_SPLIT:
    "让 Neural Engine 分担 Qwen3.5 系列读提示词的部分工作。`splash` 让第一个字更快出现，但更耗内存，结果会略有不同。模型的通道数要是 2560-channel 的整数倍。",
  YUNSHU_ANE_FFN_SHARE:
    "开启 Neural Engine 分工时，指定它分担的比例（0 到 1）。未设置由 Yunshu 在你的 Mac 上测量。",
  YUNSHU_ANE_FFN_MIN_ROWS:
    "指定了比例时，提示词处理量达到多少才分工（512 到 2048）。未设置是 512。",
  YUNSHU_ANE_FFN_CACHE:
    "Neural Engine 分工的编译程序与测量值存放文件夹。未设置是 `~/.yunshu/ane_cache/ffn`。",
  YUNSHU_ANE_FFN_TRACE: "记录 Neural Engine 分工的耗时，排查问题用。",
  YUNSHU_BF16_ACTIVATIONS:
    "让以 32 位存储归一化权重的模型改用 16 位计算。回复更快，但和原版略有差异。只影响像转换版 Fish 这类模型。",
  YUNSHU_YARN_FACTOR:
    "让 Qwen3.5 系列模型能读比原本上限更长的提示词。1 是原本的上限，4 是四倍。短对话质量可能略降，确实需要长度再调。",
  YUNSHU_RESPONSES_STORE_MAX_BYTES:
    "Responses API 保存的回复可用多少内存，续接对话时要用。超出时先丢最旧的，被丢掉的就无法续接。0 表示不限。",
  YUNSHU_VIDEO_FPS: "传给能看视频的模型时每秒取几帧。0 用模型自己的频率。",
  YUNSHU_VIDEO_MAX_FRAMES:
    "单个视频最多取几帧。帧数越多提示词越长。0 用模型的上限。",
  YUNSHU_VIDEO_DECODE_MB: "单个视频帧最多占用的内存（MiB），超出就少取几帧。",
  YUNSHU_MLX_MAX_OPS_PER_BUFFER:
    "几个 GPU 运算凑成一批提交。未设置按模型决定，一般不需要改。",
  YUNSHU_MLX_INT8_QMM:
    "部分 Mac 上读提示词的另一种算法，会降低准确度。`off` 保持准确，`on` 启用，`auto` 按 MLX 库决定。",
  YUNSHU_MLX_MAX_MB_PER_BUFFER:
    "凑到多少数据（MB）就提交给 GPU。一般不需要改。",
  YUNSHU_ESTREAM_PRUNE_MODE:
    "模型要用到被丢掉的专家时怎么办。`mask` 改选次优的，`alias` 用最相似的，`skip` 直接略过。只在开启裁剪时有作用。",
  YUNSHU_ESTREAM_PRUNE_CRITERION:
    "裁剪时怎么决定保留哪些专家。`frequency` 保留最常用的。`reap` 和 `contribution` 会考虑影响大小，需要另外测量的数据。",
  YUNSHU_SERVER_TOOL_DEADLINE:
    "单次工具调用（搜索、抓网页、MCP、代码）的总时间上限（秒）。超时后模型收到错误并继续。",
  YUNSHU_QSA_SCORE_BUDGET_MB:
    "上一项挑选步骤的暂存内存（MiB）。调低省内存但稍慢。0 用默认值。",
  YUNSHU_AUX_PLACEMENT:
    "向量、OCR 等辅助引擎在哪里运行，写成 `rerank=ane,ocr=ane`。移出 GPU 就不会抢聊天模型的资源，`ane` 的结果略有不同。未设置全部用 GPU。",
  YUNSHU_AUX_SLICE_MS:
    "把向量、语音、生图任务切成这么长的小段（毫秒），聊天回复才不会停住。0 表示每次一口气做完。",
};
export default settingdesc;
