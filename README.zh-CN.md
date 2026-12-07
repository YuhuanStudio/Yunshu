<div align="center">

# Yunshu

**为 Apple Silicon 打造的家用 AI 工作台。**

Mac 上的一个本地进程，通过 MLX 在设备端运行：对话与视觉模型、语音、embeddings 与图像，
经由 OpenAI、Anthropic、Gemini、Ollama、MCP 与 Realtime API 提供，另有本地网页 console。
为低延迟而设计：首字快、推测解码，并重用已经算过的前缀。每个请求都走同一条服务路径，即 round driver，
所以并发请求共用一个 decode 批次，而不是排队。**Qwen3.8-27B**、**Qwen3.8-Flash-Next** 与官方 **Qwen4-35B-A3B** 是第一梯队的调校模型；
优先在 128 GB 的 M5 Max 上开发与测量。

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![CI](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml)

[English](README.md) · **简体中文** · [繁體中文](README.zh-TW.md)

</div>

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/zh-CN/overview-dark.webp">
  <img src="docs/images/console/zh-CN/overview-light.webp" alt="Yunshu console 总览：实时请求阶段、tok/s、前缀缓存命中">
</picture>


## 亮点

- **一条服务路径。** 每个模型，无论视觉或纯文本，都是 round driver 上的一组 row：每个请求在自己的缓存上 prefill，
  再加入共用的 decode 批次，带有逐 row 采样、前缀缓存、推测解码与媒体输入。各家族的代码放在声明式的架构包里，由共用的 block 组成，
  [ARCHITECTURES](docs/ARCHITECTURES.md) 即由这些声明生成。[Round driver 说明](docs/guides/ROUND_DRIVER.md)。
- **Qwen4-35B-A3B，一等公民。** 官方 `qwen4_moe` checkpoint 第一天就能服务，包含 1M token 的对话；
  [0.1.8 变更记录](CHANGELOG.md)在同一台机器上与 oMLX、Splash 比较，并列出云枢仍落后的项目。
- **推测解码由用户选择。** MTP 头、DFlash2 草稿模型或关闭（`YUNSHU_DRAFT`）；`yunshu tune spec` 在你的模型与 prompt 上测量，
  并可保存最快的一种。并发的 row 也会起草。在不增加成本的地方，验证 kernel 保持行不变。
- **质量闸门，而非逐位相同。** `yunshu-verify quality` 通过，变更才会发布：以 fp32 参考计算逐 token 的 KLD、regret 与 top-1，
  在每条服务路径上与基线配对比较。有损选项（KV 精度、权重量化）都是明确的设置，默认无损。[验证](docs/guides/VERIFICATION.md)。
- **混合与窗口模型的前缀缓存。** 为 attention + GatedDeltaNet 模型，以及窗口／压缩缓存（Gemma 4、DeepSeek-V4）保存精确 checkpoint，
  放在 RAM 与 SSD，重开后仍在；可再加存储层。后续轮次从上一条回复的缓存接续。
- **快速路径上的完整 API。** 工具调用、JSON schema、停止序列、logprobs、推理、取消，涵盖 OpenAI Chat /
  Responses、Anthropic Messages、Gemini 与 Ollama；MCP 与 Realtime 在同一个服务器上。
- **内存有账可查。** 主机没有余量容纳请求的 KV 与 prefill 工作区时，请求会等待；放不下的模型或 prompt 会带着原因被拒绝，而不是换页到 swap。
  MoE expert 流式加载把大模型的一部分留在 SSD 上。
- **类型化决策**：`/v1/decisions` 用决策 checkpoint 一次前向传递回答是非、选择与分级问题，
  附校准过的概率，不生成文本。
- **原生支持编程 agent**：Claude Code、Codex、opencode 通过各自的 API 运作，含服务器端网页
  搜索／抓取与 MCP。
- **本地且私密**：不发送使用统计；诊断数据不含 prompt。
- **完整的 console**：本地网页 console，有实时请求阶段（排队、含缓存命中区段的 prefill、decode）、请求历史、
  日志、模型（每个已加载的模型一张卡片）、缓存、推理测试、含每把密钥配额的 API 密钥、设置（含 CORS 编辑器）、验证（`#/qa`）页与主机功耗／时钟／温度，
  另有浮动的状态岛。[Console 说明](docs/CONSOLE.md)。
- **带引用的网页搜索**、**evals 与已存储的 completions**、**主机遥测**与**多把 API 密钥**：见
  [网页搜索](docs/guides/WEB_SEARCH.md)、[evals](docs/guides/EVALS.md)、[遥测](docs/guides/TELEMETRY.md)与
  [密钥](docs/guides/AUTH_AND_KEYS.md)说明。
- **MoE expert 流式加载**：把 MoE 模型的一部分 routed experts 留在磁盘上，需要时再读入，以速度换取常驻内存（零配置的常驻策略）。[说明](docs/guides/EXPERT_STREAMING.md)。

## 能力总览

Yunshu 提供的所有能力，分组列出。每一行链接到有示例与限制的说明；部分支持或实验中的项目都会标明。同一份清单也以机器可读形式放在 [`docs/feature_index.json`](docs/feature_index.json)。

**推理**

| 能力 | 内容 |
|---|---|
| [推测解码](docs/guides/INFERENCE.md) | DFlash2、MTP 与 prompt-copy 草稿，搭配 row-invariant 的验证 kernel；草稿方式由用户设置（`YUNSHU_DRAFT`、`yunshu tune spec`）；贪婪输出在发版验证 cell 上与关闭推测时相同 |
| [文字模型推测](docs/guides/INFERENCE.md) | n-gram / suffix 草稿，用于 mlx-lm 模型与 round driver 的通用层，逐请求（`spec_decode`）或默认（`YUNSHU_NGRAM_DEFAULT`）启用；Gemma 4 assistant 与 draft LM 草稿需明确开启（`YUNSHU_GEMMA4_ASSISTANT`、`YUNSHU_DRAFT_MODEL`） |
| [通用层推测](docs/guides/ROUND_DRIVER.md) | 通用层解码窗口的行不变 kernel（`hc_rows`、`window_rows`、`window_ssm`）：窗口的 logits 在已测模型上与单 token 解码逐位相同（DeepSeek-V4-Flash 代码、Gemma 4 E2B、Qwen2.5-7B，以及小型随机权重 Nemotron-H 类模型）；GLM-5.3 MTP 头与 DeepSeek-V4 DSpark 头需 `YUNSHU_GENERIC_HEAD` 明确开启（实验性） |
| [前缀缓存（APC）](docs/guides/KV_CACHE_MATRIX.md) | 混合模型的精确 checkpoint，位于 RAM、SSD 与可选存储层；图片与音频键 |
| [结构化输出](docs/guides/INFERENCE.md) | JSON schema、regex、选项与文法在解码时强制，含工具参数 |
| [有损内存选项](docs/guides/INFERENCE.md) | KV 精度（`YUNSHU_KV_PRECISION`：int8 适用各层，auto / q2 / q3 / q4 适用文字 checkpoint）、压缩 WARM 层与载入时量化；默认关闭 |
| [大型 MoE 加载（部分）](docs/guides/INFERENCE.md) | 社区 DeepSeek-V4-Flash 权重包的位数与 group size 由张量形状推得；加载前有容纳检查 |
| [MoE 专家流式加载（实验性）](docs/guides/EXPERT_STREAMING.md) | 每个 MoE 层只常驻部分路由专家，其余按需从 checkpoint 读取；可选的有损冷专家裁剪，默认关闭 |
| [YaRN 长上下文](docs/guides/YARN.md) | `YUNSHU_YARN_FACTOR` 在加载时扩展 Qwen3.5 系列 checkpoint 的 rope 范围；质量选项，默认关闭 |
| [内存准入](docs/guides/ROUND_DRIVER.md) | 主机没有余量容纳请求的 KV 与 prefill 工作区时，请求在队列等待；压力下前缀缓存退到 SSD；每个请求报告被挡的原因；空闲时每个引擎归还只为下一个请求保留的内存（`GET /v1/yunshu/memory` 的 `idle`）；非 LLM 请求在运行中作业后面被挡 120 秒会以 `503 memory_busy` 加 `Retry-After` 拒绝，判定次数计入 `admission` |
| [Neural Engine FFN 分担（实验、有损）](docs/guides/ANE_FFN_SPLIT.md) | 可选：27B prefill 时，把每层稠密 FFN 的 W8A8 一部分交给 Apple Neural Engine 与 GPU 并行（Splash 方案）；测量见该说明 |
| [Round driver](docs/guides/ROUND_DRIVER.md) | 每个 mlx-vlm 模型都由这里服务；Qwen3.5 系列（稠密与 MoE）与 Qwen3.8-Flash-Next 的多行推测解码：并行请求也会做草稿（MTP 链、DFlash2 树；复制链仅限稠密与 MoE Qwen3.5，Flash-Next 没有复制草稿器；MoE 在真实 checkpoint 上的一致性尚未实测），推测开启与关闭输出相同 |
| [模型家族上线](docs/guides/MODEL_BRINGUP.md) | 在 round driver 与 arch 包上加入新家族的步骤：别名、manifest、缓存、工具格式、草稿器、内存与验收清单 |
| [模型支持](docs/guides/MODEL_SUPPORT.md) | 各系列哪些是调校、通用与已验证；没有引擎能服务的 checkpoint（扩散语言模型、平面布局的图像 checkpoint）在加载时就被拒绝并说明原因 |
| [后续轮次](docs/guides/INFERENCE.md) | 后续轮次从上一条回复的 decode 缓存接续（`YUNSHU_NEXT_TURN_PREFILL=decode`，默认；数值可能与冷重新预填不同）；`exact` 为逐位元相同的重新预填；`stride` 把回复预填成 APC checkpoint |
| [多行推测](docs/guides/ROUND_DRIVER.md) | 每个请求都是 round driver 的一个 row；Qwen3.5 系列与 Flash-Next 的并发 row 也会一起起草（MTP 链、共享验证预算的 DFlash2 草稿） |
| [孤儿请求接手](docs/guides/INFERENCE.md) | 客户端超时断开的生成会保留 120 秒；相同的重发请求（流式或非流式）直接接手，不重算 |

**API**

| 能力 | 内容 |
|---|---|
| [OpenAI API](docs/guides/API_SURFACE.md) | Chat、Completions、Responses（HTTP 与 WebSocket）、Embeddings、Models、Files、Batches、Conversations |
| [Anthropic API](docs/guides/API_SURFACE.md) | Messages、count_tokens、batches、thinking、工具、cache_control、文档与引用 |
| [Ollama API](docs/guides/API_SURFACE.md) | /api/chat、/api/generate 与原生模型管理（pull、copy、delete、show） |
| [Gemini API](docs/guides/GEMINI_OLLAMA.md) | generateContent、streamGenerateContent（SSE）、countTokens、models；可用 `google-genai` SDK |
| [Responses 扩展](docs/guides/API_SURFACE.md) | 客户端执行的 computer 工具、conversations、压缩、previous_response_id（内存内存储由 `YUNSHU_RESPONSES_STORE_MAX_BYTES` 设上限） |
| [已存储的 chat completions](docs/guides/API_SURFACE.md) | store: true 后可列出、获取、更新、删除并列出消息 |
| [Evals](docs/guides/EVALS.md) | OpenAI Evals API，含字符串比对、相似度与本机模型评分器 |
| [类型化决策](docs/guides/DECISIONS.md) | 一次前向传递给出是非、选择与分数答案及概率，不生成文本 |
| [Batches、Files 与 tokenizer](docs/guides/API_SURFACE.md) | OpenAI 与 Anthropic batches、Files API、tokenize / detokenize / apply-template / props |
| [传输方式](docs/guides/TRANSPORTS.md) | SSE、WebSocket 流、Unix socket、HTTP/2、可选 WebRTC |
| [Yunshu 扩展](docs/guides/API_EXTENSIONS.md) | 请求 id、实时阶段、prefill 进度、取消、期限、x_yunshu 统计、warmup、内存单位 |
| [Prompt caching API](docs/guides/PROMPT_CACHING_APIS.md) | 三种方言的 cache_control 与缓存 token 计数 |

**Agent 与工具**

| 能力 | 内容 |
|---|---|
| [编程 agent](docs/guides/AGENT_COMPAT.md) | Claude Code、Codex、opencode 通过各自的 API 运作；`yunshu launch` |
| [网页搜索与抓取](docs/guides/WEB_SEARCH.md) | 服务器端 web_search / web_fetch 与引用；DuckDuckGo、Wikipedia、SearXNG、Tavily、Serper、Perplexity |
| [代码执行](docs/guides/CODE_EXECUTION.md) | Anthropic code_execution（bash、文本编辑器、Python REPL、程序化工具调用）、OpenAI code_interpreter、shell 与 /v1/containers 在本机的 sandbox-runtime 内执行；需手动开启，默认无网络 |
| [Tavily 兼容 API](docs/guides/TAVILY.md) | search、extract、crawl、map、research 与 MCP，含 provider 健康退避 |
| [MCP](docs/guides/MCP.md) | 原生 MCP 端点，以及请求中指定的远端 MCP server |
| [客户端设置](docs/guides/CLIENTS.md) | curl、OpenAI 与 Anthropic SDK、Open WebUI |
| [经验证的辅助请求调度](docs/guides/AUXILIARY_SCHEDULING.md) | 已捕获的 opencode 标题请求让位给交互轮次；未知请求维持一般优先级 |

**多模态**

| 能力 | 内容 |
|---|---|
| [图片、音频与视频输入](docs/guides/MULTIMODAL.md) | mlx-vlm 模型在 Chat、Responses、Messages 接受媒体；媒体进入缓存键 |
| [语音对语音（部分）](docs/guides/MULTIMODAL.md) | Qwen3-Omni 原生语音；图片与音频 APC 有配对验证，图片加音频混合重用尚未验证 |
| [Realtime 语音](docs/guides/MULTIMODAL.md) | WebSocket 与可选 WebRTC、服务器 VAD、打断、短期 client secret、本机声音 |
| [语音转文字与文字转语音](docs/guides/MULTIMODAL.md) | transcriptions、translations、speech 与 voices |
| [OCR 与图像生成](docs/guides/MULTIMODAL.md) | GLM-OCR 文字提取，跑在 VLM round driver 上；图像 generations、edits、variations |
| [Embeddings、rerank、score、classify](docs/guides/MULTIMODAL.md) | 文字与多模态 embeddings、cross-encoder rerank、训练过的分类头 |

**运维与 console**

| 能力 | 内容 |
|---|---|
| [加速冷启动准备](docs/guides/MODEL_SUPPORT.md) | `yunshu prepare <model>` 一次性重新排列 Flash-Next 的 n-gram 表（约 32 GB、数分钟、无损；先检查磁盘空间、可续跑，`--remove` 可撤销）；之后服务器自动使用（测量数字见[变更记录](CHANGELOG.md)）。console 的模型页也能执行同一任务 |
| [网页 console](docs/CONSOLE.md) | 实时请求阶段、历史、日志、模型、下载、缓存、测试、密钥、设置、状态岛 |
| [Console 进程](docs/CONSOLE.md) | console 与引擎分开运行（端口 8100）：引擎离线时仍可用、历史与请求记录、离线缺口 |
| [Console 自动跟随引擎](docs/CONSOLE.md) | `yunshu console --engine auto` 在本机端口找出 Yunshu 引擎并跟随最新启动者；可在状态岛固定一个；历史把每次引擎启动分成独立会话 |
| [API 密钥与配额](docs/guides/AUTH_AND_KEYS.md) | 多把密钥，含权限、到期、每钥用量与每日配额 |
| [设置写入与 CORS 编辑](docs/guides/AUTH_AND_KEYS.md) | 从 console 或 API 写入引擎设置（需重启者会提示）并编辑 CORS |
| [主机遥测](docs/guides/TELEMETRY.md) | 功耗、GPU 时钟、温度、散热与内存压力、每请求能耗估计、Prometheus |
| [命令行](docs/guides/CLI.md) | setup、doctor、models list/pull/rm/show、top、service、补全与推理命令 |
| [质量闸门](docs/guides/VERIFICATION.md) | `yunshu-verify quality <model> --base REF --cand REF`：以 fp32 参考比较逐 token 的 KLD、regret 与 top-1，与基准配对，涵盖 prefill、decode、并发行、spec 窗口、分段 prefill、APC 还原与长上下文；PASS / FAIL / INCONCLUSIVE |
| [Console 验证页](docs/CONSOLE.md) | `#/qa`：近期验证运行、未通过的格子与原因、各类别覆盖，从结果库只读显示 |
| [推测模式调校](docs/guides/CLI.md) | `yunshu tune spec <model>` 测量关闭推测、MTP head 与 DFlash2 草稿在单行与多行下的速度；`--write` 把最快者存为 `YUNSHU_DRAFT` |
| [登录服务](docs/guides/SERVICE.md) | launchd agent、重启与日志 |
| [设置](docs/CONFIGURATION.md) | 单一设置登记表：环境变量、TOML 文件或 `--set` |
| [安全](docs/guides/AUTH_AND_KEYS.md) | 验证 token、CORS 凭证规则、转址时移除标头、机密遮蔽、SSRF 防护 |
| [首次运行与故障排查](docs/guides/FIRST_RUN.md) | 安装、选择模型、就绪检查与修复 |
| [性能基准与准确度](docs/BENCHMARKS.md) | 每个数字的来源、复现方式与准确度检查 |
| [模型生命周期控制](docs/CONSOLE.md) | 需验证的加载／下载取消、本地与 Hugging Face 快照注册、卸载影响提示 |


## 快速开始

模型选择、外接存储、就绪检查与升级请参阅[首次使用指南](docs/guides/FIRST_RUN.md)。

需要 Apple Silicon、macOS 14 以上（M5 级 Mac 需要 macOS 26.2 以上才能使用 NAX 矩阵单元 kernel；较旧的 macOS 上 Yunshu 不用它们，启动时记录 `NAX disabled: macOS 26.2+ required`）、Python 3.13 以上与 [uv](https://docs.astral.sh/uv/)。

```bash runnable
uv tool install --python 3.13 "yunshu[vision]"      # or: brew install yuhuanstudio/tap/yunshu
yunshu doctor                                   # checks this Mac and says how to fix problems
yunshu pull mlx-community/Qwen3.5-9B-MLX-4bit
yunshu serve -m mlx-community/Qwen3.5-9B-MLX-4bit
```

以上安装的是最新稳定版。`main` 之间的推送可能会在 PyPI 发布预发布版 `X.Y.Z.devN`；加上 `--prerelease allow`（`pip install --pre`）即可安装。

服务器在 `http://127.0.0.1:8000`。任何 OpenAI 或 Anthropic 客户端都能直接使用：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")  # any key works
r = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Explain MLX in one sentence."}],
)
print(r.choices[0].message.content)
```

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:8000", api_key="local")
msg = client.messages.create(
    model="local", max_tokens=512,
    messages=[{"role": "user", "content": "Explain MLX in one sentence."}],
)
print(msg.content[0].text)
```

模型放在 `~/.yunshu/models`（`yunshu config set models_dir PATH` 指定后续下载目录，不移动现有权重）；`serve -m org/name`
也会找 Hugging Face 缓存，只有需要时才下载。`yunshu service install -m <model>` 让服务器在登录时启动。

### 本地 console

本地网页 console 显示引擎正在做什么并可管理它，支持英文、繁体中文与简体中文。它是独立的轻量进程
（`yunshu console`，不加载 MLX），由 `yunshu serve` 在引擎旁边启动，默认端口 8100：提供 console 与文档、
在同一个来源转发引擎 API、并记录历史，所以引擎重启或崩溃时仍可使用、仍持续记录。它内置于 `yunshu` 包
（pip、uv tool、Homebrew 安装均有），无需另外编译：

```bash runnable
yunshu serve -m <model>
open http://127.0.0.1:8100/console/
yunshu console --engine http://mac-studio.local:8000
```

- **总览**：实时请求阶段、prefill 与 decode tok/s、prefill 条内的前缀缓存命中区段、首 token 延迟、Metal 内存、
  主机功耗、时钟与温度。
- **请求**与**日志**：延迟分布（冷／暖）、推测接受率、请求历史、取消；已遮蔽凭证的实时日志，可搜索与下载。
- **诊断**：资源读数、健康检查、Realtime 连接测试与支持包。
- **模型**、**下载**、**缓存**：加载、卸载、预热与容纳检查；从 Hugging Face 下载并显示进度；查看或清除
  RAM／WARM／SSD 前缀缓存层。
- **推理测试**与 **API 接入**：流式对话（含推理）、比较、查看代码；Claude Code、Codex、opencode、SDK 与 curl 的可粘贴设置。
- **密钥**与**设置**：含配额与用量的 API 密钥、所有引擎设置（需重启者会提示）与 CORS 编辑器。
- **比引擎活得久的历史**：console 进程每秒读取一次引擎（一小时内 1 秒分辨率、一天 10 秒、30 天 1 分钟）并保存请求记录
  （只有元数据），打开时图表与请求列表自动回补、引擎离线时段显示为缺口，不必有浏览器开着。引擎离线时，console 会明确
  说明、保留文档、设置与最后的数据，并自动重新连接。
- 浮动的**状态岛**跟着你切换页面，布局也适用于手机。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/zh-CN/requests-dark.webp">
  <img src="docs/images/console/zh-CN/requests-light.webp" alt="Requests and latency distribution">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/zh-CN/playground-dark.webp">
  <img src="docs/images/console/zh-CN/playground-light.webp" alt="Playground streaming a reply">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/zh-CN/keys-dark.webp">
  <img src="docs/images/console/zh-CN/keys-light.webp" alt="API keys with quotas and usage">
</picture>

<img src="docs/images/console/zh-CN/mobile-overview-dark.webp" alt="Console on a phone" width="260">

含截图的逐页导览：[Console 说明](docs/CONSOLE.md)。

### Qwen3.8-27B

```bash runnable
yunshu pull Jundot/Qwen3.8-27B-oQ4e-mtp
yunshu pull incoai/Qwen3.8-27B-DFlash2          # optional drafter, picked up automatically
yunshu serve -m Jundot/Qwen3.8-27B-oQ4e-mtp
```

装好草稿模型后，启动日志会显示 `Speculative decoding: dflash`；没装时由模型自带的 MTP 头产生草稿。
`yunshu doctor -m <model>` 会回报选用的路径，以及这台 Mac 的内存是否放得下。

### Qwen4-35B-A3B (official release)

```bash runnable
yunshu pull mlx-community/Qwen4-35B-A3B-oQ4e-mtp      # 35 GB on disk
yunshu serve -m mlx-community/Qwen4-35B-A3B-oQ4e-mtp
```

官方 Qwen4 发行版（`qwen4_moe`）就是 Flash-Next 架构，使用同一个 layer、kernel、MTP 推测解码与精确前缀缓存。
它的 tokenizer 与聊天协议在上游是远程代码；云枢直接用 checkpoint 内的 `tiktoken.model` 建出 tokenizer，并自行渲染官方的 Python 聊天协议，
所以不需要 `--trust-remote-code`。支持图片输入；DFlash2 草稿模型与稠密 `qwen4` 变体尚未支持。

### Qwen3.8-Flash-Next

```bash runnable
yunshu pull Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp      # 77 GB on disk; needs a large-memory Mac
yunshu serve -m Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp
yunshu prepare Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp   # optional one-time repack for faster cold starts
```

`yunshu doctor -m <model>` 会回报这台 Mac 是否放得下。大小与内存配置见[模型支持](docs/guides/MODEL_SUPPORT.md)。

### 从原代码运行

```bash runnable
git clone https://github.com/YuhuanStudio/Yunshu.git && cd Yunshu
uv sync --extra vision
uv run yunshu serve -m <model>
```

要开发 console 本身，在 `frontend/` 运行 `pnpm install && pnpm dev`（见 [console 说明](docs/CONSOLE.md#developing-the-console)）。

## 运作方式

```
 OpenAI / Anthropic / Ollama clients ──► FastAPI gateway (one process)
                                           │  request validation, tool/reasoning parsing,
                                           │  server-side tools (web search / fetch / MCP)
                                           ▼
                                  engine (one MLX thread)
          ┌────────────────────────────────┴───────────────────────────────┐
   VLM round driver (every mlx-vlm model)                 round driver (mlx-lm text models)
   packed rows, per-row sampling                          packed rows or generic layer
   speculation: DFlash2 / MTP (Qwen3.5 family, Flash-Next)
   prefix cache: RAM ─► SSD ─► optional storage tiers
```

所有 GPU 工作都在同一条 MLX 线程上，请求之间不会互抢 GPU。每个回应在自己的生成结束时就回传。

**Round driver。** 每个请求都是一个 row。row 先在自己的单行缓存上 prefill，再加入 decode 批次（共用的 slot buffer）；
一个 step 就是一次单一种类的前向，要么是对所有解码中 row 的窗口做一次 decode step，要么是对等待中 prompt 的分块做一次 prefill step，
当有 row 在解码且有 prompt 在等待时，两者交替进行。其下有四种模型层：packed Qwen3.5 层、packed Flash-Next（Qwen4）层、稠密文本层，
以及对每个解码中的 row 各调用一次模型自己上游前向的通用层，所以请求的输出不受邻近请求影响。
`python/yunshu_engine/arch/` 下的每个架构包都以数据声明自己的功能、别名与草稿器；与其他家族共用的部分（attention、MLP、GatedDeltaNet、KV、头）
则是 `python/yunshu_engine/blocks/` 里的 block。详情：[Round driver](docs/guides/ROUND_DRIVER.md)、[Architectures](docs/ARCHITECTURES.md)。

**质量闸门。** 自 0.1.8 起，变更在 `yunshu-verify quality` 为 PASS 时发布（以 fp32 参考计算逐 token 的 KLD、regret 与 top-1，
与基线做区块 bootstrap 配对比较，并对照基线的仅算术变体所构成的包络判定），而不是看输出是否逐位相同。行不变 kernel 在不增加成本的地方保留。
[验证](docs/guides/VERIFICATION.md)。

### 推测解码

Qwen3.5 家族与 Flash-Next 的每个请求都是 round driver 的一个 row，row 可以单独或与其他请求一起起草：

- **DFlash2**：独立的区块草稿模型，每轮提出多个 token；装了相符的草稿模型就自动使用。
- **MTP**：checkpoint 自带的多 token 预测头；没有草稿模型时的后备。
- **Prompt-copy 草稿**：当输出开始重复 prompt 里的文本（改代码、引用工具结果、多轮 agent），
  草稿会提出那段文本的后续，并在同一次验证中检查（`YUNSHU_SPEC_COPY_ROWS`，设 `0` 关闭）。同一个共用模块服务每种层：Qwen3.5 的 MTP／DFlash 行、Flash-Next 的 MTP／DFlash 行（复制片段最多 7 个 token），以及稠密层与通用层在开启推测时的 n-gram 行。

packed 层上的 decode 与验证矩阵乘法使用**行不变 kernel**：一个 token 的算术不取决于哪些其他 row 共用这个 step，
所以在发布验证的各格中，开启推测解码时的贪婪输出与关闭时一致。发布闸门是上述质量闸门。用 `YUNSHU_DRAFT` 选择草稿
（`mtp`、`off` 或草稿模型路径）；`yunshu tune spec <model>` 在你的硬件上测量各选项，`--write` 保存最快的一种。

### 前缀缓存（APC）

Qwen3.5 家族混合了 attention 层与递归的 GatedDeltaNet 层。递归状态不能像 KV 缓存那样切回较早的
token，所以一般的前缀缓存无法使用。Yunshu 在前缀边界保存**精确的 checkpoint**（KV 加递归状态），
以文本 token 及图片像素／音频特征为键，所以缓存命中的结果和冷预填完全相同。

| 层 | 位置 | 默认 |
|---|---|---|
| HOT | RAM 中可直接使用的数组 | 打开，依可用内存决定大小（`YUNSHU_APC_MEMORY_GB`） |
| WARM | RAM 中压缩存放（无损 zstd，或有损 int8 / int4） | 关闭（`YUNSHU_APC_WARM`） |
| SSD | `~/.yunshu/cache/apc`，一个全域磁盘预算并保留剩余空间，重开后仍在（每个 checkpoint 存入时即写入，`YUNSHU_APC_PERSIST=store`，默认） | 打开（`YUNSHU_APC_DISK`、`_DIR`、`_GB`） |
| 存储层 | 外置 SSD、HDD、NAS（`YUNSHU_APC_DISK_TIERS`） | 关闭；会量测每个磁盘的速度，只有还原比重算快时才使用 |

重复或修改过的长 prompt、多轮对话与 agent 循环，会从最近的 checkpoint 还原，不必重新预填。后续轮次会重用它所接续的那条回复的 decode 缓存（`YUNSHU_NEXT_TURN_PREFILL`，默认 `decode`）。
对话变长时，同一段对话较旧的 checkpoint 会被取代，不会越堆越多。`yunshu cache status` 与
`yunshu cache gc` 可查看与清理 SSD 缓存。SSD 命中会通过 MLX 原生的 safetensors 读取器还原
。在通过验证的 27B / M5 Max 路径上，预填默认为 split-invariant：
checkpoint 位于绝对 64-token 边界，所以缓存命中或下一轮预填过的前缀，产生的 token 与冷预填相同
（[详情](docs/guides/INFERENCE.md#split-invariant-prefill-and-idle-keep-warm)）。内存吃紧的主机：设置
`YUNSHU_APC_MEMORY_GB=4` 与 `YUNSHU_PREFILL_BUFFER_CACHE_GB=1`（27B 峰值 37.2 -> 31.5 GiB，release gate 2026-10-08）；128 GB 主机保持默认值。
引擎不会把工作放进 swap：没有内存余裕的请求在队列中等待（原因在 `x_yunshu`），压力下 APC RAM 会释放，放不下的模型在加载时就被拒绝（[详情](frontend/docs/internals/memory.mdx)）。

### 结构化输出

JSON schema、JSON object、regex 与 grammar 约束在解码时强制执行（默认使用 llguidance），也包括
工具调用的参数。不支持的 schema 写法会明确回错，而不是默默忽略。

## API 兼容性

| API | 路由 |
|---|---|
| OpenAI | `/v1/chat/completions`、`/v1/completions`、`/v1/responses`（HTTP 与 WebSocket）、`/v1/embeddings`、`/v1/models`、`/v1/audio/*`、`/v1/images/*`、`/v1/realtime`、`/v1/files`、`/v1/batches` |
| Anthropic | `/v1/messages`（thinking、tools、`cache_control`、服务器工具 `web_search` / `web_fetch`、`mcp_servers`）、`/v1/messages/count_tokens`、`/v1/messages/batches`、Files |
| Ollama | `/api/chat`、`/api/generate` 与模型相关路由 |
| Gemini | `/v1beta/models/{model}:generateContent`、`:streamGenerateContent`、`:countTokens`、`/v1beta/models` |
| MCP | `/v1/mcp`（服务器），以及请求中指定的远程 MCP 服务器 |
| Yunshu 扩展 | 请求实时阶段（`/v1/requests`）、以请求 id 取消、预热、截止时间、队列标头、流式输出中的预填进度、`/v1/yunshu/status` |

Chat 支持的参数：`tools` / `tool_choice` / `parallel_tool_calls`、`response_format`（`json_object`、
strict `json_schema`）、`stop`、`logprobs` / `top_logprobs`（流式输出也有）、`n`、`seed`、penalty、
`logit_bias`、`reasoning_effort`（推理内容单独返回）、含 usage 的流式输出，以及 `usage` 中的缓存 token 数。
错误使用各 API 自己的格式。扩充字段都有命名空间（`x_yunshu`、`X-Yunshu-*`），官方 SDK 会忽略。
完整矩阵与每一列的验证方式见 [API surface](docs/guides/API_SURFACE.md)。

### 类型化决策

`POST /v1/decisions`（以及 System One 格式 `/v1/systemone`）让决策 checkpoint 针对文本或图片回答
是非（predicate）、选择（choice）与分级（score）问题。一次前向传递就返回带概率的类型化答案，
不生成任何 token；数值异常时返回拒答，绝不捏造概率。目前支持 Cloudflare Clef / Clef-flash 的 MLX
checkpoint；OpenJev、Laya、D1 等其他决策头尚未支持。

```python
decision = client.decisions.create(
    model="abenzerps/Clef-MLX",
    input="The customer asks for a refund after a broken delivery.",
    questions=[{"type": "choice", "name": "route", "instructions": "Choose the support team.",
                "choices": [{"value": "support"}, {"value": "sales"}]}],
)
print(decision.answers)  # typed value, confidence, every option's probability
```

[决策](docs/guides/DECISIONS.md)、[Evals](docs/guides/EVALS.md)、[网页搜索](docs/guides/WEB_SEARCH.md)与 [Tavily API](docs/guides/TAVILY.md)

## 编程 agent

```bash runnable
yunshu launch claude      # or: codex, opencode
```

`yunshu launch` 会读取所服务模型的卡片（上下文长度、输出上限、推理等级），再启动指向 Yunshu 的 agent。
Codex（`~/.codex/config.toml` 加模型目录）、opencode（`~/.config/opencode/opencode.json`）与 Pi 会写入配置文件（旧文件先备份）。
Claude Code 只获得环境变量（不会写入 `~/.claude` 下任何文件），并装上状态栏，实时显示预填进度、解码速度与缓存命中（你已有自己的状态栏则不装）。
`yunshu launch claude --dry-run` 会打印将设置的内容；`yunshu launch list` 显示已安装的工具。

- **Claude Code**：Messages API，含流式输出、thinking、`/context` 用的 `count_tokens`、模型探索，以及由
  Yunshu 在服务器端运行的 WebSearch 工具。
- **Codex**：Responses API，含推理项目、function call、本地压缩与 `web_search`。
- **opencode**：Chat Completions，含工具与 usage。
- **Pi**：由 `yunshu launch pi` 配置。

服务器端搜索默认以 best-effort DuckDuckGo HTML、Wikipedia 与已配置的 keyed providers 并行查询；查询会离开本机。`YUNSHU_WEB_SEARCH_PROVIDER=none` 可停用。SearXNG 为可选；请求指定的 MCP 服务器由 gateway 连接。
各 agent 实际调用了什么、怎么验证的，见 [Agent 兼容性](docs/guides/AGENT_COMPAT.md)。

## 性能

**Qwen4-35B-A3B oQ4e，0.1.8 发行版**（所有引擎用同一台 M5 Max 128 GB；checkpoint `Qwen4-35B-A3B-oQ4e-mtp`；Yunshu
`e42118d65`、oMLX main `3cd3ec7c`、Splash 1.7.7 以默认设置运行，其中含它的 DFlash2 草稿模型；3 次中位数，每个作业一个 server；plain 行
为 Yunshu `YUNSHU_DRAFT=off` 与关闭推测的 oMLX；最后两列为正值表示云枢较好）：

| 项目 | Yunshu | oMLX | Splash | 对 oMLX | 对 Splash |
|---|---|---|---|---|---|
| code1k decode tok/s, plain (Splash: spec on) | 124.5 | 130.4 | 304.5 | -4.5% | -59.1% |
| code1k decode tok/s, MTP (Splash: spec on) | 186.3 | 190.0 | 304.5 | -2.0% | -38.8% |
| code, 8 concurrent rows tok/s, plain | 411.8 | 447.6 | 983.9 | -8.0% | -58.1% |
| cold TTFT 8k s | 1.77 | 1.67 | 1.65 | -6.2% | -7.4% |
| cold TTFT 128k s | 36.31 | 29.93 | 31.17 | -21.3% | -16.5% |
| warm TTFT 32k s | 0.174 | 0.602 | 0.034 | +71.1% | -412.0% |
| decode tok/s after 8k | 104.3 | 118.5 | 173.0 | -12.0% | -39.7% |
| decode tok/s after 128k | 95.3 | 93.8 | 150.4 | +1.5% | -36.7% |
| peak memory GiB @32k | 40.4 | 36.8 | 24.8 | -9.9% | -63.2% |

尚未进入 oMLX 个位数百分比以内：8K prompt 之后的 decode（-12.0 %）与 128K 的冷 TTFT（-21.3 %）。落后 oMLX 2 至 10 %：
plain 与 MTP decode、并发 row、32K 之后的 decode、32K 以内的冷 TTFT 与峰值内存。领先 oMLX：暖缓存 TTFT（约 3 倍）与 128K 之后的 decode。
Splash 在每一格的 decode 与内存都领先两者。完整表格（18 格）与方法见 [0.1.8 变更记录](CHANGELOG.md)；这些差距留到下一个版本。

**Qwen3.8-27B，有日期的基准**（0.1.7 发行版数据，不代表当前排名）：完整比较 2026-11-04 至 11-08 · M5 Max 128 GB · Qwen3.8-27B 4-bit · 代码 prompt，输出 512 token · greedy · 2–3 次中位数。云枢 0.1.7.dev0（round driver）。对手：Splash 1.5.0、llama.cpp b12061、oMLX 0.7.3、mlx-lm／mlx-vlm server、mlx-serve，以及另一个引擎的两个版本（competitor A 1.1.8／1.2.1）。

| Context | Yunshu decode tok/s | Best competitor decode tok/s | Yunshu cold / warm / follow-up TTFT s | Best competitor follow-up TTFT s |
|---|---|---|---|---|
| 32K | 191.2 | 238.7 (competitor A 1.1.8) | 32.85 / 0.044 / 1.022 | 0.433 (llama.cpp b12061) |
| 64K | 107.5 | 122.7 (competitor A 1.1.8) | 74.67 / 0.140 / 0.473 | 0.182 (competitor A 1.1.8) |
| 128K | 80.9 | 96.5 (competitor A 1.1.8) | 186.82 / 0.273 / 0.583 | 0.318 (competitor A 1.1.8) |

Competitor A 在所有深度的 27B 解码领先（云枢 −12 至 −20 %；一般文本 prompt −15 至 −16 %）。Splash 在 32K、64K 冷 TTFT 较低（30.6／73.1 秒），128K 则云枢较低。32K 暖缓存 TTFT 云枢最低；64K、128K Splash 较低（0.108／0.148 秒）。接续 TTFT 在所有深度落后。对手版本在这次之后已更新。之后只测云枢自己的结果在 [PERF_TREND](docs/reports/PERF_TREND.md)；在 0.1.8 中，后续轮次改为从回复的缓存原地接续后，Qwen3.8-27B 的 32K 接续 TTFT 由 0.192 秒降到 0.14 秒，完全相同的重试由 2.95 秒降到 0.05 秒（配对运行，不属于本比较）。不少云枢格多跑了一次未规划的第三轮，只在这一项稽核检查失败；Kapitsa 因运行中自行更换二进制文件而排除。每个深度仅一个 prompt，不代表一般排名。

0.1.8 其他已测量的变化（详情见变更记录）：Qwen4 在 128K 的 decode 33.0 → 47.95 tok/s；GLM-5.3 的 32K 接续 TTFT 80.3 → 2.9 秒；
DeepSeek-V4-Flash 的 32K 接续 104.7 → 2.1 秒；Gemma 4 E4B 8 个并发 row 53.0 → 172.8 tok/s；带 MTP 头的 Qwen3.5-35B MoE 8K 代码
84.3 → 133.3 tok/s。

[Evidence and limits](docs/BENCHMARKS.md#where-yunshu-stands); [0.1.5 history](docs/reports/RELEASE_015_BENCHMARKS.md).

## 模型

第一梯队（调校、完整比较）：**Qwen3.8-27B**、**Qwen3.8-Flash-Next** 与官方 **Qwen4-35B-A3B**。其余模型走下列通用路径；各家族的状态见[模型支持](docs/guides/MODEL_SUPPORT.md)。

| 模型 | 服务路径 |
|---|---|
| Qwen3.5 / 3.6 / 3.8 家族（优先调校 Qwen3.8-27B） | Round driver（packed Qwen3.5 layer），含前缀缓存与 MTP / DFlash2 推测解码；Qwen3.5-35B MoE 用它原生的 MTP 头起草 |
| Qwen3.8-Flash-Next 与 Qwen4-35B-A3B | Round driver（packed Flash-Next layer），含前缀缓存、MTP、DFlash2 草稿与 QSA 稀疏 attention 缓存；`yunshu prepare` 重排 n-gram 表以加快冷启动 |
| GLM-5.3 / GLM-5.3-Flash、DeepSeek-V4-Flash | 大内存 Mac 上的通用层：实测的内存准入、窗口／压缩／池化缓存的前缀缓存、可选的 MoE expert 流式加载，以及需明确开启的 checkpoint 头（`YUNSHU_GENERIC_HEAD`，实验性） |
| 其他 mlx-vlm 模型（Gemma、Qwen-VL、Qwen-Omni、Inkling-2-Mini…） | 同一个 round driver（通用层：每个解码中的 row 各自调用一次上游模型，家族允许时并发 row 同步前进，因此输出不受其他请求影响）；默认不草稿：n-gram / suffix 草稿对带 `spec_decode` 的请求或 `YUNSHU_NGRAM_DEFAULT=1` 启用；Gemma 4 assistant 或 draft LM（`YUNSHU_GEMMA4_ASSISTANT`、`YUNSHU_DRAFT_MODEL`）；模型支持时可输入图片、音频、视频；缓存版面允许时使用前缀缓存 |
| 纯文本模型 | 同一个 round driver（稠密或通用文本层），含约束、工具与 logprobs |

`/v1/models` 会回传每个模型的信息卡：上下文长度、输出上限，以及实际支持哪些输入与功能。

## 其他能力

| 能力 | 端点 | Extra |
|---|---|---|
| Qwen3-Omni 语音对语音 | `/v1/omni/speech/stream`（[范例](examples/talk.py)） | `omni` |
| Realtime 语音、ASR、TTS | `/v1/realtime`、`/v1/audio/transcriptions`、`/v1/audio/speech` | `audio` |
| OCR | `/v1/ocr`（GLM-OCR，跑在 VLM round driver 上） | `vision` |
| 图片生成与编辑 | `/v1/images/generations`、`/v1/images/edits` | `generation` |
| Embeddings、rerank、相似度 | `/v1/embeddings`、`/v1/rerank`、`/v1/score` | `embeddings` |

## 命令行

| 指令 | 用途 |
|---|---|
| `yunshu setup` / `yunshu doctor` | 选择模型；检查这台 Mac、相依套件与模型，并说明怎么修 |
| `yunshu pull` / `yunshu model` | 下载与管理模型 |
| `yunshu serve` / `yunshu service` | 运行服务器，或安装成登录时启动的服务 |
| `yunshu console` / `yunshu completion` | 单独运行网页 console 进程；shell 补全脚本 |
| `yunshu prepare` | 一次性重新排列，加快 Flash-Next 冷启动 |
| `yunshu launch` / `yunshu statusline` | 启动接好 Yunshu 的编程 agent；引擎即时状态栏 |
| `yunshu chat`、`complete`、`embed`、`transcribe`、`speak`、`ocr`、`image` | 在终端机使用运行中的服务器 |
| `yunshu status`、`cancel` | 服务器状态、取消进行中的请求 |
| `yunshu top` | （0.1.5）实时终端仪表板：模型、进行中的请求、tokens/s、内存、缓存、推测解码统计（`--once` / `--json` 供脚本使用） |
| `yunshu config` | 实际生效的设置与来源 |
| `yunshu cache status` / `gc` | 查看与清理 SSD 前缀缓存 |
| `yunshu bench`、`eval`、`diagnose` | 性能测试、准确度评测、系统诊断 |
| `yunshu tune spec MODEL` | 在你的模型上测量关闭推测、MTP 头与 DFlash2 草稿（散文、代码、数学与你自己的提示，一行与多行，短回复与长回复），并显示最快的一种；`--write` 将其存为 `YUNSHU_DRAFT`；`--drafters` 另比较每个相符的 DFlash2 草稿及其精度（bf16 / 8 / 4 位；输出相同，可存最快的），`--targets` 测量磁盘上同一模型的其他量化及其缓存的质量数字（输出不同：只报告，从不写入） |

每个指令都有 `--help`。

## 设置

所有设置都走同一个注册表：环境变量、TOML 档（`yunshu serve --config yunshu.toml`）或
`--set KEY=VALUE`。`yunshu config` 会显示实际生效的值与来源。常用的：

| 设置 | 用途 |
|---|---|
| `YUNSHU_DRAFT` | 草稿选择：`mtp`、`dmtp`（MTP 头与 DFlash2 草稿一起用）、`off` 或草稿模型路径 |
| `YUNSHU_SPEC_COPY_ROWS` | prompt-copy 草稿宽度（`0` = 关闭） |
| `YUNSHU_APC_MEMORY_GB`、`YUNSHU_APC_DISK_GB`、`YUNSHU_APC_DISK_DIR` | 前缀缓存的 RAM、SSD 预算与位置 |
| `YUNSHU_APC_DISK_TIERS` | 额外的存储层，例如 `/Volumes/Ext/apc@200,/Volumes/NAS/apc` |
| `YUNSHU_NEXT_TURN_PREFILL` | 后续轮次重用：`decode`（默认，重用回复的 decode 缓存）或 `exact`（逐位元相同的重新预填） |
| `YUNSHU_APC_WARM`、`YUNSHU_KV_PRECISION` | 有损的省内存选项（默认关闭） |
| `YUNSHU_AUTH_TOKEN`、`YUNSHU_QUEUE_LIMIT` | API key 与请求队列上限 |

所有设置见 [设置](docs/CONFIGURATION.md)。

## 文档

- [Console](docs/CONSOLE.md)：每个页面与截图；[CLI](docs/guides/CLI.md)：首次启动、模型、launchd、JSON 与 shell completion
- [推理功能](docs/guides/INFERENCE.md)、[Round driver](docs/guides/ROUND_DRIVER.md)、[Architectures](docs/ARCHITECTURES.md)、[多模态端点](docs/guides/MULTIMODAL.md)、[模型支持](docs/guides/MODEL_SUPPORT.md)、[模型上线](docs/guides/MODEL_BRINGUP.md)
- [客户端](docs/guides/CLIENTS.md)：curl、OpenAI / Anthropic SDK、Open WebUI、agent
- [API surface](docs/guides/API_SURFACE.md)、[API 扩展](docs/guides/API_EXTENSIONS.md)、[API 参考](docs/API.md)、[传输方式](docs/guides/TRANSPORTS.md)
- [决策](docs/guides/DECISIONS.md)、[Evals](docs/guides/EVALS.md)、[网页搜索](docs/guides/WEB_SEARCH.md)、[Tavily API](docs/guides/TAVILY.md)
- [Agent 兼容性](docs/guides/AGENT_COMPAT.md)
- [验证、密钥、设置与 CORS](docs/guides/AUTH_AND_KEYS.md)、[遥测](docs/guides/TELEMETRY.md)
- [KV 缓存分层](docs/guides/KV_CACHE_MATRIX.md) 与 [prompt caching API](docs/guides/PROMPT_CACHING_APIS.md)
- [性能测试](docs/BENCHMARKS.md)、[准确度](docs/guides/ACCURACY.md)与[验证](docs/guides/VERIFICATION.md)（质量闸门）
- [路线图](docs/ROADMAP.md)
- [首次运行](docs/guides/FIRST_RUN.md)、[后台服务](docs/guides/SERVICE.md)、[故障排查](docs/guides/TROUBLESHOOTING.md)、[设置](docs/CONFIGURATION.md)、[变更记录](CHANGELOG.md)

## 隐私

不发送使用统计或崩溃报告。主机遥测（功耗、温度、内存）只在本机采样供控制台使用，不会离开这台机器（[说明](docs/guides/TELEMETRY.md)）。Yunshu 只在下载模型、连到你设置的网页搜索／MCP 服务，以及请求
要求抓取网页时才对外连接。

## 基础与授权

[MLX](https://github.com/ml-explore/mlx)、[mlx-lm](https://github.com/ml-explore/mlx-lm)、
[mlx-vlm](https://github.com/Blaizzy/mlx-vlm)、[mlx-audio](https://github.com/Blaizzy/mlx-audio)。
来自 [oMLX](https://github.com/jundot/omlx) 与其他项目的移植和衍生 kernel 保留其授权声明，见 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)。Yunshu 采用
Apache 2.0：[LICENSE](LICENSE)。
