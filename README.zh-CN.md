<div align="center">

# Yunshu

**为 Apple Silicon 打造的本地 LLM / VLM 推理服务，兼容 OpenAI 与 Anthropic API。**

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![CI](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml)

[English](README.md) · **简体中文** · [繁體中文](README.zh-TW.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/zh-CN/overview-dark.webp">
  <img src="docs/images/console/zh-CN/overview-light.webp" alt="Yunshu Console 总览：实时请求状态、tok/s 与前缀缓存命中">
</picture>

</div>

Yunshu 通过 [MLX](https://github.com/ml-explore/mlx) 在你的 Mac 上运行语言和视觉模型。
它只提供一个 HTTP 端点，现有的 OpenAI 和 Anthropic 客户端无需修改即可连接。
Yunshu 针对 Qwen3.8-27B、Qwen3.8-Flash-Next 和 Qwen4-35B-A3B 做过调优，其他 mlx-lm 和 mlx-vlm 模型也能运行。

## 功能特性

- 在支持的 Qwen 模型上使用推测解码（MTP 头或 DFlash2 草稿模型），解码更快。
- 前缀缓存同时放在内存和 SSD 中，长提示词、后续轮次和 agent 循环可以接着上次的进度继续，不用从头计算。
- 并发请求共用同一个解码批次，不会互相排队。
- 一个服务同时提供 OpenAI（Chat、Responses、Embeddings）、Anthropic Messages、Gemini、Ollama 和 LM Studio API。
- 支持工具调用、JSON schema、stop 字符串、logprobs、推理输出和取消请求。
- 用 `yunshu launch` 即可直接使用 Claude Code、Codex 和 opencode。
- 支持图像、音频和视频输入；语音转文字、文字转语音、OCR、图像生成和 embeddings 可另外安装扩展包。
- 通过 WebSocket 或 WebRTC 的实时语音，以及用 MiniMax-H3 生成视频。
- 服务器端的网页搜索与抓取、代码执行和 MCP 工具，也可接入需要登录的远程 MCP 服务器（[`yunshu mcp add`](docs/guides/MCP.md)）。批处理与评估排在交互请求之后运行。
- 网页控制台：对话、生成图片、视频和语音、让编程代理在项目里干活、群组讨论、记笔记，背后是实时请求、模型、缓存、日志和 API 密钥。
- 会管理内存：内存不足时请求会等待，或附上原因直接拒绝，不会把 Mac 推进 swap。
- 默认保护隐私：不收集使用分析，诊断信息也不会包含提示词。

## 安装

需要 macOS 15 及以上的 Apple Silicon Mac、Python 3.13 和 [uv](https://docs.astral.sh/uv/)。
M5 级别的 Mac 需要 macOS 26.2 及以上，才能使用 NAX 矩阵单元内核；在较旧的 macOS 上 Yunshu 仍可运行，只是不会用到它。

```bash runnable
uv tool install --python 3.13 "yunshu[vision]"      # or: brew install yuhuanstudio/tap/yunshu
yunshu doctor                                       # checks this Mac and says how to fix problems
```

这会安装最新的稳定版。想试用 `main` 上的预发布版，加上 `--prerelease allow`。更新用 `uv tool upgrade yunshu`（`brew upgrade yunshu`）；移除时，若安装过服务先执行 `yunshu service uninstall`，再 `uv tool uninstall yunshu`（`brew uninstall yunshu`）。

## 快速开始

```bash runnable
yunshu pull mlx-community/Qwen3.5-9B-MLX-4bit
yunshu serve -m mlx-community/Qwen3.5-9B-MLX-4bit
```

服务监听 `http://127.0.0.1:8000`。不带模型的 `yunshu serve` 会提供你下载过的所有模型，每个在第一次请求时加载。任何 OpenAI 客户端都可以直接使用：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")  # any key works
r = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Explain MLX in one sentence."}],
)
print(r.choices[0].message.content)
```

Anthropic SDK 的用法相同，只需把 `base_url` 设为 `"http://127.0.0.1:8000"`。curl、各 SDK 和 Open WebUI 的配置见[客户端](docs/guides/CLIENTS.md)。

要让局域网里的其他设备使用，请先创建 API 密钥，再监听本机以外的地址。`yunshu keys list` 和 `yunshu keys revoke` 用来管理密钥；[其他机器能做的事](docs/guides/AUTH_AND_KEYS.md#what-other-machines-on-your-network-can-do)比你在这台 Mac 上能做的少。

```bash runnable
yunshu keys create laptop                 # the secret is shown once
yunshu serve -m mlx-community/Qwen3.5-9B-MLX-4bit --host 0.0.0.0
```

让 coding agent 使用本地模型：

```bash runnable
yunshu launch claude      # or: codex, opencode
```

各个 agent 的配置细节见 [Agent 兼容性](docs/guides/AGENT_COMPAT.md)。
模型选择、存储位置和升级见[首次运行](docs/guides/FIRST_RUN.md)。
想在登录时自动启动服务，运行 `yunshu service install -m <model>`。

## 支持的模型

| 系列 | 示例检查点 | 说明 |
|---|---|---|
| Qwen3.8-27B | `Jundot/Qwen3.8-27B-oQ4e-mtp` | 已调优。使用 MTP 头做推测解码；如果装了 DFlash2 草稿模型则改用它。 |
| Qwen4-35B-A3B | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | 已调优。官方版本，磁盘占用 35 GB，支持图像和 100 万 token 的对话。 |
| Qwen3.8-Flash-Next | `Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp` | 已调优。磁盘占用 77 GB，需要大内存的 Mac。`yunshu prepare` 可加快冷启动。 |
| 其他 Qwen3.5 / 3.6 模型 | `mlx-community/Qwen3.5-9B-MLX-4bit` | 使用相同的引擎和缓存；检查点带 MTP 头时支持推测解码。 |
| GLM-5.3、DeepSeek-V4-Flash | | 大型模型。支持前缀缓存，可选择从 SSD 流式读取专家权重。 |
| Gemma 4、Qwen-VL、Qwen-Omni 和其他 mlx-vlm 模型 | | 模型支持时可输入图像、音频和视频。 |
| MiniCPM-o 5.5 | `openbmb/MiniCPM-o-5_5`，在这台 Mac 上转换 | 可用文字、图片和录音对话，能用中文和英文语音回答；暂不支持边听边说的实时对话。在源码目录中用 `scripts/convert_minicpm_o.py` 和 `scripts/convert_minicpm_voice.py` 转换。 |
| MiniCPM5 与 MiniCPM-V | `mlx-community/MiniCPM-V-4.6-4bit` | 支持工具调用和思考；MiniCPM-V 4.6 和 4.7 还可输入图片和视频。 |
| Qwen-Image-2.1 | `Qwen/Qwen-Image-2.1` | 图像生成、参考图编辑与 RGBA（`uv sync --extra imagegen`；Qwen Research License）。见 [docs/guides/IMAGE.md](docs/guides/IMAGE.md)。 |
| FLUX.2-klein-4B 与 SeedVR2-3B | `mflux-community/flux2-klein-4b-mflux-q4` | 图像生成与按指令修图（FLUX.2 klein）、超分辨率放大（SeedVR2）；需要 `uv sync --extra imagegen`。见 [docs/guides/IMAGE.md](docs/guides/IMAGE.md)。 |
| MiniMax-H3 | `MiniMaxAI/MiniMax-H3`（8-bit 套件） | `/v1/videos` 文生视频，**同步输出立体声音频**（创建、轮询、MP4；可选 4-8 步 Turbo LoRA）。MiniMax H3 社区许可：不适用于欧盟、英国、韩国、美国。见 [docs/guides/VIDEO.md](docs/guides/VIDEO.md)。 |
| mlx-lm 的纯文本模型 | | 支持工具调用、JSON schema 和 logprobs。 |
| 语音转文字：Whisper、Qwen3-ASR、Cohere Transcribe 2 与 Transcribe 2 Nano | `CohereLabs/cohere-transcribe-2.0-nano` | 通过 mlx-audio 提供 `/v1/audio/transcriptions`。长音频分片执行，主模型在此期间继续解码。Cohere Transcribe 2 支持 14 种语言，可自动识别语言并返回词级时间戳。 |
| Fish Audio 语音（模型文件需自备） | `realtime1-mini-atd`、`drama-3`、`realtime1-mini-thinker`，在这台 Mac 上转换 | 判断对方是否说完、可复制声音的语音合成，以及听得懂语音的对话模型。Fish Audio 社区许可：个人与研究用途免费，未经 Fish 许可不得作为托管服务。见 [docs/guides/TRANSPORTS.md](docs/guides/TRANSPORTS.md)。 |

<!-- 实时对话通过发布检查、指南写好之后才取消注释；同时删掉 MiniCPM-o 一行里的“暂不支持边听边说”，并链接指南。
**实时对话（MiniCPM-o 5.5）。** 在 `/v1/realtime` 上边听边说：可以开口打断它，让它看摄像头或屏幕，说话的同时它还能调用工具。第一版的限制：支持中文和英文；没有 WebRTC；不能用自己的声音；没有回声消除，请戴耳机。
-->

运行 `yunshu doctor -m <model>` 可以确认模型能否放进内存。
各系列的支持情况见[模型支持](docs/guides/MODEL_SUPPORT.md)。

## 性能

Qwen4-35B-A3B oQ4e，0.1.8 版，测试机器为 128 GB 的 M5 Max。取 3 次运行的中位数，每个测试各用一个全新的服务。
“plain”行是 Yunshu 和 oMLX 都关闭推测解码；Splash 1.7.7 使用默认设置，其中包含它的 DFlash2 草稿模型。
最后两列的数字为正，表示 Yunshu 更好。

| 项目 | Yunshu | oMLX | Splash | vs oMLX | vs Splash |
|---|---|---|---|---|---|
| code1k decode tok/s, plain (Splash: spec on) | 124.5 | 130.4 | 304.5 | -4.5% | -59.1% |
| code1k decode tok/s, MTP (Splash: spec on) | 186.3 | 190.0 | 304.5 | -2.0% | -38.8% |
| code, 8 concurrent requests tok/s, plain | 411.8 | 447.6 | 983.9 | -8.0% | -58.1% |
| cold TTFT 8k s | 1.77 | 1.67 | 1.65 | -6.2% | -7.4% |
| cold TTFT 128k s | 36.31 | 29.93 | 31.17 | -21.3% | -16.5% |
| warm TTFT 32k s | 0.174 | 0.602 | 0.034 | +71.1% | -412.0% |
| decode tok/s after 8k | 104.3 | 118.5 | 173.0 | -12.0% | -39.7% |
| decode tok/s after 128k | 95.3 | 93.8 | 150.4 | +1.5% | -36.7% |
| peak memory at 32K (GiB) | 40.4 | 36.8 | 24.8 | -9.9% | -63.2% |

Yunshu 在热缓存 TTFT 和 128K 提示词之后的解码速度上领先 oMLX，其他大部分项目落后。
Splash 在解码和内存上领先两者。完整的 18 项表格和测试方法见 [0.1.8 更新日志](CHANGELOG.md)。
其他结果和复现方法见[性能基准](docs/BENCHMARKS.md)。

## Console

`yunshu serve` 会同时在 8100 端口启动网页控制台，支持英文、繁体中文和简体中文。

```bash runnable
yunshu serve -m <model>
```

那个终端留给服务器。请在另一个终端打开控制台，或把网址粘贴到浏览器：

```bash
open http://127.0.0.1:8100/console/
```

打开就是对话。侧边栏可以到：

- **对话**：带引用来源的联网搜索、图片和文档，用 `@` 指定工具、连接器、编程代理、笔记或文件。
- **生成**：图像、视频、语音、转录、识别图中文字，以及全部作品。
- **代理**：Claude Code、Codex、opencode、pi、Qwen Code、Gemini CLI、Goose、Kimi Code 或 Mistral Vibe 在你的文件夹里干活，改动任何东西前先问你。代理需要自行安装。
- **项目、群组、笔记**：带自己指令的文件夹、一段对话里的多个模型，以及可互相链接的笔记。
- **引擎**：实时请求、每秒 token 数、缓存命中、模型、下载、日志和 API 密钥。引擎重启时历史记录照常保留。

对话、作品和笔记都保存在你的浏览器里。见[控制台指南](docs/CONSOLE.md)和 [Agent 指南](docs/guides/EMBEDDED_AGENT.md)。

## 文档

- [从 0.1.x 升级](frontend/docs/getting-started/upgrade.mdx)
- [首次运行](docs/guides/FIRST_RUN.md)、[命令行](docs/guides/CLI.md)、[客户端](docs/guides/CLIENTS.md)、[故障排查](docs/guides/TROUBLESHOOTING.md)
- [模型支持](docs/guides/MODEL_SUPPORT.md)、[推理功能](docs/guides/INFERENCE.md)、[多模态](docs/guides/MULTIMODAL.md)
- [API 覆盖范围](docs/guides/API_SURFACE.md)、[API 扩展](docs/guides/API_EXTENSIONS.md)、[API 参考](docs/API.md)
- [Agent 兼容性](docs/guides/AGENT_COMPAT.md)、[联网搜索](docs/guides/WEB_SEARCH.md)、[MCP](docs/guides/MCP.md)
- [配置](docs/CONFIGURATION.md)、[认证与密钥](docs/guides/AUTH_AND_KEYS.md)、[服务](docs/guides/SERVICE.md)
- [性能基准](docs/BENCHMARKS.md)、[路线图](docs/ROADMAP.md)、[更新日志](CHANGELOG.md)
- [所有文档与功能索引](docs/README.md)

## 参与贡献

欢迎提交问题和 pull request。请先阅读 [CONTRIBUTING](CONTRIBUTING.md)，安全问题的报告方式见 [SECURITY](SECURITY.md)。

从源码运行：

```bash runnable
git clone https://github.com/YuhuanStudio/Yunshu.git && cd Yunshu
uv sync --extra vision
uv run yunshu serve -m <model>
```

## 许可与致谢

Yunshu 采用 Apache 2.0 许可：[LICENSE](LICENSE)。
它构建在 [MLX](https://github.com/ml-explore/mlx)、[mlx-lm](https://github.com/ml-explore/mlx-lm)、[mlx-vlm](https://github.com/Blaizzy/mlx-vlm) 和 [mlx-audio](https://github.com/Blaizzy/mlx-audio) 之上。
取自其他项目的代码（例如 [oMLX](https://github.com/jundot/omlx)）保留原有声明，记录在 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)。
