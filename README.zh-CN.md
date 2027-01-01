<div align="center">

# Yunshu 云枢

**一台 Mac，一整个 AI 工作台。**

开口和它聊天，让代理改你的项目，画一张图，把想法记下来。
这些事可以同时进行，模型全部跑在你自己的电脑上。

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![CI](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml)

[安装](#安装) · [可以做什么](#可以做什么) · [给其他程序使用](#给其他程序使用) · [文档](docs/README.md)

[English](README.md) · **简体中文** · [繁體中文](README.zh-TW.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-CN/chat-dark.webp">
  <img src="docs/images/readme/zh-CN/chat-light.webp" alt="对话页：查资料、附上来源的回答">
</picture>

</div>

## 为什么用云枢

- **真的能聊天。** 它边听边说，你可以插话、给它看摄像头或画面，还能一边聊一边交代工作。
- **一台 Mac 同时做很多事。** 代理在改程序、后台在画图，你正在等的回答仍然优先。放不下的模型会说明原因，不会拖垮整台电脑。
- **越用越省时间。** 长对话和代理的工作会接着上次算过的地方做，不必从头来。
- **东西是你的。** 不用账号，不做使用追踪。家里的手机和其他电脑也能连进来用。

## 这是什么

云枢把你用 AI 做的事集中到一个地方，而且在你自己的电脑上。

装好后用浏览器打开。每一类工作都有自己的房间：对话、项目、代理、生成工作室、笔记和模型群组。它们共用同一批模型，所以工作室做的图可以放进对话，回答可以存成笔记，或交给代理去做。

底层是自研、专为 Apple Silicon 打造的推理引擎。不用工作台也能单独使用它：它支持你其他程序本来就在用的 API。

## 安装

需要 Apple Silicon 的 Mac、macOS 15 或更高版本，以及 [uv](https://docs.astral.sh/uv/)。M5 系列需要 macOS 26.2 或更高版本才有 NAX kernel。

```bash runnable
uv tool install --python 3.13 "yunshu[vision]"     # or: brew install yuhuanstudio/tap/yunshu
yunshu pull mlx-community/Qwen3.5-9B-MLX-4bit
yunshu serve
```

打开 <http://127.0.0.1:8100/console/>，发出第一条消息，或先点**加载**。上面的模型适合 16 GB 及以上内存的 Mac。`yunshu doctor` 检查你的 Mac，`yunshu doctor -m <model>` 告诉你某个模型放不放得下。

语音、有声视频和声音功能要多装一个部分：改装 `"yunshu[vision,audio]"`；需要 embeddings 就再加上 `embeddings`。Homebrew 装的是对话和看图需要的部分。[所有部分](frontend/docs/getting-started/install.zh-CN.mdx)

从 0.1.x 升级？请先看[有哪些变化](frontend/docs/getting-started/upgrade.zh-CN.mdx)：这是一个全新的应用，旧控制台存在浏览器里的对话不会迁移过来。

## 可以做什么

### 对话

附上图片、文档、录音和视频提问（模型支持时）。联网搜索并查看来源。输入 `@` 指定这条消息要用什么：工具、连接的服务、笔记、文件或代理。可以编辑、分支，也能让两个模型并排对比。

回答可以边生成边朗读。

**开口聊天。** 不用按按钮的对话：它边说边听，你可以插话，让它看摄像头或屏幕，工具在忙时它也继续聊。可以用一个能听、能看、能说的模型，也可以自己挑三个：一个负责听、一个负责想、一个负责说。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-CN/live-dark.webp">
  <img src="docs/images/readme/zh-CN/live-light.webp" alt="实时对话：边听边说，字幕同步，还能交代工作">
</picture>

### 把工作交给代理

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-CN/agent-dark.webp">
  <img src="docs/images/readme/zh-CN/agent-light.webp" alt="代理要改文件前，先给你看改了什么">
</picture>

Claude Code、Codex、opencode 等代理，用你 Mac 上运行的模型，从你的文件夹开始干活。每一步、每处改动你都能看到，写入或执行前会先问你。代理需要自行安装（[指南](frontend/docs/guides/console-agent.zh-CN.mdx)）。

### 做出东西

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-CN/studio-dark.webp">
  <img src="docs/images/readme/zh-CN/studio-light.webp" alt="工作室：用文字生成的图片">
</picture>

用文字生成图片、修改图片、生成带声音的视频、语音、转录，以及识别照片里的文字。你做过的东西都收在一处（[图片](frontend/docs/guides/pictures.zh-CN.mdx)、[视频](docs/guides/VIDEO.md)）。

图片功能要多两步：安装 `imagegen` 额外依赖，再运行 `yunshu install imagegen`（[做法](frontend/docs/guides/pictures.zh-CN.mdx)）。

### 整理到一起

<table>
<tr>
<td width="50%">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-CN/groups-dark.webp">
<img src="docs/images/readme/zh-CN/groups-light.webp" alt="群组：几个模型各有角色，一起讨论">
</picture>
</td>
<td width="50%">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-CN/notes-dark.webp">
<img src="docs/images/readme/zh-CN/notes-light.webp" alt="笔记关系图">
</picture>
</td>
</tr>
</table>

项目收着文件夹、指令和相关对话。笔记相互链接。群组让几个模型坐在一张桌上，各有分工，由你决定谁来回答。

### 手机也能用

手机和家里其他电脑用浏览器就能连进来，也能用麦克风和摄像头（[做法](frontend/docs/guides/https.zh-CN.mdx)）。

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-CN/phone-chat-dark.webp">
    <img src="docs/images/readme/zh-CN/phone-chat-light.webp" alt="手机上的对话" width="38%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-CN/phone-engine-dark.webp">
    <img src="docs/images/readme/zh-CN/phone-engine-light.webp" alt="手机上的引擎总览" width="38%">
  </picture>
</p>

### 接上你的工具

添加本机或网络上的 MCP 服务器，需要登录的也可以，并决定哪些工具不必询问就能运行。对话和 API 请求会使用它们；代理另外可以请你的 Mac 画图或说话。

## 给其他程序使用

引擎在 `http://127.0.0.1:8000` 提供服务。为 OpenAI、Anthropic、Gemini、Ollama 或 LM Studio 写的程序无需修改即可使用。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
r = client.chat.completions.create(model="mlx-community/Qwen3.5-9B-MLX-4bit", messages=[{"role": "user", "content": "Hello"}])
```

```bash runnable
yunshu launch claude      # or: codex, opencode
```

文本、视觉、工具调用、JSON schema、embeddings、语音输入与输出、实时语音、图片和视频：见 [API 指南](frontend/docs/api/overview.zh-CN.mdx)。家里的其他电脑也能用：先创建一个[密钥](frontend/docs/guides/auth-and-keys.zh-CN.mdx)，再用 `--host 0.0.0.0` 启动。

## 结构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/zh-CN/architecture-dark.webp">
  <img src="docs/images/readme/zh-CN/architecture-light.webp" alt="浏览器连接 8100 端口的工作台，你的程序连接 8000 端口的引擎，两者都在你的 Mac 上">
</picture>

你的 Mac 上运行两个进程：工作台（8100 端口），以及包含服务层的引擎（8000 端口）。引擎重启时工作台照常运行。引擎可以在没有屏幕的 Mac 上单独运行，工作台也可以使用另一台 Mac 的引擎。

引擎做的这些事，你能感觉到：

- **不用从头算。** 长对话和代理任务，从内存与硬盘上的缓存接着做。
- **同时做好几件事。** 你正在等的请求，排在批处理和你标记为“可以等”的任务前面。
- **不会把 Mac 撑爆。** 放不下的模型会说明原因并拒绝，不让系统开始把硬盘当内存用、整机变慢。
- **先猜再验。** 在支持的模型上，一步就能确认多个词。

与其他引擎的速度对比（附方法和日期，包括我们更慢的部分）：[性能实测](frontend/docs/guides/benchmarks.zh-CN.mdx)。

## 模型

| 想做什么 | 模型 | 下载大小 | Mac 内存 | 许可 |
|---|---|---|---|---|
| 对话、文档与图片 | `mlx-community/Qwen3.5-9B-MLX-4bit` | 6 GB | 16 GB | Apache-2.0 |
| 更强的对话与代理 | `Jundot/Qwen3.8-27B-oQ4e-mtp` | 16 GB | 32 GB | Apache-2.0 |
| 长时间的代理任务 | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | 35 GB | 64 GB | Apache-2.0 |
| 我们调优过的最大模型 | `Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp` | 77 GB | 128 GB | Qwen 社区许可 |
| 能听、能看、能说（[在你的 Mac 上转换](frontend/docs/guides/minicpm-o.zh-CN.mdx)） | `openbmb/MiniCPM-o-5_5` | 73 GB | 64 GB | Apache-2.0 |
| 生成图片 | `filipstrand/Z-Image-Turbo-mflux-4bit` | 5.5 GB | 16 GB | Apache-2.0 |
| 生成带声音的视频 | `appautomaton/minimax-h3-base-8bit-mlx` | 74 GB | 见[指南](docs/guides/VIDEO.md) | MiniMax H3：欧盟、英国、韩国、美国不可使用 |
| 把语音写成文字 | `mlx-community/whisper-large-v3-mlx` | 3 GB | 16 GB | MIT |

内存一栏是云枢自己的估计（`yunshu doctor -m`）；这些模型是在 128 GB 的 Mac 上测试的。

每个模型哪些功能可用：[模型支持](frontend/docs/guides/model-support.zh-CN.mdx)。

## 你的数据

模型在你的 Mac 上运行。不需要账号、不做使用追踪，诊断信息也不包含你写的内容。只有用到会向外发送数据的功能时，才有内容离开这台电脑：下载模型、联网搜索、远程工具、代理自身的服务、检查更新。另外，控制台的模型页会用公开的模型名称向 Hugging Face 查询资料，设置 `YUNSHU_HUB_LOOKUP=0` 就不查。

目前你在浏览器里产生的对话、笔记和作品就保存在那个浏览器里：请固定使用同一个浏览器，重要内容记得导出。

## 接下来的方向

数据改由云枢自己保存，不再放在浏览器里；家里每个人有自己的空间；云端模型和你 Mac 上的模型并用；以及桌面应用。[路线图](frontend/docs/developers/roadmap.zh-CN.mdx)

## 参与

欢迎反馈问题和提交 pull request。请先阅读 [CONTRIBUTING](CONTRIBUTING.md)，安全问题请按 [SECURITY](SECURITY.md) 报告。变更记录见 [Changelog](CHANGELOG.md)。

从源码运行：

```bash runnable
git clone https://github.com/YuhuanStudio/Yunshu.git && cd Yunshu
uv sync --extra vision --extra audio
uv run yunshu serve -m <model>
```

云枢以 Apache 2.0 许可发布：[LICENSE](LICENSE)。基于 [MLX](https://github.com/ml-explore/mlx)、[mlx-lm](https://github.com/ml-explore/mlx-lm)、[mlx-vlm](https://github.com/Blaizzy/mlx-vlm) 和 [mlx-audio](https://github.com/Blaizzy/mlx-audio)。取自其他项目（例如 [oMLX](https://github.com/jundot/omlx)）的代码，声明保留在 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)。
