<div align="center">

# Yunshu

**Run AI models on your own Mac: chat, coding agents, pictures, speech, and one server your other apps can use.**

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![CI](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml)

**English** · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/en/overview-dark.webp">
  <img src="docs/images/console/en/overview-light.webp" alt="Yunshu console overview: live request phases, tok/s and prefix-cache hits">
</picture>

</div>

Yunshu runs language, vision, image and speech models on Apple Silicon with [MLX](https://github.com/ml-explore/mlx).
Run `yunshu serve`, open the console in your browser, and talk, work, draw and speak with local models.
Programs written for the OpenAI or Anthropic API connect to the same server without a change.
What you type stays on your Mac unless you use something that sends it out: web search, a remote MCP server, or a coding agent's own services.

## Features

### In the browser

- **Chat** with pictures, documents, sound and video; search the web with sources; type `@` to pick a tool, a note or a file.
- **Agents** such as Claude Code, Codex or opencode work in your project and ask before they change anything ([guide](docs/guides/EMBEDDED_AGENT.md)).
- **Studio** for pictures, video, speech and transcripts, with all your works in one place.
- **Projects, groups and notes**: folders with instructions, several models in one conversation, linked notes.
- **Engine pages** for live requests, models, downloads, logs and API keys ([console guide](docs/CONSOLE.md)).

<!-- when proved: **Live talk**: talk to a model while it listens. -->

### For your programs

- OpenAI, Anthropic, Gemini, Ollama and LM Studio APIs on one server.
- `yunshu launch` sets up Claude Code, Codex or opencode against it.
- Tools and JSON schema, also both in one request.
- Speech (also realtime voice), images, video, OCR and embeddings, with optional extras.
- MCP tools, also from remote servers that need a sign-in ([`yunshu mcp add`](docs/guides/MCP.md)).

### The engine

- Faster answers on supported Qwen models: the engine guesses the next words and checks them in one step.
- Long conversations and agent loops resume from a cache in memory and on disk instead of starting over.
- Several requests run at once; none waits for the one before it.
- When memory is short, a request waits or is refused with a reason. The Mac does not swap.
- No analytics. Diagnostics never contain your prompts.

## Install

Requires an Apple Silicon Mac with macOS 15 or later, Python 3.13 and [uv](https://docs.astral.sh/uv/).
M5-class Macs need macOS 26.2 or later for the NAX matrix-unit kernels; on older macOS Yunshu still runs, without them.

```bash runnable
uv tool install --python 3.13 "yunshu[vision]"      # or: brew install yuhuanstudio/tap/yunshu
yunshu doctor                                       # checks this Mac and says how to fix problems
```

This installs the latest stable release. To try a pre-release from `main`, add `--prerelease allow`. Update with `uv tool upgrade yunshu` (`brew upgrade yunshu`); remove with `yunshu service uninstall`, if you installed the service, then `uv tool uninstall yunshu` (`brew uninstall yunshu`).

## Quick start

```bash runnable
yunshu pull mlx-community/Qwen3.5-9B-MLX-4bit
yunshu serve -m mlx-community/Qwen3.5-9B-MLX-4bit
```

Then open the console in your browser and write your first message:

```bash runnable
open http://127.0.0.1:8100/console/
```

The server listens on `http://127.0.0.1:8000`. Plain `yunshu serve`, without a model, serves every model you have pulled and loads each on its first request. From a program, use any OpenAI client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")  # any key works
r = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Explain MLX in one sentence."}],
)
print(r.choices[0].message.content)
```

The Anthropic SDK works the same way with `base_url="http://127.0.0.1:8000"`; see [Clients](docs/guides/CLIENTS.md) for curl, the SDKs and Open WebUI.

To use it from other devices on your network, create an API key first and bind beyond this Mac. `yunshu keys list` and `yunshu keys revoke` manage the keys; [what another machine may do](docs/guides/AUTH_AND_KEYS.md#what-other-machines-on-your-network-can-do) is narrower than what you may do on the Mac.

```bash runnable
yunshu keys create laptop                 # the secret is shown once
yunshu serve -m mlx-community/Qwen3.5-9B-MLX-4bit --host 0.0.0.0
```

To run a coding agent against your local model:

```bash runnable
yunshu launch claude      # or: codex, opencode
```

Setup details for each agent are in [Agent compatibility](docs/guides/AGENT_COMPAT.md).
For model choice, storage and upgrades, read [First run](docs/guides/FIRST_RUN.md).
To start the server at login, run `yunshu service install -m <model>`.

## Supported models

| Family | Example checkpoint | Notes |
|---|---|---|
| Qwen3.8-27B | `Jundot/Qwen3.8-27B-oQ4e-mtp` | Tuned. Speculative decoding with the MTP head, or a DFlash2 drafter if one is installed. |
| Qwen4-35B-A3B | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | Tuned. Official release, 35 GB on disk, images work, 1M-token conversations. |
| Qwen3.8-Flash-Next | `Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp` | Tuned. 77 GB on disk; needs a large-memory Mac. `yunshu prepare` speeds up cold starts. |
| Other Qwen3.5 / 3.6 models | `mlx-community/Qwen3.5-9B-MLX-4bit` | Same engine and cache; speculative decoding if the checkpoint has an MTP head. |
| GLM-5.3, DeepSeek-V4-Flash | | Large models. Prefix cache works; optional expert streaming from SSD. |
| Gemma 4, Qwen-VL, Qwen-Omni and other mlx-vlm models | | Images, audio and video where the model supports them. |
| MiniCPM-o 5.5 | `openbmb/MiniCPM-o-5_5`, converted on this Mac | Chat with text, pictures and recordings; spoken answers in Chinese and English. No live two-way talk yet. Convert with `scripts/convert_minicpm_o.py` and `scripts/convert_minicpm_voice.py` from a source checkout. |
| MiniCPM5 and MiniCPM-V | `mlx-community/MiniCPM-V-4.6-4bit` | Tools and thinking; MiniCPM-V 4.6 and 4.7 also take pictures and video. |
| Qwen-Image-2.1 | `Qwen/Qwen-Image-2.1` | Image generation, reference edits and RGBA (`uv sync --extra imagegen`; Qwen Research License). See [docs/guides/IMAGE.md](docs/guides/IMAGE.md). |
| FLUX.2-klein-4B and SeedVR2-3B | `mflux-community/flux2-klein-4b-mflux-q4` | Image generation and instruction edits (FLUX.2 klein), upscaling (SeedVR2), with `uv sync --extra imagegen`. See [docs/guides/IMAGE.md](docs/guides/IMAGE.md). |
| MiniMax-H3 | `MiniMaxAI/MiniMax-H3` (8-bit bundle) | Text-to-video **with stereo audio** on `/v1/videos` (create, poll, MP4; optional 4-8 step Turbo LoRA). MiniMax H3 Community License: not for the EU, UK, South Korea or US. See [docs/guides/VIDEO.md](docs/guides/VIDEO.md). |
| Text models from mlx-lm | | Tools, JSON schema and logprobs. |
| Speech to text: Whisper, Qwen3-ASR, Cohere Transcribe 2 and Transcribe 2 Nano | `CohereLabs/cohere-transcribe-2.0-nano` | `/v1/audio/transcriptions` through mlx-audio. A long clip runs in slices, so the main model keeps decoding meanwhile. Cohere Transcribe 2 covers 14 languages, detects the language and returns word times. |
| Fish Audio voice (you supply the checkpoints) | `realtime1-mini-atd`, `drama-3`, `realtime1-mini-thinker`, converted on this Mac | Turn detection, speech with voice cloning, and a chat model that hears. Fish Audio Community License: personal and research use free, no hosted service without Fish's licence. See [docs/guides/TRANSPORTS.md](docs/guides/TRANSPORTS.md). |

<!-- Uncomment only when live talk has passed its release checks and its guide exists; then drop "No live two-way talk yet" from the MiniCPM-o row and link the guide.
**Live talk (MiniCPM-o 5.5).** Talk while it listens, on `/v1/realtime`: interrupt it by voice, show it your camera or screen, and let it use tools while you go on talking. First version: Chinese and English, no WebRTC, no voice of your own, no echo cancellation (use headphones).
-->

Run `yunshu doctor -m <model>` to see whether a model fits in memory.
Per-family status is in [Model support](docs/guides/MODEL_SUPPORT.md).

## Performance

Qwen4-35B-A3B oQ4e, release 0.1.8, on an M5 Max with 128 GB. Median of 3 runs, one server per job.
Plain rows use Yunshu with speculation off and oMLX with speculation off. Splash 1.7.7 runs with its defaults, which include its DFlash2 drafter.
The last two columns are positive where Yunshu is better.

| Benchmark | Yunshu | oMLX | Splash | vs oMLX | vs Splash |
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

Yunshu is ahead of oMLX on warm TTFT and on decode after a 128K prompt, and behind on most other cells.
Splash is ahead of both on decode and memory. The full 18-cell table and the method are in the [0.1.8 changelog](CHANGELOG.md).
Other results and how to reproduce them: [Benchmarks](docs/BENCHMARKS.md).

## Documentation

- [Upgrading from 0.1.x](frontend/docs/getting-started/upgrade.mdx)
- [First run](docs/guides/FIRST_RUN.md), [Command line](docs/guides/CLI.md), [Clients](docs/guides/CLIENTS.md), [Troubleshooting](docs/guides/TROUBLESHOOTING.md)
- [Model support](docs/guides/MODEL_SUPPORT.md), [Inference features](docs/guides/INFERENCE.md), [Multimodal](docs/guides/MULTIMODAL.md)
- [API surface](docs/guides/API_SURFACE.md), [API extensions](docs/guides/API_EXTENSIONS.md), [API reference](docs/API.md)
- [Agent compatibility](docs/guides/AGENT_COMPAT.md), [Web search](docs/guides/WEB_SEARCH.md), [MCP](docs/guides/MCP.md)
- [Configuration](docs/CONFIGURATION.md), [Authentication and keys](docs/guides/AUTH_AND_KEYS.md), [Service](docs/guides/SERVICE.md)
- [Benchmarks](docs/BENCHMARKS.md), [Roadmap](docs/ROADMAP.md), [Changelog](CHANGELOG.md)
- [All docs and the feature index](docs/README.md)

## Contributing

Bug reports and pull requests are welcome. Read [CONTRIBUTING](CONTRIBUTING.md) first, and report security issues as described in [SECURITY](SECURITY.md).

To run from source:

```bash runnable
git clone https://github.com/YuhuanStudio/Yunshu.git && cd Yunshu
uv sync --extra vision
uv run yunshu serve -m <model>
```

## License and acknowledgements

Yunshu is licensed under Apache 2.0: [LICENSE](LICENSE).
It is built on [MLX](https://github.com/ml-explore/mlx), [mlx-lm](https://github.com/ml-explore/mlx-lm), [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) and [mlx-audio](https://github.com/Blaizzy/mlx-audio).
Code taken from other projects, such as [oMLX](https://github.com/jundot/omlx), keeps its notices in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md).
