<div align="center">

# Yunshu 雲樞

**One Mac, a whole AI workbench.**

Talk with it out loud, let an agent change your project, make a picture, keep the idea.
All of it at the same time, on models that run on your own computer.

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![CI](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml)

[Install](#install) · [What you can do](#what-you-can-do) · [For your other apps](#for-your-other-apps) · [Documentation](docs/README.md)

**English** · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/en/chat-dark.webp">
  <img src="docs/images/readme/en/chat-light.webp" alt="A conversation that looked things up, with its sources">
</picture>

</div>

## Why Yunshu

- **You can really talk to it.** It listens while it speaks. Cut in, show it your camera or your screen, and hand it work while you chat.
- **One Mac, many jobs.** An agent edits code and a picture is being made, and the answer you are waiting for still comes first. A model that does not fit is refused with the reason, and the Mac stays usable.
- **It gets quicker as you go.** Long conversations and agents go on from what was already computed.
- **It is yours.** No account and no usage tracking. Your phone and the other computers at home can use it too.

## What it is

Yunshu is one place for the work people do with AI, on a computer they own.

You install it and open it in the browser. There is a room for each kind of work: conversations, projects, agents, a studio, notes and groups of models. They share the same models, so a picture made in the studio can go into a conversation, and an answer can become a note or a task for an agent.

Underneath is an inference engine of its own, built for Apple Silicon. You can use it without the workbench: it speaks the APIs your other programs already know.

## Install

A Mac with Apple Silicon, macOS 15 or later, and [uv](https://docs.astral.sh/uv/). An M5-class Mac needs macOS 26.2 or later for its NAX kernels.

```bash runnable
uv tool install --python 3.13 "yunshu[vision]"     # or: brew install yuhuanstudio/tap/yunshu
yunshu pull mlx-community/Qwen3.5-9B-MLX-4bit
yunshu serve
```

Open <http://127.0.0.1:8100/console/> and write your first message, or press **Load** first. The model above suits a Mac with 16 GB or more. `yunshu doctor` checks your Mac, and `yunshu doctor -m <model>` says whether a model fits.

Speech, video with sound and voices need one more part: install `"yunshu[vision,audio]"` instead, and add `embeddings` for embeddings. Homebrew brings the part for chat and pictures you send. [All parts](frontend/docs/getting-started/install.mdx)

Coming from 0.1.x? Read [what changes](frontend/docs/getting-started/upgrade.mdx) first: this is a new application, and conversations kept in the old console's browser storage are not moved.

## What you can do

### Talk

Ask with pictures, documents, recordings and video, when the model takes them. Search the web and see the sources. Type `@` to say what to use for this message: a tool, a connected service, a note, a file, an agent. Edit, branch, and compare two models side by side.

Answers can be spoken while they are written.

**Talk out loud.** A conversation without a button: it listens while it speaks, you can cut in, show it your camera or your screen, and it keeps talking while a tool works. With one model that hears, sees and speaks, or with three you choose: one that listens, one that thinks, one that speaks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/en/live-dark.webp">
  <img src="docs/images/readme/en/live-light.webp" alt="Live talk: it listens while it speaks, with captions, and takes on work">
</picture>

### Give work to an agent

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/en/agent-dark.webp">
  <img src="docs/images/readme/en/agent-light.webp" alt="An agent shows its change before it writes the file">
</picture>

Claude Code, Codex, opencode and others start in a folder of yours, on a model running on your Mac. You see every step and every change, and they ask before they write or run something. You install the agent you want ([guide](frontend/docs/guides/console-agent.mdx)).

### Make things

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/en/studio-dark.webp">
  <img src="docs/images/readme/en/studio-light.webp" alt="The studio: a picture made from words">
</picture>

Pictures from words, changes to pictures, video with sound, speech, transcripts and the text in photographs. Everything you made is in one collection ([pictures](frontend/docs/guides/pictures.mdx), [video](docs/guides/VIDEO.md)).

Pictures need two more steps: install the `imagegen` extra, then run `yunshu install imagegen` ([how](frontend/docs/guides/pictures.mdx)).

### Keep it together

<table>
<tr>
<td width="50%">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/en/groups-dark.webp">
<img src="docs/images/readme/en/groups-light.webp" alt="A group: several models, each with a role, at one table">
</picture>
</td>
<td width="50%">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/en/notes-dark.webp">
<img src="docs/images/readme/en/notes-light.webp" alt="The graph of linked notes">
</picture>
</td>
</tr>
</table>

Projects hold a folder, instructions and their conversations. Notes link to each other. Groups put several models at one table, each with a role, and you decide who answers.

### On your phone

A phone and the other computers at home open it in a browser, with the microphone and the camera too ([how](frontend/docs/guides/https.mdx)).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/en/phone-chat-dark.webp">
    <img src="docs/images/readme/en/phone-chat-light.webp" alt="A conversation on a phone" width="38%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/en/phone-engine-dark.webp">
    <img src="docs/images/readme/en/phone-engine-light.webp" alt="The engine on a phone" width="38%">
  </picture>
</p>

### Connect your tools

Add MCP servers, on your Mac or on the web, with sign-in where they need one, and choose which tools may run without asking. Conversations and API requests use them; an agent can also ask your Mac to draw a picture or speak.

## For your other apps

The engine answers on `http://127.0.0.1:8000`. Programs written for OpenAI, Anthropic, Gemini, Ollama or LM Studio work without a change.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
r = client.chat.completions.create(model="mlx-community/Qwen3.5-9B-MLX-4bit", messages=[{"role": "user", "content": "Hello"}])
```

```bash runnable
yunshu launch claude      # or: codex, opencode
```

Text, vision, tools, JSON schema, embeddings, speech in and out, realtime voice, pictures and video: [API guide](frontend/docs/api/overview.mdx). Other computers at home can use it: start it with `--host 0.0.0.0` after you create a [key](frontend/docs/guides/auth-and-keys.mdx).

## How it is built

```mermaid
flowchart TB
  B["Your browser"] --> W["Workbench<br/>conversations, projects, agents, studio, notes, groups"]
  W --> S
  P["Your apps and agents"] --> S
  subgraph E["Engine process, port 8000"]
    S["Services: APIs, tools and MCP, web search, files, keys"] --> M["Engine: language, vision, speech, pictures, video<br/>scheduling, cache, memory (MLX, Metal)"]
  end
```

Two processes run on your Mac today: the workbench (port 8100) and the engine with its services (port 8000). The workbench stays up when the engine restarts. The engine runs alone on a Mac without a screen, and the workbench can use the engine of another Mac.

What the engine does that you notice:

- **It does not start over.** Long conversations and agents go on from a cache in memory and on disk.
- **Several things at once.** What you are waiting for goes before batches and jobs you marked *Can wait*.
- **It does not choke the Mac.** A model that does not fit is refused with the reason instead of filling the swap.
- **It guesses ahead.** On models that support it, several words are checked in one step.

Speed compared with others, with method and date, also where we are slower: [Benchmarks](frontend/docs/guides/benchmarks.mdx).

## Models

| What you want | Model | Download | Mac memory | Licence |
|---|---|---|---|---|
| Chat, documents and pictures | `mlx-community/Qwen3.5-9B-MLX-4bit` | 6 GB | 16 GB | Apache-2.0 |
| Stronger chat and agents | `Jundot/Qwen3.8-27B-oQ4e-mtp` | 16 GB | 32 GB | Apache-2.0 |
| Long agent work | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | 35 GB | 64 GB | Apache-2.0 |
| The largest we tune | `Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp` | 77 GB | 128 GB | Qwen community licence |
| Hears, sees and speaks ([converted on your Mac](frontend/docs/guides/minicpm-o.mdx)) | `openbmb/MiniCPM-o-5_5` | 73 GB | 64 GB | Apache-2.0 |
| Makes pictures | `filipstrand/Z-Image-Turbo-mflux-4bit` | 5.5 GB | 16 GB | Apache-2.0 |
| Makes video with sound | `appautomaton/minimax-h3-base-8bit-mlx` | 74 GB | see the [guide](docs/guides/VIDEO.md) | MiniMax H3: not for the EU, UK, South Korea or US |
| Writes down speech | `mlx-community/whisper-large-v3-mlx` | 3 GB | 16 GB | MIT |

The memory column is Yunshu's own estimate (`yunshu doctor -m`); the models were tested on a Mac with 128 GB.

Every model with what works and what does not: [Model support](frontend/docs/guides/model-support.mdx).

## Your data

Models run on your Mac. There is no account and no usage tracking, and diagnostics never contain what you wrote. Something leaves the machine only when you use what sends it: a model download, web search, a remote tool, an agent's own service, the update check. A model's page in the console also asks Hugging Face about the model's public name, unless you set `YUNSHU_HUB_LOOKUP=0`.

For now the conversations, notes and works you make in the browser are kept in that browser: use one browser, and export what must last.

## Where it is going

Data kept by Yunshu itself instead of the browser, a space of their own for each person of a household, models in the cloud beside the ones on your Mac, and a desktop app. [Roadmap](frontend/docs/developers/roadmap.mdx)

## Taking part

Bug reports and pull requests are welcome. Read [CONTRIBUTING](CONTRIBUTING.md) first, and report security issues as described in [SECURITY](SECURITY.md). Changes are listed in the [Changelog](CHANGELOG.md).

To run from source:

```bash runnable
git clone https://github.com/YuhuanStudio/Yunshu.git && cd Yunshu
uv sync --extra vision --extra audio
uv run yunshu serve -m <model>
```

Yunshu is licensed under Apache 2.0: [LICENSE](LICENSE). It is built on [MLX](https://github.com/ml-explore/mlx), [mlx-lm](https://github.com/ml-explore/mlx-lm), [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) and [mlx-audio](https://github.com/Blaizzy/mlx-audio). Code taken from other projects, such as [oMLX](https://github.com/jundot/omlx), keeps its notices in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md).
