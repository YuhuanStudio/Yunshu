<div align="center">

# Yunshu

**A home AI workstation for Apple Silicon.**

One local process on your Mac, running on-device via MLX: chat and vision models, speech, embeddings
and images behind OpenAI, Anthropic, Gemini, Ollama, MCP and Realtime APIs, plus a local web console.
Built for low latency: fast first token, speculative decode, and prefix reuse that skips work
you already paid for. Every request runs on one serving path, the round driver, so concurrent requests share a decode
batch instead of queueing. **Qwen3.8-27B**, **Qwen3.8-Flash-Next** and the official **Qwen4-35B-A3B** are the first-tier tuned models;
developed and measured first on an M5 Max with 128 GB.

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![CI](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/YuhuanStudio/Yunshu/actions/workflows/ci.yml)

**English** · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md)

</div>

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/en/overview-dark.webp">
  <img src="docs/images/console/en/overview-light.webp" alt="Yunshu console overview: live request phases, tok/s, prefix-cache hits">
</picture>


## Highlights

- **One serving path.** Every model, vision or text-only, is a set of rows on the round driver: each request prefills on
  its own caches, then joins a shared decode batch with per-row sampling, prefix cache, speculation and media input.
  Per-family code lives in declared architecture packages built from shared blocks, and
  [ARCHITECTURES](docs/ARCHITECTURES.md) is generated from those declarations. [Round driver guide](docs/guides/ROUND_DRIVER.md).
- **Qwen4-35B-A3B, first-class.** The official `qwen4_moe` checkpoint is served from day one, including 1M-token
  conversations; the [0.1.8 changelog](CHANGELOG.md) compares it with oMLX and Splash on the same machine and lists the cells
  where Yunshu is still behind.
- **Speculative decoding as a user choice.** MTP head, DFlash2 drafter or off (`YUNSHU_DRAFT`); `yunshu tune spec` measures
  them on your model and prompts and can save the fastest. Drafting works for concurrent rows. Verify kernels are row-invariant
  where that costs nothing.
- **A quality gate, not bit identity.** A change ships when `yunshu-verify quality` passes: per-token KLD, regret and top-1
  against an fp32 reference, paired with the base on every serving path. Lossy options (KV precision, weight quantization)
  are explicit settings with a lossless default. [Verification](docs/guides/VERIFICATION.md).
- **Prefix cache for hybrid and windowed models.** Exact checkpoints for attention + GatedDeltaNet models and for
  windowed / compressed caches (Gemma 4, DeepSeek-V4), in RAM and on SSD, surviving restarts; optional extra storage tiers.
  Follow-up turns resume from the previous reply's cache.
- **The full API on the fast path.** Tools, JSON schema, stop, logprobs, reasoning, cancellation, across OpenAI Chat /
  Responses, Anthropic Messages, Gemini and Ollama; MCP and Realtime on the same server.
- **Memory is accounted for.** A request waits while the host has no headroom for its KV and prefill workspace; a model or
  prompt that cannot fit is refused with the reason instead of swapping. MoE expert streaming keeps part of a large model on SSD.
- **Typed decisions** — `/v1/decisions` answers yes/no, choice and score questions with calibrated
  probabilities in one forward pass of a decision checkpoint, without generating text.
- **Native coding-agent support** — Claude Code, Codex and opencode work through their own APIs,
  including server-side web search / fetch and MCP.
- **Local and private** — no usage analytics; diagnostics never contain prompts.
- **A real console** — a local web console with live request phases (queued, prefill with cache-hit
  segments, decode), request history, logs, models (one card per loaded model), cache, a playground, API keys with per-key quotas,
  settings (including a CORS editor), a verification (`#/qa`) page and host power / clock / temperature, plus a floating status
  island. [Console guide](docs/CONSOLE.md).
- **Web search with citations**, **evals and stored completions**, **host telemetry** and **multiple API keys** — see the
  [web search](docs/guides/WEB_SEARCH.md), [evals](docs/guides/EVALS.md), [telemetry](docs/guides/TELEMETRY.md) and
  [keys](docs/guides/AUTH_AND_KEYS.md) guides.
- **MoE expert streaming** — keep part of a MoE model's routed experts on disk and read them on demand, trading speed for resident memory (zero-config residency). [Guide](docs/guides/EXPERT_STREAMING.md).

## Capabilities

Everything Yunshu serves, grouped. Each row links to the guide with an example and the limits; items marked partial or experimental say so. The same list is machine-readable in [`docs/feature_index.json`](docs/feature_index.json).

**Inference**

| Capability | What it does |
|---|---|
| [Speculative decoding](docs/guides/INFERENCE.md) | DFlash2, MTP and prompt-copy drafting with row-invariant verify kernels; the drafter is a user setting (`YUNSHU_DRAFT`, `yunshu tune spec`); greedy output matched speculation off on the release verification cells |
| [Text-model speculation](docs/guides/INFERENCE.md) | n-gram / suffix drafting for mlx-lm models and the round driver's generic layer, per request (`spec_decode`) or by default (`YUNSHU_NGRAM_DEFAULT`); Gemma 4 assistant and draft-LM drafters are opt-in (`YUNSHU_GEMMA4_ASSISTANT`, `YUNSHU_DRAFT_MODEL`) |
| [Generic-layer speculation](docs/guides/ROUND_DRIVER.md) | row-invariant decode windows on the generic layer (`hc_rows`, `window_rows`, `window_ssm`): a window's logits equal one-token decode bit for bit where measured (DeepSeek-V4-Flash code, Gemma 4 E2B, Qwen2.5-7B, a tiny random-weight Nemotron-H-style model); the GLM-5.3 MTP head and DeepSeek-V4 DSpark head are opt-in (`YUNSHU_GENERIC_HEAD`, experimental) |
| [Prefix cache (APC)](docs/guides/KV_CACHE_MATRIX.md) | exact hybrid checkpoints in RAM, SSD and optional storage tiers; image and audio keys |
| [Structured output](docs/guides/INFERENCE.md) | JSON schema, regex, choice and grammar enforced during decoding, including tool arguments |
| [Lossy memory options](docs/guides/INFERENCE.md) | KV precision (`YUNSHU_KV_PRECISION`: int8 on every layer, auto / q2 / q3 / q4 on text checkpoints), compressed WARM tier and load-time quantization; off by default |
| [Large MoE loading (partial)](docs/guides/INFERENCE.md) | bits and group size derived from tensor shapes for community DeepSeek-V4-Flash packs; fit check before loading |
| [MoE expert streaming (experimental)](docs/guides/EXPERT_STREAMING.md) | keep part of each MoE layer's routed experts resident and read the rest from the checkpoint on demand; optional lossy cold-expert pruning, off by default |
| [Long context with YaRN](docs/guides/YARN.md) | `YUNSHU_YARN_FACTOR` extends a Qwen3.5-family checkpoint's rope range at load; a quality option, off by default |
| [Memory admission](docs/guides/ROUND_DRIVER.md) | a request waits while the host has no headroom for its KV and prefill workspace; the prefix cache sheds to SSD under pressure; the held reason is reported per request; every engine returns what it keeps only for its next request when idle (`idle` in `GET /v1/yunshu/memory`); a non-LLM request held 120 s behind running work is refused with `503 memory_busy` and `Retry-After`, and verdicts are counted in `admission` |
| [Neural Engine FFN split (experimental, lossy)](docs/guides/ANE_FFN_SPLIT.md) | opt-in W8A8 share of each dense FFN layer on the Apple Neural Engine beside the GPU during 27B prefill (Splash scheme); measurements in the guide |
| [Round driver](docs/guides/ROUND_DRIVER.md) | every mlx-vlm model is served here; multi-row speculative decoding for Qwen3.5-family models (dense and MoE) and Qwen3.8-Flash-Next: concurrent requests draft too (MTP chains, DFlash2 trees, and prompt-copy chains on dense and MoE Qwen3.5 DFlash rows and Flash-Next MTP / DFlash rows; MoE identity is not yet measured on a real checkpoint), spec on equals spec off |
| [Model support](docs/guides/MODEL_SUPPORT.md) | what is tuned, generic and validated, per family; checkpoints no engine can serve (diffusion language models, flat-layout image checkpoints) are refused at load with the reason |
| [Model family bring-up](docs/guides/MODEL_BRINGUP.md) | step by step for a new family on the round driver and arch packages: aliases, manifest, caches, tool formats, drafters, memory, acceptance checklist |
| [Follow-up turns](docs/guides/INFERENCE.md) | a follow-up resumes from the previous reply's decode cache (`YUNSHU_NEXT_TURN_PREFILL=decode`, default; may differ numerically from a cold re-prefill); `exact` is the bit-identical re-prefill; `stride` rehearses the reply into APC checkpoints |
| [Multi-row speculation](docs/guides/ROUND_DRIVER.md) | Every request is a round-driver row; on Qwen3.5-family and Flash-Next models concurrent rows draft too (MTP chains, DFlash2 drafts sharing a verify budget) |
| [Orphan adoption](docs/guides/INFERENCE.md) | A generation whose client timed out is kept for 120 s; the identical retry (streaming or not) attaches to it instead of recomputing |

**APIs**

| Capability | What it does |
|---|---|
| [OpenAI API](docs/guides/API_SURFACE.md) | Chat, Completions, Responses (HTTP and WebSocket), Embeddings, Models, Files, Batches, Conversations |
| [Anthropic API](docs/guides/API_SURFACE.md) | Messages, count_tokens, batches, thinking, tools, cache_control, documents and citations |
| [Ollama API](docs/guides/API_SURFACE.md) | /api/chat, /api/generate and native model management (pull, copy, delete, show) |
| [Gemini API](docs/guides/GEMINI_OLLAMA.md) | generateContent, streamGenerateContent (SSE), countTokens, models; works with the `google-genai` SDK |
| [Responses extras](docs/guides/API_SURFACE.md) | client-executed computer tool, conversations, compaction, previous_response_id (the in-memory store is capped by `YUNSHU_RESPONSES_STORE_MAX_BYTES`) |
| [Stored chat completions](docs/guides/API_SURFACE.md) | store: true, then list, retrieve, update, delete and list messages |
| [Evals](docs/guides/EVALS.md) | OpenAI Evals API with string-check, similarity and local model graders |
| [Typed decisions](docs/guides/DECISIONS.md) | yes/no, choice and score answers with probabilities in one forward pass, no text generation |
| [Batches, Files and tokenizer](docs/guides/API_SURFACE.md) | OpenAI and Anthropic batches, Files API, tokenize / detokenize / apply-template / props |
| [Transports](docs/guides/TRANSPORTS.md) | SSE, WebSocket streams, Unix socket, HTTP/2, optional WebRTC |
| [Yunshu extensions](docs/guides/API_EXTENSIONS.md) | request ids, live phases, prefill progress, cancel, deadlines, x_yunshu stats, warmup, memory units |
| [Prompt-caching APIs](docs/guides/PROMPT_CACHING_APIS.md) | cache_control and cached-token accounting across the three dialects |

**Agents & tools**

| Capability | What it does |
|---|---|
| [Coding agents](docs/guides/AGENT_COMPAT.md) | Claude Code, Codex and opencode through their own APIs; `yunshu launch` |
| [Web search and fetch](docs/guides/WEB_SEARCH.md) | server-side web_search / web_fetch with citations; DuckDuckGo, Wikipedia, SearXNG, Tavily, Serper, Perplexity |
| [Code execution](docs/guides/CODE_EXECUTION.md) | Anthropic code_execution (bash, text editor, Python REPL, programmatic tool calling), OpenAI code_interpreter, shell and /v1/containers run locally inside the sandbox-runtime; opt-in, no network by default |
| [Tavily-compatible API](docs/guides/TAVILY.md) | search, extract, crawl, map, research and MCP, with provider health backoff |
| [MCP](docs/guides/MCP.md) | native MCP endpoint, and remote MCP servers named in a request |
| [Client setup](docs/guides/CLIENTS.md) | curl, OpenAI and Anthropic SDKs, Open WebUI |
| [Qualified auxiliary scheduling](docs/guides/AUXILIARY_SCHEDULING.md) | Captured opencode titles yield to interactive turns; unknown requests keep normal priority |

**Multimodal**

| Capability | What it does |
|---|---|
| [Image, audio and video input](docs/guides/MULTIMODAL.md) | mlx-vlm models take media in Chat, Responses and Messages; media enters the cache key |
| [Speech-to-speech (partial)](docs/guides/MULTIMODAL.md) | Qwen3-Omni native speech; repeated-image and audio APC have scoped parity receipts; combined image+audio reuse is unverified |
| [Realtime voice](docs/guides/MULTIMODAL.md) | WebSocket and optional WebRTC, server VAD, barge-in, ephemeral client secrets, local voices |
| [Speech to text, text to speech](docs/guides/MULTIMODAL.md) | transcriptions, translations, speech and voices |
| [OCR and image generation](docs/guides/MULTIMODAL.md) | GLM-OCR text extraction on the VLM round driver; image generations, edits and variations |
| [Embeddings, rerank, score, classify](docs/guides/MULTIMODAL.md) | text and multimodal embeddings, cross-encoder rerank, trained classification heads |

**Operations & console**

| Capability | What it does |
|---|---|
| [Prepare for faster cold starts](docs/guides/MODEL_SUPPORT.md) | `yunshu prepare <model>` repacks Flash-Next's n-gram table once (about 32 GB, a few minutes, lossless; free disk checked first, resumable, `--remove` undoes it); the server then uses it automatically (measured numbers in the [changelog](CHANGELOG.md)). The same job runs from the model page in the console |
| [Web console](docs/CONSOLE.md) | live request phases, history, logs, models, downloads, cache, playground, keys, settings, status island |
| [Console process](docs/CONSOLE.md) | the console runs apart from the engine (port 8100): usable while the engine is down, recorded history and request log, outage gaps |
| [Console follows engines](docs/CONSOLE.md) | `yunshu console --engine auto` finds Yunshu engines on local ports and follows the newest; pin one from the status island; history keeps each engine start as its own session |
| [API keys and quotas](docs/guides/AUTH_AND_KEYS.md) | several keys with scopes, expiry, per-key usage and daily quotas |
| [Settings and CORS editor](docs/guides/AUTH_AND_KEYS.md) | write engine settings (restart-required ones prompt) and edit CORS from the console or API |
| [Host telemetry](docs/guides/TELEMETRY.md) | power, GPU clock, temperatures, thermal and memory pressure, per-request energy estimate, Prometheus |
| [Command line](docs/guides/CLI.md) | setup, doctor, models list/pull/rm/show, top, service, completions and inference commands |
| [Quality gate](docs/guides/VERIFICATION.md) | `yunshu-verify quality <model> --base REF --cand REF`: per-token KLD, regret and top-1 against an fp32 reference, paired with the base on prefill, decode, concurrent rows, spec windows, chunked prefill, APC restore and long context; PASS / FAIL / INCONCLUSIVE |
| [Console verification page](docs/CONSOLE.md) | `#/qa`: recent verification runs, non-green cells with reasons and coverage per kind, read-only from the result store |
| [Speculation mode tuning](docs/guides/CLI.md) | `yunshu tune spec <model>` times spec off, the MTP head and a DFlash2 drafter on 1 and several rows; `--write` saves the winner as `YUNSHU_DRAFT` |
| [Login service](docs/guides/SERVICE.md) | launchd agent, restart and logs |
| [Configuration](docs/CONFIGURATION.md) | one settings registry: environment, TOML file or `--set` |
| [Security](docs/guides/AUTH_AND_KEYS.md) | auth token, CORS credentials rule, redirect header stripping, secret redaction, SSRF guard |
| [First run and troubleshooting](docs/guides/FIRST_RUN.md) | install, choose a model, readiness checks, fixes |
| [Benchmarks and accuracy](docs/BENCHMARKS.md) | where each number comes from, how to reproduce it, accuracy gates |
| [Model lifecycle controls](docs/CONSOLE.md) | Authenticated load/download cancellation, local and Hugging Face snapshot registration, and unload impact |


## Quickstart

For model selection, external storage, readiness checks and upgrades, follow the [first-run guide](docs/guides/FIRST_RUN.md).

Apple Silicon, macOS 14+ (an M5-class Mac needs macOS 26.2+ for its NAX matrix-unit kernels; on an older macOS Yunshu runs without them and logs `NAX disabled: macOS 26.2+ required` at startup), Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash runnable
uv tool install --python 3.13 "yunshu[vision]"      # or: brew install yuhuanstudio/tap/yunshu
yunshu doctor                                   # checks this Mac and says how to fix problems
yunshu pull mlx-community/Qwen3.5-9B-MLX-4bit
yunshu serve -m mlx-community/Qwen3.5-9B-MLX-4bit
```

These install the latest stable release. Pushes to `main` between releases may publish a pre-release
`X.Y.Z.devN` to PyPI; add `--prerelease allow` (`pip install --pre`) to get one.

The server listens on `http://127.0.0.1:8000`. Any OpenAI or Anthropic client works unchanged:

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

Models live in `~/.yunshu/models` (`yunshu config set models_dir PATH` selects the directory for future downloads; it does not move existing weights);
`serve -m org/name` also finds the Hugging Face cache and downloads only if needed.
`yunshu service install -m <model>` runs the server at login.

### Local console

The local web console shows what the engine is doing and manages it, in English, Traditional Chinese
or Simplified Chinese. It runs as its own light process (`yunshu console`; it never loads MLX) that
`yunshu serve` starts next to the engine, on port 8100. It serves the console and the docs, proxies the
engine API on one origin, and records the history, so it stays usable, and keeps recording, while the
engine restarts or crashes. It ships inside the `yunshu` package (pip, uv tool and Homebrew installs
alike), so there is nothing to build:

```bash runnable
yunshu serve -m <model>
open http://127.0.0.1:8100/console/
yunshu console --engine http://mac-studio.local:8000
```

- **Overview** — live request phases, prefill and decode tok/s, prefix-cache hit segments inside the
  prefill bar, time to first token, Metal memory, host power, clock and temperature.
- **Requests** and **Logs** — latency distribution (cold and warm), speculative acceptance, request
  history, cancel; a redacted live log with search and download.
- **Diagnostics** — resource readouts, health checks, a Realtime probe and the support bundle.
- **Models**, **Downloads**, **Cache** — load, unload, warm up and fit-check models, pull from Hugging
  Face with progress, and inspect or clear the RAM / WARM / SSD prefix-cache tiers.
- **Playground** and **API access** — stream a chat with reasoning, compare, view the code; paste-ready
  setup for Claude Code, Codex, opencode, the SDKs and curl.
- **Keys** and **Settings** — API keys with quotas and usage, every engine setting (restart-required
  ones prompt), and a CORS editor.
- **History that outlives the engine** — the console process samples the engine once a second (1 s
  resolution for an hour, 10 s for a day, 1 min for 30 days) and keeps the request log (metadata only), so
  charts and request lists backfill on open, engine outages show as gaps, and nothing depends on a browser
  having been open. When the engine is down the console says so, keeps the docs, settings and last data,
  and reconnects by itself.
- A floating **status island** follows you across pages, and the layout works on a phone.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/en/requests-dark.webp">
  <img src="docs/images/console/en/requests-light.webp" alt="Requests and latency distribution">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/en/playground-dark.webp">
  <img src="docs/images/console/en/playground-light.webp" alt="Playground streaming a reply">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/console/en/keys-dark.webp">
  <img src="docs/images/console/en/keys-light.webp" alt="API keys with quotas and usage">
</picture>

<img src="docs/images/console/en/mobile-overview-dark.webp" alt="Console on a phone" width="260">

Full page-by-page tour with screenshots: [Console guide](docs/CONSOLE.md).

### Qwen3.8-27B

```bash runnable
yunshu pull Jundot/Qwen3.8-27B-oQ4e-mtp
yunshu pull incoai/Qwen3.8-27B-DFlash2          # optional drafter, picked up automatically
yunshu serve -m Jundot/Qwen3.8-27B-oQ4e-mtp
```

With the drafter installed the startup log says `Speculative decoding: dflash`; without it the
model's own MTP head drafts. `yunshu doctor -m <model>` reports the selected path and whether the
model fits this Mac's memory.

### Qwen4-35B-A3B (official release)

```bash runnable
yunshu pull mlx-community/Qwen4-35B-A3B-oQ4e-mtp      # 35 GB on disk
yunshu serve -m mlx-community/Qwen4-35B-A3B-oQ4e-mtp
```

The official Qwen4 release (`qwen4_moe`) is the Flash-Next architecture, so it runs on the same layer, kernels, MTP
speculation and exact prefix cache. Its tokenizer and chat protocol are remote code upstream; Yunshu builds the tokenizer from
the checkpoint's `tiktoken.model` and renders the official Python chat protocol itself, so no `--trust-remote-code` is needed.
Images work; the DFlash2 drafter and the dense `qwen4` variant are not supported yet.

### Qwen3.8-Flash-Next

```bash runnable
yunshu pull Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp      # 77 GB on disk; needs a large-memory Mac
yunshu serve -m Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp
yunshu prepare Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp   # optional one-time repack for faster cold starts
```

`yunshu doctor -m <model>` reports whether it fits this Mac. Sizes and the memory layout are in
[Model support](docs/guides/MODEL_SUPPORT.md).

### From source

```bash runnable
git clone https://github.com/YuhuanStudio/Yunshu.git && cd Yunshu
uv sync --extra vision
uv run yunshu serve -m <model>
```

To work on the console itself, run `pnpm install && pnpm dev` in `frontend/` (see the [console guide](docs/CONSOLE.md#developing-the-console)).

## How it works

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

All GPU work runs on a single MLX thread, so requests never fight over the GPU. Each response
returns as soon as its own generation ends.

**The round driver.** Every request is a row. A row prefills on its own single-row caches, then joins the decode batch
(shared slot buffers); one step is one forward of one kind, either a decode step over every decoding row's window or a
prefill step over waiting prompts' chunks, and the two alternate while rows decode and prompts wait. Four model layers
sit under it: the packed Qwen3.5 layer, the packed Flash-Next (Qwen4) layer, a dense text layer, and a generic layer
that calls the model's own upstream forward once per decoding row, so a request's output does not depend on its
neighbours. Each architecture package under `python/yunshu_engine/arch/` declares its features, aliases and
drafters as data, and the pieces it shares with other families (attention, MLP, GatedDeltaNet, KV, heads) are blocks in
`python/yunshu_engine/blocks/`. Details: [Round driver](docs/guides/ROUND_DRIVER.md), [Architectures](docs/ARCHITECTURES.md).

**The quality gate.** Since 0.1.8 a change ships when `yunshu-verify quality` is PASS (per-token KLD, regret and top-1
against an fp32 reference, paired against the base with a block bootstrap, judged against the envelope of arithmetic-only
variants of the base), not when outputs are bit-identical. Row-invariant kernels are kept where they cost nothing.
[Verification](docs/guides/VERIFICATION.md).

### Speculative decoding

For Qwen3.5-family and Flash-Next models every request is a row of the round driver, and rows draft
together, alone or among others:

- **DFlash2** — a separate block drafter proposes several tokens per round; used automatically when
  a matching drafter is installed.
- **MTP** — the checkpoint's own multi-token-prediction head; the fallback when no drafter is present.
- **Prompt-copy drafting** — when the output starts repeating text from the prompt (code edits,
  quoting tool results, multi-turn agents), the drafter proposes the continuation of that earlier text
  and verifies it in the same pass (`YUNSHU_SPEC_COPY_ROWS`, default 32 rows; `0` turns it off). One shared block
  serves Qwen3.5 MTP / DFlash rows, Flash-Next MTP / DFlash rows (copy runs of up to 7 tokens) and the n-gram rows of
  the dense and generic layers.

Decode and verify matmuls on the packed layers use **row-invariant kernels**: a token's arithmetic does not
depend on which other rows share the step, so greedy output with speculation on matched speculation off on the release
verification cells. The ship gate is the quality gate above. Choose the drafter with `YUNSHU_DRAFT` (`mtp`, `off`, or a
drafter path); `yunshu tune spec <model>` measures the options on your hardware and `--write` saves the fastest.

### Prefix cache (APC)

Qwen3.5-family models mix attention layers with recurrent GatedDeltaNet layers. A recurrent state
cannot be cut back to an earlier token the way a KV cache can, so ordinary prefix caching does not
work. Yunshu stores **exact checkpoints** (KV plus recurrent state) at prefix boundaries, keyed by
the text tokens and by image pixels / audio features, so a cache hit produces exactly what a cold
prefill would.

| Tier | Where | Default |
|---|---|---|
| HOT | ready-to-use arrays in RAM | on, sized from free memory (`YUNSHU_APC_MEMORY_GB`) |
| WARM | compressed in RAM (lossless zstd, or lossy int8 / int4) | off (`YUNSHU_APC_WARM`) |
| SSD | `~/.yunshu/cache/apc`, one global disk budget with a free-space reserve, survives restarts (each checkpoint is written as it is stored, `YUNSHU_APC_PERSIST=store`) | on (`YUNSHU_APC_DISK`, `_DIR`, `_GB`) |
| Storage tiers | external SSD, HDD, NAS (`YUNSHU_APC_DISK_TIERS`) | off; each volume's speed is measured and it is used only when restoring beats recomputing |

Repeated or edited long prompts, multi-turn chats and agent loops restore from the nearest
checkpoint instead of prefilling again. In VLM chats, a follow-up turn reuses the decode cache of the reply it continues
(`YUNSHU_NEXT_TURN_PREFILL`, default `decode`). When a conversation grows, older checkpoints of the same
conversation are replaced rather than piling up. `yunshu cache status` and `yunshu cache gc` show
and clean the SSD caches.
On the qualified 27B / M5 Max path prefill is split-invariant by default: checkpoints sit on absolute
64-token boundaries, so a cached or rehearsed prefix gives the same tokens as a cold prefill
([details](docs/guides/INFERENCE.md#split-invariant-prefill-and-idle-keep-warm)). Tight hosts: set
`YUNSHU_APC_MEMORY_GB=4` and `YUNSHU_PREFILL_BUFFER_CACHE_GB=1` (27B peak 37.2 -> 31.5 GiB, release gate 2026-10-08); 128 GB hosts keep the defaults.
The engine never admits work into swap: a request without memory headroom waits in the queue (reason in `x_yunshu`), APC RAM is shed under pressure, and a model that cannot fit is refused at load ([details](frontend/docs/internals/memory.mdx)).

### Structured output

JSON schema, JSON object, regex and grammar constraints are enforced during decoding (llguidance by
default), including tool-call arguments. Unsupported schema constructs are rejected with an error
instead of being silently ignored.

## API compatibility

| API | Routes |
|---|---|
| OpenAI | `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (HTTP and WebSocket), `/v1/embeddings`, `/v1/models`, `/v1/audio/*`, `/v1/images/*`, `/v1/realtime`, `/v1/files`, `/v1/batches` |
| Anthropic | `/v1/messages` (thinking, tools, `cache_control`, server tools `web_search` / `web_fetch`, `mcp_servers`), `/v1/messages/count_tokens`, `/v1/messages/batches`, Files |
| Ollama | `/api/chat`, `/api/generate` and the model routes |
| Gemini | `/v1beta/models/{model}:generateContent`, `:streamGenerateContent`, `:countTokens`, `/v1beta/models` |
| MCP | `/v1/mcp` (server), plus remote MCP servers named in a request |
| Yunshu extensions | live request phases (`/v1/requests`), cancel by request id, warmup, deadlines, queue headers, prefill progress in streams, `/v1/yunshu/status` |

Parameters covered on chat: `tools` / `tool_choice` / `parallel_tool_calls`, `response_format`
(`json_object`, strict `json_schema`), `stop`, `logprobs` / `top_logprobs` (also streamed), `n`,
`seed`, penalties, `logit_bias`, `reasoning_effort` (reasoning returned separately), streaming with
usage, and cached-token counts in `usage`. Errors use each API's own error shape. Extensions are
namespaced (`x_yunshu`, `X-Yunshu-*`), so the official SDKs ignore them. The full matrix, with how
each row was verified, is in [API surface](docs/guides/API_SURFACE.md).

### Typed decisions

`POST /v1/decisions` (and the System One wire format, `/v1/systemone`) asks a decision checkpoint
predicate, choice and ordinal-score questions about text or images. One forward pass returns typed
answers with probabilities; no tokens are generated, and a non-finite result is a refusal, never a
made-up probability. Supported today: Cloudflare Clef / Clef-flash MLX checkpoints. Other decision-head
families (OpenJev, Laya, D1) are not loaded yet.

```python
decision = client.decisions.create(
    model="abenzerps/Clef-MLX",
    input="The customer asks for a refund after a broken delivery.",
    questions=[{"type": "choice", "name": "route", "instructions": "Choose the support team.",
                "choices": [{"value": "support"}, {"value": "sales"}]}],
)
print(decision.answers)  # typed value, confidence, every option's probability
```

[Decisions](docs/guides/DECISIONS.md), [Evals](docs/guides/EVALS.md), [web search](docs/guides/WEB_SEARCH.md) and [Tavily API](docs/guides/TAVILY.md)

## Coding agents

```bash runnable
yunshu launch claude      # or: codex, opencode
```

`yunshu launch` reads the served model's card (context window, output limit, reasoning levels), then
starts the agent pointed at Yunshu. Codex (`~/.codex/config.toml` plus a model catalog), opencode
(`~/.config/opencode/opencode.json`) and Pi get their config files written (the old file is backed up).
Claude Code gets environment variables only (nothing under `~/.claude` is written), plus a status line
showing live prefill progress, decode speed and cache hits unless you have your own.
`yunshu launch claude --dry-run` prints what would be set; `yunshu launch list` shows what is installed.

- **Claude Code** — Messages API with streaming, thinking, `count_tokens` for `/context`, model
  discovery, and its WebSearch tool, which Yunshu runs server-side.
- **Codex** — Responses API with reasoning items, function calls, local compaction and `web_search`.
- **opencode** — Chat Completions with tools and usage.
- **Pi** — configured by `yunshu launch pi`.

Server-side web search defaults to best-effort DuckDuckGo HTML and Wikipedia; queries leave the machine.
`YUNSHU_WEB_SEARCH_PROVIDER=none` disables it. Auto metasearch runs configured keyed providers in parallel with the keyless sources;
SearXNG is optional. MCP servers named in a request are connected by the gateway. What each agent calls and how it was checked is in
[Agent compatibility](docs/guides/AGENT_COMPAT.md).

## Performance

**Qwen4-35B-A3B oQ4e, release 0.1.8** (same M5 Max 128 GB for all engines; checkpoint `Qwen4-35B-A3B-oQ4e-mtp`; Yunshu
`e42118d65`, oMLX main `3cd3ec7c`, Splash 1.7.7 run with its defaults, which include its DFlash2 drafter; median of 3 reps, one server per job; plain rows
are Yunshu `YUNSHU_DRAFT=off` and oMLX with speculation off; the last two columns are positive where Yunshu is better):

| cell | Yunshu | oMLX | Splash | vs oMLX | vs Splash |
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

Not yet within single-digit percent of oMLX: decode after an 8K prompt (-12.0 %) and cold TTFT at 128K (-21.3 %). Behind oMLX
by 2 to 10 %: plain and MTP decode, concurrent rows, decode after 32K, cold TTFT up to 32K and peak memory. Ahead of oMLX:
warm TTFT (about 3x) and decode after 128K. Splash is ahead of both on decode and memory in every cell. The full table (18 cells)
and the method are in the [0.1.8 changelog](CHANGELOG.md); these gaps go to the next version.

**Qwen3.8-27B, dated baseline** (release 0.1.7 data, not current standings): full comparison 2026-11-04 to 11-08 · M5 Max 128 GB · Qwen3.8-27B 4-bit · code prompt, 512 output tokens · greedy · medians of 2-3 reps. Yunshu 0.1.7.dev0 (round driver). Competitors: Splash 1.5.0, llama.cpp b12061, oMLX 0.7.3, mlx-lm / mlx-vlm servers, mlx-serve, and two versions of one other engine (competitor A 1.1.8 / 1.2.1).

| Context | Yunshu decode tok/s | Best competitor decode tok/s | Yunshu cold / warm / follow-up TTFT s | Best competitor follow-up TTFT s |
|---|---|---|---|---|
| 32K | 191.2 | 238.7 (competitor A 1.1.8) | 32.85 / 0.044 / 1.022 | 0.433 (llama.cpp b12061) |
| 64K | 107.5 | 122.7 (competitor A 1.1.8) | 74.67 / 0.140 / 0.473 | 0.182 (competitor A 1.1.8) |
| 128K | 80.9 | 96.5 (competitor A 1.1.8) | 186.82 / 0.273 / 0.583 | 0.318 (competitor A 1.1.8) |

Competitor A leads 27B decode at every depth (Yunshu −12 to −20 %; prose prompts −15 to −16 %). Splash has lower cold TTFT at 32K and 64K (30.6 / 73.1 s); Yunshu is lower at 128K. Yunshu has the lowest warm TTFT at 32K; Splash is lower at 64K and 128K (0.108 / 0.148 s). Follow-up TTFT loses at every depth. Competitor versions have moved since this run. Later Yunshu-only measurements are in [PERF_TREND](docs/reports/PERF_TREND.md); in 0.1.8, with follow-up turns resuming in place from the reply's cache, a 32K follow-up TTFT on Qwen3.8-27B went from 0.192 s to 0.14 s and an exact retry from 2.95 s to 0.05 s (paired runs, not part of the comparison). Many Yunshu cells ran an unplanned third rep and fail that audit check only; Kapitsa is excluded (its binary changed during the run). One prompt per depth; no general ranking.

Other measured 0.1.8 changes (details in the changelog): Qwen4 decode at 128K 33.0 → 47.95 tok/s; GLM-5.3 32K follow-up TTFT 80.3 → 2.9 s;
DeepSeek-V4-Flash 32K follow-up 104.7 → 2.1 s; Gemma 4 E4B 8 concurrent rows 53.0 → 172.8 tok/s; Qwen3.5-35B MoE with its MTP head 8K code
84.3 → 133.3 tok/s.

[Evidence and limits](docs/BENCHMARKS.md#where-yunshu-stands); [0.1.5 history](docs/reports/RELEASE_015_BENCHMARKS.md).

## Models

First-tier (tuned, full comparisons): **Qwen3.8-27B**, **Qwen3.8-Flash-Next** and the official **Qwen4-35B-A3B**. Everything else runs on the generic paths below; per-family status is in [Model support](docs/guides/MODEL_SUPPORT.md).

| Models | Serving path |
|---|---|
| Qwen3.5 / 3.6 / 3.8 family (Qwen3.8-27B tuned first) | Round driver (packed Qwen3.5 layer) with prefix cache and MTP / DFlash2 speculation; Qwen3.5-35B MoE drafts with its native MTP head |
| Qwen3.8-Flash-Next and Qwen4-35B-A3B | Round driver (packed Flash-Next layer) with prefix cache, MTP, DFlash2 drafting and the QSA sparse-attention cache; `yunshu prepare` repacks the n-gram table for faster cold starts |
| GLM-5.3 / GLM-5.3-Flash, DeepSeek-V4-Flash | Generic layer on large-memory Macs: measured memory admission, prefix cache for windowed / compressed / pooled caches, optional MoE expert streaming and opt-in checkpoint heads (`YUNSHU_GENERIC_HEAD`, experimental) |
| Other mlx-vlm models (Gemma, Qwen-VL, Qwen-Omni, Inkling-2-Mini, …) | Same round driver (generic layer: one upstream call per decoding row, concurrent rows in lockstep where the family allows, so a request's output does not depend on other requests); no drafter by default: n-gram / suffix drafting for requests with `spec_decode` or with `YUNSHU_NGRAM_DEFAULT=1`, a Gemma 4 assistant or draft LM (`YUNSHU_GEMMA4_ASSISTANT`, `YUNSHU_DRAFT_MODEL`); images, audio and video input where the model supports them; prefix cache where the cache layout allows |
| Text-only models | Same round driver (dense or generic text layer), with constraints, tools and logprobs |

`/v1/models` returns each model's card: context length, output limit, and which inputs and features
it actually supports.

## Other capabilities

| Capability | Endpoint | Extra |
|---|---|---|
| Qwen3-Omni speech-to-speech | `/v1/omni/speech/stream` ([example](examples/talk.py)) | `omni` |
| Realtime voice, ASR, TTS | `/v1/realtime`, `/v1/audio/transcriptions`, `/v1/audio/speech` | `audio` |
| OCR | `/v1/ocr` (GLM-OCR, on the VLM round driver) | `vision` |
| Image generation and editing | `/v1/images/generations`, `/v1/images/edits` | `generation` |
| Embeddings, rerank, scoring | `/v1/embeddings`, `/v1/rerank`, `/v1/score` | `embeddings` |

## Command line

| Command | What it does |
|---|---|
| `yunshu setup` / `yunshu doctor` | choose a model; check this Mac, dependencies and a model, and say how to fix problems |
| `yunshu pull` / `yunshu model` | download and manage models |
| `yunshu serve` / `yunshu service` | run the server, or install it as a login service |
| `yunshu console` / `yunshu completion` | the web console process on its own; shell completion scripts |
| `yunshu prepare` | one-time repack that speeds Flash-Next cold starts |
| `yunshu launch` / `yunshu statusline` | start a coding agent wired to Yunshu; live engine status line |
| `yunshu chat`, `complete`, `embed`, `transcribe`, `speak`, `ocr`, `image` | use a running server from the terminal |
| `yunshu status`, `cancel` | server state, cancel an in-flight request |
| `yunshu top` | (0.1.5) live terminal dashboard: models, requests in flight, tokens/s, memory, cache, speculative stats (`--once` / `--json` for scripts) |
| `yunshu config` | effective settings and where each came from |
| `yunshu cache status` / `gc` | inspect and clean the SSD prefix caches |
| `yunshu bench`, `eval`, `diagnose` | benchmarks, accuracy evals, system diagnostics |
| `yunshu tune spec MODEL` | measures spec off, the MTP head and a DFlash2 drafter on your model (prose, code, math and your own prompts, one and several rows, short and long replies) and shows which is fastest; `--write` saves it as `YUNSHU_DRAFT`; `--drafters` also compares every matching DFlash2 drafter and its precisions (bf16 / 8 / 4 bit; the output is the same, the fastest may be saved), `--targets` measures other quantizations of the same model on disk with their cached quality number (their output differs: reported, never written) |

Every command has `--help`.

## Configuration

Every setting goes through one registry: environment variables, a TOML file
(`yunshu serve --config yunshu.toml`) or `--set KEY=VALUE`. `yunshu config` shows the effective
values and their sources. Common ones:

| Setting | Purpose |
|---|---|
| `YUNSHU_DRAFT` | drafter choice: `mtp`, `dmtp` (MTP head + DFlash2 drafter together), `off`, or a drafter path |
| `YUNSHU_SPEC_COPY_ROWS` | prompt-copy drafting width (`0` = off) |
| `YUNSHU_APC_MEMORY_GB`, `YUNSHU_APC_DISK_GB`, `YUNSHU_APC_DISK_DIR` | prefix-cache RAM and SSD budgets and location |
| `YUNSHU_APC_DISK_TIERS` | extra storage tiers, e.g. `/Volumes/Ext/apc@200,/Volumes/NAS/apc` |
| `YUNSHU_NEXT_TURN_PREFILL` | follow-up reuse: `decode` (default, the reply's decode cache) or `exact` (bit-identical re-prefill) |
| `YUNSHU_APC_WARM`, `YUNSHU_KV_PRECISION` | lossy memory savers (off by default) |
| `YUNSHU_AUTH_TOKEN`, `YUNSHU_QUEUE_LIMIT` | API key and request queue limit |

All settings: [Configuration](docs/CONFIGURATION.md).

## Docs

- [Console](docs/CONSOLE.md) — every page, with screenshots; [CLI](docs/guides/CLI.md) — first run, models, launchd, JSON and shell completion
- [Inference features](docs/guides/INFERENCE.md), [Round driver](docs/guides/ROUND_DRIVER.md), [Architectures](docs/ARCHITECTURES.md), [Multimodal endpoints](docs/guides/MULTIMODAL.md), [Model support](docs/guides/MODEL_SUPPORT.md), [Model bring-up](docs/guides/MODEL_BRINGUP.md)
- [Clients](docs/guides/CLIENTS.md) — curl, OpenAI / Anthropic SDKs, Open WebUI, agents
- [API surface](docs/guides/API_SURFACE.md), [API extensions](docs/guides/API_EXTENSIONS.md), [API reference](docs/API.md), [Transports](docs/guides/TRANSPORTS.md)
- [Decisions](docs/guides/DECISIONS.md), [Evals](docs/guides/EVALS.md), [Web search](docs/guides/WEB_SEARCH.md), [Tavily API](docs/guides/TAVILY.md)
- [Agent compatibility](docs/guides/AGENT_COMPAT.md)
- [Authentication, keys, settings and CORS](docs/guides/AUTH_AND_KEYS.md), [Telemetry](docs/guides/TELEMETRY.md)
- [KV cache tiers](docs/guides/KV_CACHE_MATRIX.md) and [prompt-caching APIs](docs/guides/PROMPT_CACHING_APIS.md)
- [Benchmarks](docs/BENCHMARKS.md), [Accuracy](docs/guides/ACCURACY.md) and [Verification](docs/guides/VERIFICATION.md) (the quality gate)
- [Roadmap](docs/ROADMAP.md)
- [First run](docs/guides/FIRST_RUN.md), [Service](docs/guides/SERVICE.md), [Troubleshooting](docs/guides/TROUBLESHOOTING.md), [Configuration](docs/CONFIGURATION.md), [Changelog](CHANGELOG.md)

## Privacy

No usage analytics or crash reports are sent. Host telemetry (power, thermal, memory) is sampled locally for the console and never leaves the machine ([guide](docs/guides/TELEMETRY.md)). Yunshu connects out only to download models, to
web-search / MCP providers you configure, and for web fetches a request asks for.

## Built on and license

[MLX](https://github.com/ml-explore/mlx), [mlx-lm](https://github.com/ml-explore/mlx-lm),
[mlx-vlm](https://github.com/Blaizzy/mlx-vlm), [mlx-audio](https://github.com/Blaizzy/mlx-audio).
Vendored and derived kernels from [oMLX](https://github.com/jundot/omlx) and other projects keep their notices in
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md). Yunshu is Apache 2.0: [LICENSE](LICENSE).
