# Documentation

Yunshu is an AI workbench on your own Mac, on an inference engine that other programs can use too. The same documents, with
search and in three languages, are inside the workbench under **Docs**.

New here? [Install it](../README.md#install), then follow the [first run](../frontend/docs/getting-started/quickstart.mdx).
Coming from 0.1.x? Read [Upgrading](../frontend/docs/getting-started/upgrade.mdx) and the [changelog](../CHANGELOG.md).

## Use the workbench

| | |
|---|---|
| [The workbench, page by page](CONSOLE.md) | chat, studio, agent, projects, groups, notes, engine pages, settings |
| [Live talk](../frontend/docs/guides/live-talk.mdx) | speak with a model that hears, sees and answers at once ([MiniCPM-o](../frontend/docs/guides/minicpm-o.mdx)) |
| [Agent](../frontend/docs/guides/console-agent.mdx) | coding agents in your folders, asking before they change anything |
| [Pictures](../frontend/docs/guides/pictures.mdx) and [video](guides/VIDEO.md) | make and change them; [which picture models](guides/MFLUX_MODELS.md) |
| [Web search](../frontend/docs/guides/web-search.mdx) | where answers come from, and what leaves your Mac |
| [When something does not work](../frontend/docs/guides/troubleshooting.mdx) | |

## Connect other programs

| | |
|---|---|
| [Coding agents, SDKs, Open WebUI](../frontend/docs/guides/clients.mdx) | Claude Code, Codex, opencode and others; [what was tested](../frontend/docs/developers/agent-compat.mdx) |
| [API overview](../frontend/docs/api/overview.mdx) | every endpoint; [coverage route by route](guides/API_SURFACE.md), [what Yunshu adds](../frontend/docs/api/extensions.mdx) |
| [Gemini](../frontend/docs/api/gemini.mdx) and [Ollama](../frontend/docs/api/ollama.mdx) APIs | |
| [MCP](../frontend/docs/api/mcp.mdx) | tools for the model, and Yunshu as a tool for others |
| [Speech, pictures, OCR, embeddings](../frontend/docs/guides/multimodal.mdx) | |
| [Typed decisions](../frontend/docs/api/decisions.mdx), [evals](../frontend/docs/api/evals.mdx), [code execution](../frontend/docs/guides/code-execution.mdx), [Tavily API](../frontend/docs/guides/tavily.mdx) | |
| [Prompt caching](../frontend/docs/guides/prompt-caching.mdx) | `cache_control` and the count of cached tokens |
| [Transports](../frontend/docs/guides/transports.mdx) | SSE, WebSocket, Unix socket, HTTP/2, WebRTC |

## Run the engine

It also runs without the workbench: `yunshu serve --no-console`.

| | |
|---|---|
| [Commands](../frontend/docs/guides/cli.mdx) and [background service](../frontend/docs/getting-started/service.mdx) | |
| [Settings](../frontend/docs/guides/configuration.mdx) | every `YUNSHU_*`; [per model](guides/MODEL_SETTINGS.md) |
| [Tokens, keys and quotas](../frontend/docs/guides/auth-and-keys.mdx) | who may do what, and from where |
| [Models](../frontend/docs/guides/model-support.mdx) | what runs, what is tuned; [by architecture](ARCHITECTURES.md) |
| [Speed and memory options](../frontend/docs/internals/overview.mdx) | speculative decoding, prefix cache, structured output, large models |
| [Telemetry](../frontend/docs/guides/telemetry.mdx) | power, heat and memory, on this Mac only |
| [Benchmarks](../frontend/docs/guides/benchmarks.mdx) | the numbers, how they were measured, how to repeat them |

## How it works

[Round driver](../frontend/docs/developers/round-driver.mdx) (how every request is served) ·
[prefix cache](../frontend/docs/internals/prefix-cache.mdx) ·
[classes of requests](../frontend/docs/developers/request-classes.mdx) ·
[engines beside the main model](guides/AUX_ENGINES.md) ·
[expert streaming](guides/EXPERT_STREAMING.md) ·
[YaRN](guides/YARN.md) ·
[tool formats](../frontend/docs/internals/tool-call-parsing.mdx) ·
[retrieval formats](../frontend/docs/developers/prior-art-formats.mdx) ·
Neural Engine: [split](guides/ANE_FFN_SPLIT.md), [runtime](guides/ANE_NATIVE.md) ·
[M5 Max notes](guides/M5MAX_HARDWARE.md)

## Work on Yunshu

[Contributing](../CONTRIBUTING.md) ·
[roadmap](../frontend/docs/developers/roadmap.mdx) ·
[security](../SECURITY.md) ·
[adding a model family](guides/MODEL_BRINGUP.md) ·
[verification](guides/VERIFICATION.md) and its [evidence](guides/VERIFICATION_EVIDENCE.md) ·
[accuracy](../frontend/docs/developers/accuracy.mdx) ·
[comparison with other engines](guides/FULLCOMPARE.md) and its [table](guides/GAPTABLE.md) ·
[agent benchmark](../frontend/docs/developers/agentic-bench.mdx) ·
[testing beside a server in use](../frontend/docs/developers/serve-and-develop.mdx) ·
[hardware checks](../frontend/docs/developers/hardware-validation.mdx) ·
upstream: [tracking](../frontend/docs/developers/upstream-tracking.mdx), [vendored code](guides/VENDOR_SYNC.md), [MLX version](guides/MLX_PIN.md) ·
[releasing](../RELEASING.md), [gate](../frontend/docs/developers/release-gate.mdx), [checklist](../frontend/docs/developers/release-readiness.mdx) ·
[speed log](reports/PERF_TREND.md) ·
[feature list for machines](feature_index.json) ·
[archive](archive/)
