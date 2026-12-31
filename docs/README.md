# Documentation

Yunshu is an AI workbench on your own Mac, on an inference engine that other programs can use too. The same documents, with
search and in three languages, are inside the workbench under **Docs**.

New here? [Install it](../README.md#install), then follow the [first run](guides/FIRST_RUN.md).
Coming from 0.1.x? Read [Upgrading](../frontend/docs/getting-started/upgrade.mdx) and the [changelog](../CHANGELOG.md).

## Use the workbench

| | |
|---|---|
| [The workbench, page by page](CONSOLE.md) | chat, studio, agent, projects, groups, notes, engine pages, settings |
| [Live talk](guides/REALTIME_DUPLEX.md) | speak with a model that hears, sees and answers at once ([MiniCPM-o](guides/MINICPM_O.md)) |
| [Agent](guides/EMBEDDED_AGENT.md) | coding agents in your folders, asking before they change anything |
| [Pictures](guides/IMAGE.md) and [video](guides/VIDEO.md) | make and change them; [which picture models](guides/MFLUX_MODELS.md) |
| [Web search](guides/WEB_SEARCH.md) | where answers come from, and what leaves your Mac |
| [When something does not work](guides/TROUBLESHOOTING.md) | |

## Connect other programs

| | |
|---|---|
| [Coding agents, SDKs, Open WebUI](guides/CLIENTS.md) | Claude Code, Codex, opencode and others; [what was tested](guides/AGENT_COMPAT.md) |
| [API overview](API.md) | every endpoint; [coverage route by route](guides/API_SURFACE.md), [what Yunshu adds](guides/API_EXTENSIONS.md) |
| [Gemini and Ollama APIs](guides/GEMINI_OLLAMA.md) | |
| [MCP](guides/MCP.md) | tools for the model, and Yunshu as a tool for others |
| [Speech, pictures, OCR, embeddings](guides/MULTIMODAL.md) | |
| [Typed decisions](guides/DECISIONS.md), [evals](guides/EVALS.md), [code execution](guides/CODE_EXECUTION.md), [Tavily API](guides/TAVILY.md) | |
| [Prompt caching](guides/PROMPT_CACHING_APIS.md) | `cache_control` and the count of cached tokens |
| [Transports](guides/TRANSPORTS.md) | SSE, WebSocket, Unix socket, HTTP/2, WebRTC |

## Run the engine

It also runs without the workbench: `yunshu serve --no-console`.

| | |
|---|---|
| [Commands](guides/CLI.md) and [background service](guides/SERVICE.md) | |
| [Settings](CONFIGURATION.md) | every `YUNSHU_*`; [per model](guides/MODEL_SETTINGS.md) |
| [Tokens, keys and quotas](guides/AUTH_AND_KEYS.md) | who may do what, and from where |
| [Models](guides/MODEL_SUPPORT.md) | what runs, what is tuned; [by architecture](ARCHITECTURES.md) |
| [Speed and memory options](guides/INFERENCE.md) | speculative decoding, prefix cache, structured output, large models |
| [Telemetry](guides/TELEMETRY.md) | power, heat and memory, on this Mac only |
| [Benchmarks](BENCHMARKS.md) | the numbers, how they were measured, how to repeat them |

## How it works

[Round driver](guides/ROUND_DRIVER.md) (how every request is served) ·
[prefix cache](guides/KV_CACHE_MATRIX.md) ·
[classes of requests](guides/REQUEST_CLASSES.md) ·
[engines beside the main model](guides/AUX_ENGINES.md) ·
[expert streaming](guides/EXPERT_STREAMING.md) ·
[YaRN](guides/YARN.md) ·
[tool formats](guides/TOOL_FORMATS.md) ·
[retrieval formats](PRIOR_ART_FORMATS.md) ·
Neural Engine: [split](guides/ANE_FFN_SPLIT.md), [runtime](guides/ANE_NATIVE.md) ·
[M5 Max notes](guides/M5MAX_HARDWARE.md)

## Work on Yunshu

[Contributing](../CONTRIBUTING.md) ·
[roadmap](ROADMAP.md) ·
[security](../SECURITY.md) ·
[adding a model family](guides/MODEL_BRINGUP.md) ·
[verification](guides/VERIFICATION.md) and its [evidence](guides/VERIFICATION_EVIDENCE.md) ·
[accuracy](guides/ACCURACY.md) ·
[comparison with other engines](guides/FULLCOMPARE.md) and its [table](guides/GAPTABLE.md) ·
[agent benchmark](guides/AGENTIC_BENCH.md) ·
[testing beside a server in use](guides/SERVE_AND_DEVELOP.md) ·
[hardware checks](guides/HARDWARE_VALIDATION.md) ·
upstream: [tracking](guides/UPSTREAM_TRACKING.md), [vendored code](guides/VENDOR_SYNC.md), [MLX version](guides/MLX_PIN.md) ·
[releasing](../RELEASING.md), [gate](guides/RELEASE_GATE.md), [checklist](guides/RELEASE_READINESS.md) ·
[speed log](reports/PERF_TREND.md) ·
[feature list for machines](feature_index.json) ·
[archive](archive/)
