# docs/ layout

Yunshu is an AI workbench on your own Mac: in the browser you chat, let agents work in your projects, make pictures,
video and speech, and keep notes. Underneath is an inference engine for Apple Silicon that other programs use through
the OpenAI, Anthropic, Gemini and Ollama APIs, with or without the workbench. Start at the [README](../README.md).

The latest release is 0.1.9 (2026-12-17; see the [CHANGELOG](../CHANGELOG.md)). `main` holds the next development cycle.
Benchmark pages state which source they were measured on, independent of the release.
Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B are the tuned first-tier models; every other model runs on the generic path ([model support](guides/MODEL_SUPPORT.md)).

## Start here

- [Installation and quick start](../README.md#install)
- [Upgrading from 0.1.x](../frontend/docs/getting-started/upgrade.mdx)

## Use the workbench

- [CONSOLE.md](CONSOLE.md): the web console, page by page
- [guides/EMBEDDED_AGENT.md](guides/EMBEDDED_AGENT.md): the Agent page: coding agents working in a project, with approvals

## Run the engine

For those who want only the engine: it runs without the console (`yunshu serve --no-console`).

- [guides/FIRST_RUN.md](guides/FIRST_RUN.md): install, choose a cached or small model, readiness, first chat/API request and upgrades
- [Model support and validation](guides/MODEL_SUPPORT.md)
- [guides/CLI.md](guides/CLI.md): first run, models, monitoring, JSON and shell completion
- [guides/CLIENTS.md](guides/CLIENTS.md): connecting OpenAI / Anthropic SDKs, coding agents and Open WebUI
- [guides/ROUND_DRIVER.md](guides/ROUND_DRIVER.md): how every request is served: scheduling, batching and memory admission
- [guides/MODEL_BRINGUP.md](guides/MODEL_BRINGUP.md): bringing up a new model family
- [guides/EXPERT_STREAMING.md](guides/EXPERT_STREAMING.md): MoE expert streaming (experimental)
- [guides/CODE_EXECUTION.md](guides/CODE_EXECUTION.md): sandboxed code execution tools
- [guides/TRANSPORTS.md](guides/TRANSPORTS.md): SSE, WebSocket, Unix socket, HTTP/2, WebRTC
- [guides/ANE_FFN_SPLIT.md](guides/ANE_FFN_SPLIT.md) and [guides/ANE_NATIVE.md](guides/ANE_NATIVE.md): the opt-in Neural Engine FFN split and its native runtime
- [PRIOR_ART_FORMATS.md](PRIOR_ART_FORMATS.md): published retrieval and embedding formats Yunshu reads

- [guides/GEMINI_OLLAMA.md](guides/GEMINI_OLLAMA.md): Gemini API (`/v1beta`, google-genai, Gemini CLI) and Ollama API (`/api`) clients
- [guides/SERVICE.md](guides/SERVICE.md): running in the background (launchd), uninstalling
- [guides/TROUBLESHOOTING.md](guides/TROUBLESHOOTING.md)
- [guides/INFERENCE.md](guides/INFERENCE.md): speculative decoding, prefix cache, structured output, lossy memory options, large MoE
- [guides/YARN.md](guides/YARN.md): long context by YaRN for Qwen3.5-family checkpoints (`YUNSHU_YARN_FACTOR`)
- [guides/MULTIMODAL.md](guides/MULTIMODAL.md): media input, speech, Realtime, OCR, images, embeddings, rerank
- [guides/AUTH_AND_KEYS.md](guides/AUTH_AND_KEYS.md): token, API keys and quotas, settings writes, CORS, protections
- [guides/DECISIONS.md](guides/DECISIONS.md): typed decisions and supported checkpoints
- [guides/EVALS.md](guides/EVALS.md): local eval definitions, runs and graders
- [guides/WEB_SEARCH.md](guides/WEB_SEARCH.md): search/fetch configuration and privacy
- [guides/TAVILY.md](guides/TAVILY.md): Tavily-compatible retrieval and research
- [guides/MCP.md](guides/MCP.md): MCP server at `/v1/mcp`, configured MCP tool servers and the request-named MCP connector
- [guides/TELEMETRY.md](guides/TELEMETRY.md): local host power/thermal/memory sampling
- [guides/API_SURFACE.md](guides/API_SURFACE.md) and [guides/API_EXTENSIONS.md](guides/API_EXTENSIONS.md): per-route coverage and Yunshu extensions
- [feature_index.json](feature_index.json): every feature with its guide (machine-readable)
- [API.md](API.md): endpoints
- [CONFIGURATION.md](CONFIGURATION.md): every `YUNSHU_*` setting (generated)
- [ARCHITECTURES.md](ARCHITECTURES.md): what each model architecture supports, which shared blocks it uses and why not (generated from the arch manifests)
- [guides/ACCURACY.md](guides/ACCURACY.md): distribution, greedy and paired task evidence
- [guides/PROMPT_CACHING_APIS.md](guides/PROMPT_CACHING_APIS.md): cache_control and cached-token accounting
- [guides/KV_CACHE_MATRIX.md](guides/KV_CACHE_MATRIX.md): current APC tiers and measured tradeoffs
- [guides/AGENT_COMPAT.md](guides/AGENT_COMPAT.md): coding-agent feature evidence
- [BENCHMARKS.md](BENCHMARKS.md): where each published number comes from and how to reproduce it
- [guides/VERIFICATION.md](guides/VERIFICATION.md): the verification system and per-change A/B verdicts (`scripts/dev/yunshu-verify`); [guides/FULLCOMPARE.md](guides/FULLCOMPARE.md): the pinned cross-engine full comparison runbook (preflight, launch, audit, publishing)

## Contribute and maintain

- [Contributing](../CONTRIBUTING.md) and [security/privacy](../SECURITY.md)
- [Roadmap and RFC process](ROADMAP.md)
- [Hardware validation plan](guides/HARDWARE_VALIDATION.md) and [M5 Max notes](guides/M5MAX_HARDWARE.md)
- [Request classes](guides/REQUEST_CLASSES.md), [non-LLM engines beside the main model](guides/AUX_ENGINES.md) and [upstream tracking](guides/UPSTREAM_TRACKING.md)
- [Serve and develop](guides/SERVE_AND_DEVELOP.md), [agentic coding benchmark](guides/AGENTIC_BENCH.md), [verification evidence](guides/VERIFICATION_EVIDENCE.md)
- [round driver](guides/ROUND_DRIVER.md), [vendored kernel sync](guides/VENDOR_SYNC.md) and [MLX pin](guides/MLX_PIN.md)
- [Cross-engine gap table](guides/GAPTABLE.md): how the pinned comparison against other engines is planned and run
- [Native tool formats and structural tags](guides/TOOL_FORMATS.md): repository-side reference for tool-call parsing (the console page is the maintained copy)

[RELEASING.md](../RELEASING.md) (cutting a release),
[guides/RELEASE_GATE.md](guides/RELEASE_GATE.md) (the end-to-end acceptance run a release must pass) and
[guides/RELEASE_READINESS.md](guides/RELEASE_READINESS.md) (the outward-facing checklist).

```
docs/
  reports/
    PERF_TREND.md       ← absolute-KPI trend log (append-only, honest; records regressions)
    perf_history/       ← time-named KPI snapshots (perf_<UTC>.json)
    img/                ← trend charts
  guides/               # hand-written guides and reference notes
    CLIENTS.md, SERVICE.md, TROUBLESHOOTING.md, RELEASE_READINESS.md, RELEASE_GATE.md, VERIFICATION.md, FULLCOMPARE.md
    KV_CACHE_MATRIX.md, PROMPT_CACHING_APIS.md
  archive/
    results/            ← raw bench JSON from early sweeps (comprehensive_sweep, framework_comparison, kv_cache_matrix); historical, kept as evidence, not cited by current docs
    mlx_vlm_omni_audio/ ← real omni/audio findings (speech-to-speech capability)
    legacy_vlm_loop/    ← how the deleted pre-runner VLM generation loop worked (+ its KV-prefix notes)
    round_driver/       ← the deleted experimental multi-row round driver (design, measurements, why it lost)
```

`PERF_TREND.md` is the one honest, append-only performance log (measurements come from `yunshu-verify ab` and its
paired-speed cells; append a dated entry by hand).
