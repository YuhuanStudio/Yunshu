# docs/ layout

Yunshu is a fast, local, single-node LLM / VLM inference engine for Apple Silicon.
Qwen3.8-27B is the first fully tuned model; other modalities are supported capabilities.
Latest release: v0.1.7; main contains the 0.1.8 development cycle (pre-releases `0.1.8.devN`). Benchmark pages
pin their measured source independently of release status. Start at the top-level [README](../README.md).

## Start here

- [Installation and quickstart](../README.md#quickstart)
- [Model support and validation](guides/MODEL_SUPPORT.md)

## Use and configure

- [guides/CLI.md](guides/CLI.md): first run, models, monitoring, JSON and shell completion

- [guides/FIRST_RUN.md](guides/FIRST_RUN.md): install, choose a cached or small model, readiness, first chat/API request and upgrades
- [guides/CLIENTS.md](guides/CLIENTS.md): connecting OpenAI / Anthropic SDKs, coding agents, Open
  WebUI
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
- [CONSOLE.md](CONSOLE.md): the web console, page by page with screenshots
- [feature_index.json](feature_index.json): every feature with its guide (machine-readable)
- [API.md](API.md): endpoints
- [CONFIGURATION.md](CONFIGURATION.md): every `YUNSHU_*` setting (generated)
- [ARCHITECTURES.md](ARCHITECTURES.md): what each model architecture supports, which shared blocks it uses and why not (generated from the arch manifests)
- [guides/ACCURACY.md](guides/ACCURACY.md): distribution, greedy and paired task evidence
- [guides/KV_CACHE_MATRIX.md](guides/KV_CACHE_MATRIX.md): current APC tiers and measured tradeoffs
- [guides/AGENT_COMPAT.md](guides/AGENT_COMPAT.md): coding-agent feature evidence
- [BENCHMARKS.md](BENCHMARKS.md): where each published number comes from and how to reproduce it
- [guides/VERIFICATION.md](guides/VERIFICATION.md): the verification system and per-change A/B verdicts (`scripts/dev/yunshu-verify`); [guides/FULLCOMPARE.md](guides/FULLCOMPARE.md): the pinned cross-engine full comparison runbook (preflight, launch, audit, publishing)

## Contribute and maintain

- [Contributing](../CONTRIBUTING.md) and [security/privacy](../SECURITY.md)
- [Roadmap and RFC process](ROADMAP.md)
- [Hardware validation plan](guides/HARDWARE_VALIDATION.md) and [M5 Max notes](guides/M5MAX_HARDWARE.md)
- [Auxiliary scheduling](guides/AUXILIARY_SCHEDULING.md) and [upstream tracking](guides/UPSTREAM_TRACKING.md)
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
    reports/omlx_scheduler_gaps.md  ← competitive notes on oMLX
```

`PERF_TREND.md` is the one honest, append-only performance log (measurements come from `yunshu-verify ab` and its
paired-speed cells; append a dated entry by hand).
