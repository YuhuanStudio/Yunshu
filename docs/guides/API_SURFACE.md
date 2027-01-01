# API surface

Every public route of the server: what it follows, what it leaves out, and how it was checked. Use it to find out whether a request you send will be honoured. A shorter introduction is the [API overview](../../frontend/docs/api/overview.mdx).

- Start with the [route matrix](#route-matrix), one row per route.
- [Known divergences](#known-divergences) lists what is accepted and ignored; [Known gaps](#known-gaps) lists behaviour still missing.
- The later sections give the detail of each API family.

The OpenAI and Anthropic references are the specification. A route stays only if it matches one of them, or the de-facto API of another local server.

**The Verified column of each row is the evidence, and a row claims no more than it says.** A dated entry describes the server of that date.

| Tag | Meaning |
|---|---|
| `real <date>` | A real `yunshu serve` process answered, on the M3 lane (`scripts/dev/yunshu-verify m3sweep`). `routes` is `scripts/research/route_checks.py` (official `openai` / `anthropic` SDKs and their typed models wherever they cover the route; raw HTTP, `websockets` and a fake SearXNG / MCP backend elsewhere), `wire` is `scripts/research/m3sweep_jobs.py wire` (the SDK wire matrix). Models: Qwen3.5-0.8B-MLX-bf16 (batch runner), Qwen2.5-3B-Instruct-4bit (the text-only model; the path it then used was mlx-lm), `wire` also Qwen3.5-9B-MLX-4bit, and the two behind a token-protected `--models-dir` server. The M3 gives correctness evidence only, no timing. |
| `unit` | A test in `tests/unit` with a scripted engine, a fake or `TestClient`: **mock only**, no model ran. |
| `audit` | A real-model smoke run during the earlier audit (Qwen3-Embedding-0.6B, Qwen3-ASR-1.7B, whisper-large-v3-mlx, Qwen3-TTS, Z-Image-Turbo, GLM-OCR, Qwen3-Omni). No automated job repeats it: it carries no date and is not evidence for today's code. |

The served path of every modality is verified on its own checkpoint (Qwen3-TTS, Qwen3-ASR, GLM-OCR, Z-Image-Turbo, Qwen3-Embedding; allowlisted on the M3). A check that only sees an absent-capability or error answer (a chat model asked for speech) is an error-path check and never counts as coverage: `route_checks.py` declares `served=True/False` per check and the gate needs one served check per route. The reviewed exceptions are in the `EXEMPT` table of `route_checks.py`, for example Ollama registry uploads (`/api/push`, a documented 501). In these checks Realtime is served by a text turn on a chat model, not by voice.

**Route coverage gate.** `tests/unit/test_route_coverage.py` lists every route the gateway registers (websockets included) and fails when one
has no SERVED check in `scripts/research/route_checks.py` (or a reasoned entry in its `EXEMPT` table: reviewed by the maintainer; the gate counts only checks that declare `served=True`). `scripts/dev/yunshu-verify m3sweep` (jobs
`routes`, `wire`, `agent`, `units`) fails when a registered route was not verified by a passing check in the same run. Add a route, add a check.

`model` is advisory in single-model mode (`yunshu serve -m`): the loaded model answers under any name
and the response echoes the requested name, so existing clients need no reconfiguration. In
multi-model mode (`--models-dir`) an unknown model is a 404 `model_not_found`.

## Route matrix

Every route the app serves, one row each: the machine-checked index of this page. `tests/unit/test_api_route_matrix.py` parses
this table and fails when a row names a route the app does not serve, when a served route has no row (the app is built with
`YUNSHU_DEBUG_ROUTES=1` so the `/debug/*` rows count), or when a `gaps` row has no note. The sections below carry the
per-route detail and the Verified evidence; [Known divergences](#known-divergences) lists what is accepted and ignored, [Known gaps](#known-gaps) the behaviours, and the [SDK coverage walk](#sdk-coverage-walk) the SDK endpoints that are not applicable here.
The specification for each family is the official reference: OpenAI API reference (chat, completions, responses, embeddings,
audio, images, files, batches, conversations, evals, containers, realtime, decisions), Anthropic Messages / Message Batches /
Files, Gemini `generateContent` (`v1beta`), the Ollama API, the LM Studio REST API, MCP (JSON-RPC 2.0, streamable HTTP); vLLM, llama.cpp and Tavily
are the de-facto references for the routes marked `compat`.

| Fidelity | Meaning |
|---|---|
| `spec` | An official route served in the reference's shape, with no accepted-but-ignored field known. Request fields are audited: the four generation routes by `python/yunshu_gateway/api_matrix.json` (enforced by `tests/unit/test_api_parity.py`), every other route by reading its schema and handler (2026-11-27); response shapes are verified per route in the sections below. |
| `gaps` | An official route with fields accepted and ignored, unimplemented, or extended; the Notes cell and [Known divergences](#known-divergences) say which. |
| `compat` | The de-facto API of a non-official server (vLLM, llama.cpp, Cohere, Tavily, Prometheus). |
| `extension` | Yunshu only. Additive and namespaced (`x_yunshu`, `/v1/yunshu/*`); see [API_EXTENSIONS.md](../../frontend/docs/api/extensions.mdx). |
| `framework` | Generated by FastAPI (`/docs`, `/redoc`, `/openapi.json`). |

`access: infer` means the inference rule (open on a default local server, the token or an `infer` key otherwise); `access: admin` means the
`admin` scope or the owner token, and on a default local server without a token a caller on this machine (the console, `curl` on loopback)
counts as the owner while any other address is denied. A row without the tag follows the inference rule through the auth middleware,
except the public routes (`/health*`, `/version`, `/docs`, `/redoc`, `/openapi.json`, the console assets), which need no token.

Paths without `/v1` (`/messages`, `/tokenize`, `/detokenize`, `/apply-template`, `/props`, `/realtime`, `/health*`,
`/version`, `/metrics`) are the routes SDKs and probes call at the server root; where a `/v1` twin is listed it is the same handler. Admin and console rows need the owner token (or a loopback caller on a default local server).

| Method | Route | Family | Fidelity | Notes |
|---|---|---|---|---|
| GET | `/api/v0/models` | LM Studio | gaps | `publisher` is `yunshu`; the chat, completions and embeddings routes of `/v1` also answer under this path (extras in `x_yunshu`, not `stats` / `model_info`) |
| GET | `/api/v0/models/{model_id}` | LM Studio | spec |  |
| GET | `/api/v1/models` | LM Studio | gaps | `loaded_instances` config holds the context length only |
| POST | `/api/v1/models/load` | LM Studio | gaps | one instance per model, named by the model id; `context_length`, `eval_batch_size`, `flash_attention`, `num_experts` and `offload_kv_cache_to_gpu` are refused by name (a model loads once, at the server's settings); `echo_load_config` returns the context length and quantization the model runs at |
| POST | `/api/v1/models/unload` | LM Studio | gaps | `instance_id` is the model id; an unload of a model with requests in flight is a 409 |
| POST | `/api/v1/models/download` | LM Studio | gaps | a hub repo id; `quantization` is refused by name (pick the checkpoint by its repo id). A download already on disk answers at once |
| GET | `/api/v1/models/download/status/{job_id}` | LM Studio | spec | our states in theirs: queued and running are `downloading`, cancelled is `failed` |
| POST | `/api/v1/chat` | LM Studio | gaps | `integrations` take ephemeral MCP servers only (no plugins); `context_length` is not applied; no model-load or prompt-progress events |
| POST | `/api/web_search` | Ollama | spec | Ollama web search API on the server's own search (`max_results` up to 10) |
| POST | `/api/web_fetch` | Ollama | spec | Ollama web fetch API on the server's own fetcher |
| POST | `/api/chat` | Ollama | gaps | `template`, `context` unsupported (generate); `raw` and `suffix` use completions |
| POST | `/api/copy` | Ollama | gaps | Native MLX models only, admin token, multi-model mode; GGUF and arbitrary Modelfiles rejected |
| POST | `/api/create` | Ollama | gaps | Native MLX models only, admin token, multi-model mode; GGUF and arbitrary Modelfiles rejected |
| DELETE | `/api/delete` | Ollama | gaps | Native MLX models only, admin token, multi-model mode; GGUF and arbitrary Modelfiles rejected |
| POST | `/api/embed` | Ollama | spec |  |
| POST | `/api/embeddings` | Ollama | spec |  |
| POST | `/api/generate` | Ollama | gaps | `template`, `context` unsupported (generate); `raw` and `suffix` use completions |
| GET | `/api/ps` | Ollama | spec |  |
| POST | `/api/pull` | Ollama | gaps | Native MLX models only, admin token, multi-model mode; GGUF and arbitrary Modelfiles rejected |
| POST | `/api/push` | Ollama | gaps | Always 501: registry uploads are not supported |
| POST | `/api/blobs/{digest}` | Ollama | gaps | No blob store: 501 (`create` takes `from`); HEAD is 404 |
| POST | `/api/show` | Ollama | spec |  |
| GET | `/api/tags` | Ollama | spec |  |
| GET | `/api/version` | Ollama | spec |  |
| POST | `/apply-template` | vLLM / llama.cpp | compat | Renders the chat template |
| GET | `/console` | Console | extension | Built console UI; public static assets |
| GET | `/console/{rest:path}` | Console | extension | Built console UI; public static assets |
| GET | `/debug/all` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/engine` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/kernel-fallbacks` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/kv-cache` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/memory-census` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/memory-guard` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/models` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/optimizations` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/per-model` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/prometheus` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/requests` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/spec-decode` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/ssd-cache` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/system` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| GET | `/debug/weight-residency` | Ops | extension | Only with `YUNSHU_DEBUG_ROUTES=1`; needs the token or `YUNSHU_AUTH_DISABLED` |
| POST | `/detokenize` | vLLM / llama.cpp | compat | vLLM tokenizer schema |
| GET | `/docs` | Framework | framework | FastAPI generated; public |
| GET | `/docs/oauth2-redirect` | Framework | framework | FastAPI generated; public |
| GET | `/health` | Ops | compat | Public (no token); orchestrator probes |
| GET | `/health/live` | Ops | compat | Public (no token); orchestrator probes |
| GET | `/health/ready` | Ops | compat | Public (no token); orchestrator probes |
| POST | `/messages` | Anthropic | gaps | `service_tier`, `metadata.user_id` accepted and dropped; `top_n_sigma` not a Messages field; beta `thread` / `speed` ignored |
| POST | `/messages/count_tokens` | Anthropic | spec | Counts like generation renders |
| POST | `/pooling` | vLLM / llama.cpp | gaps | Alias of `/v1/pooling`; BGE-M3 `task: token_embed` or `token_classify` uses vLLM `data[].data`; token tasks accept text and float encoding only |
| GET | `/metrics` | Ops | compat | Prometheus text; covered by the app-wide token |
| GET | `/openapi.json` | Framework | framework | FastAPI generated; public |
| GET | `/props` | vLLM / llama.cpp | compat | llama.cpp `/props` subset |
| WS | `/realtime` | OpenAI | gaps | Legacy path, beta schema; differences in TRANSPORTS.md |
| GET | `/redoc` | Framework | framework | FastAPI generated; public |
| POST | `/tavily/crawl` | Tavily | compat | Tavily-compatible API (TAVILY.md) |
| POST | `/tavily/extract` | Tavily | compat | Tavily-compatible API (TAVILY.md) |
| POST | `/tavily/feedback` | Tavily | compat | Tavily-compatible API (TAVILY.md) |
| POST | `/tavily/logs` | Tavily | compat | Tavily-compatible API (TAVILY.md) |
| POST | `/tavily/map` | Tavily | compat | Tavily-compatible API (TAVILY.md) |
| POST | `/tavily/mcp` | MCP | compat | Tavily-compatible MCP endpoint |
| GET | `/tavily/providers` | Tavily | compat | Tavily-compatible API (TAVILY.md) |
| POST | `/tavily/research` | Tavily | compat | Tavily-compatible API (TAVILY.md) |
| GET | `/tavily/research/{request_id}` | Tavily | compat | Tavily-compatible API (TAVILY.md) |
| POST | `/tavily/search` | Tavily | compat | Tavily-compatible API (TAVILY.md) |
| GET | `/tavily/usage` | Tavily | compat | Tavily-compatible API (TAVILY.md) |
| POST | `/tokenize` | vLLM / llama.cpp | compat | vLLM tokenizer schema |
| GET | `/v1/active-generations` | Yunshu | extension | Request ids, cancel, queue visibility (API_EXTENSIONS.md); access: infer |
| POST | `/v1/apply-template` | vLLM / llama.cpp | compat | Renders the chat template |
| POST | `/v1/audio/speech` | OpenAI | gaps | `/stream` is a Yunshu SSE extension; extra fields `instruct`, `ref_audio`, `ref_text`, `language`, `seed`, `segment_size` |
| POST | `/v1/audio/speech/stream` | OpenAI | gaps | `/stream` is a Yunshu SSE extension; extra fields `instruct`, `ref_audio`, `ref_text`, `language`, `seed`, `segment_size` |
| POST | `/v1/audio/transcriptions` | OpenAI | spec | Translations need a Whisper model, else 501 |
| POST | `/v1/audio/translations` | OpenAI | spec | Translations need a Whisper model, else 501 |
| POST | `/v1/audio/voice_consents` | OpenAI | spec | Custom voices and consent recordings |
| DELETE | `/v1/audio/voice_consents/{consent_id}` | OpenAI | spec | Removes the consent and its recording |
| DELETE | `/v1/audio/voices/{voice_id}` | OpenAI | spec | Removes the voice and its recording |
| GET | `/v1/audio/voices` | OpenAI | spec | Built-in voices with language and description, then custom ones; `?model=` |
| POST | `/v1/audio/voices` | OpenAI | spec | Custom voices and consent recordings |
| POST | `/v1/audio/voices/preview` | Yunshu | extension | A short sample of one voice |
| GET | `/v1/batches` | OpenAI | spec | Batches over a loopback worker |
| POST | `/v1/batches` | OpenAI | spec | Batches over a loopback worker |
| GET | `/v1/batches/{batch_id}` | OpenAI | spec | Batches over a loopback worker |
| POST | `/v1/batches/{batch_id}/cancel` | OpenAI | spec | Batches over a loopback worker |
| POST | `/v1/cancel` | Yunshu | extension | Request ids, cancel, queue visibility (API_EXTENSIONS.md); access: infer |
| GET | `/v1/chat/completions` | OpenAI | spec | Stored chat completions (`store: true`) |
| POST | `/v1/chat/completions` | OpenAI | gaps | actual `service_tier: default`; unknown tiers named in ignored_fields; `prediction`, `verbosity` ignored; `web_search_options` runs the server-side search (url_citation annotations); custom text tools supported, grammar formats refused |
| DELETE | `/v1/chat/completions/{completion_id}` | OpenAI | spec | Stored chat completions (`store: true`) |
| GET | `/v1/chat/completions/{completion_id}` | OpenAI | spec | Stored chat completions (`store: true`) |
| POST | `/v1/chat/completions/{completion_id}` | OpenAI | spec | Stored chat completions (`store: true`) |
| GET | `/v1/chat/completions/{completion_id}/messages` | OpenAI | spec | Stored chat completions (`store: true`) |
| POST | `/v1/classify` | vLLM / llama.cpp | compat | vLLM-style pooling endpoints |
| POST | `/v1/completions` | OpenAI | gaps | `suffix` accepted, no effect; `best_of` implemented (not with `stream`) |
| GET | `/v1/containers` | OpenAI | spec | Containers (opt-in: `YUNSHU_CODE_EXECUTION`) |
| POST | `/v1/containers` | OpenAI | spec | Containers (opt-in: `YUNSHU_CODE_EXECUTION`) |
| DELETE | `/v1/containers/{container_id}` | OpenAI | spec | Containers (opt-in: `YUNSHU_CODE_EXECUTION`) |
| GET | `/v1/containers/{container_id}` | OpenAI | spec | Containers (opt-in: `YUNSHU_CODE_EXECUTION`) |
| GET | `/v1/containers/{container_id}/files` | OpenAI | spec | Containers (opt-in: `YUNSHU_CODE_EXECUTION`) |
| POST | `/v1/containers/{container_id}/files` | OpenAI | spec | Containers (opt-in: `YUNSHU_CODE_EXECUTION`) |
| DELETE | `/v1/containers/{container_id}/files/{file_id}` | OpenAI | spec | Containers (opt-in: `YUNSHU_CODE_EXECUTION`) |
| GET | `/v1/containers/{container_id}/files/{file_id}` | OpenAI | spec | Containers (opt-in: `YUNSHU_CODE_EXECUTION`) |
| GET | `/v1/containers/{container_id}/files/{file_id}/content` | OpenAI | spec | Containers (opt-in: `YUNSHU_CODE_EXECUTION`) |
| POST | `/v1/conversations` | OpenAI | spec | Conversations |
| DELETE | `/v1/conversations/{conversation_id}` | OpenAI | spec | Conversations |
| GET | `/v1/conversations/{conversation_id}` | OpenAI | spec | Conversations |
| POST | `/v1/conversations/{conversation_id}` | OpenAI | spec | Conversations |
| GET | `/v1/conversations/{conversation_id}/items` | OpenAI | spec | Conversations |
| POST | `/v1/conversations/{conversation_id}/items` | OpenAI | spec | Conversations |
| DELETE | `/v1/conversations/{conversation_id}/items/{item_id}` | OpenAI | spec | Conversations |
| GET | `/v1/conversations/{conversation_id}/items/{item_id}` | OpenAI | spec | Conversations |
| POST | `/v1/decisions` | OpenAI | spec | Decisions API (public beta) |
| POST | `/v1/detokenize` | vLLM / llama.cpp | compat | vLLM tokenizer schema |
| POST | `/v1/embeddings` | OpenAI | gaps | Extensions: multimodal items, `messages`, `task`, `instruction`, `pooling_type`; `dimensions` re-normalised |
| GET | `/v1/evals` | OpenAI | spec | Evals (12 endpoints) |
| POST | `/v1/evals` | OpenAI | spec | Evals (12 endpoints) |
| DELETE | `/v1/evals/{eval_id}` | OpenAI | spec | Evals (12 endpoints) |
| GET | `/v1/evals/{eval_id}` | OpenAI | spec | Evals (12 endpoints) |
| POST | `/v1/evals/{eval_id}` | OpenAI | spec | Evals (12 endpoints) |
| GET | `/v1/evals/{eval_id}/runs` | OpenAI | spec | Evals (12 endpoints) |
| POST | `/v1/evals/{eval_id}/runs` | OpenAI | spec | Evals (12 endpoints) |
| DELETE | `/v1/evals/{eval_id}/runs/{run_id}` | OpenAI | spec | Evals (12 endpoints) |
| GET | `/v1/evals/{eval_id}/runs/{run_id}` | OpenAI | spec | Evals (12 endpoints) |
| POST | `/v1/evals/{eval_id}/runs/{run_id}/cancel` | OpenAI | gaps | A finished run answers 200 with the run unchanged |
| GET | `/v1/evals/{eval_id}/runs/{run_id}/output_items` | OpenAI | spec | Evals (12 endpoints) |
| GET | `/v1/evals/{eval_id}/runs/{run_id}/output_items/{output_item_id}` | OpenAI | spec | Evals (12 endpoints) |
| GET | `/v1/files` | OpenAI | spec | Files (OpenAI shape; Anthropic Files shape with `anthropic-version`) |
| POST | `/v1/files` | OpenAI | spec | Files (OpenAI shape; Anthropic Files shape with `anthropic-version`) |
| DELETE | `/v1/files/{file_id}` | OpenAI | spec | Files (OpenAI shape; Anthropic Files shape with `anthropic-version`) |
| GET | `/v1/files/{file_id}` | OpenAI | spec | Files (OpenAI shape; Anthropic Files shape with `anthropic-version`) |
| GET | `/v1/files/{file_id}/content` | OpenAI | spec | Files (OpenAI shape; Anthropic Files shape with `anthropic-version`) |
| POST | `/v1/images/edits` | OpenAI | gaps | Local diffusion models; `size`, `n`, `response_format` per spec, plus `num_inference_steps`, `seed`, `denoise_strength`, `control_scale` |
| POST | `/v1/images/generations` | OpenAI | gaps | Local diffusion models; `size`, `n`, `response_format` per spec, plus `num_inference_steps`, `seed`, `denoise_strength`, `control_scale` |
| POST | `/v1/images/generations/stream` | OpenAI | extension | SSE previews (`preview_interval`) |
| POST | `/v1/images/variations` | OpenAI | gaps | Local diffusion models; `size`, `n`, `response_format` per spec, plus `num_inference_steps`, `seed`, `denoise_strength`, `control_scale` |
| POST | `/v1/mcp` | MCP | spec | MCP server (JSON-RPC over streamable HTTP; legacy SSE) |
| DELETE | `/v1/mcp` | MCP | spec | MCP server: end a session |
| GET | `/v1/yunshu/mcp/servers` | MCP | extension | access: admin; MCP configuration and persisted sign-in lifecycle; unit `test_admin_mcp.py` |
| POST | `/v1/yunshu/mcp/servers` | MCP | extension | access: admin; MCP configuration and persisted sign-in lifecycle; unit `test_admin_mcp.py` |
| PUT | `/v1/yunshu/mcp/servers/{name}` | MCP | extension | access: admin; MCP configuration and persisted sign-in lifecycle; unit `test_admin_mcp.py` |
| PATCH | `/v1/yunshu/mcp/servers/{name}` | MCP | extension | access: admin; MCP configuration and persisted sign-in lifecycle; unit `test_admin_mcp.py` |
| DELETE | `/v1/yunshu/mcp/servers/{name}` | MCP | extension | access: admin; MCP configuration and persisted sign-in lifecycle; unit `test_admin_mcp.py` |
| POST | `/v1/yunshu/mcp/servers/{name}/reconnect` | MCP | extension | access: admin; MCP configuration and persisted sign-in lifecycle; unit `test_admin_mcp.py` |
| POST | `/v1/yunshu/mcp/servers/{name}/login` | MCP | extension | access: admin; MCP configuration and persisted sign-in lifecycle; unit `test_admin_mcp.py` |
| GET | `/v1/yunshu/mcp/servers/{name}/login/{attempt_id}` | MCP | extension | access: admin; MCP configuration and persisted sign-in lifecycle; unit `test_admin_mcp.py` |
| POST | `/v1/yunshu/mcp/servers/{name}/login/{attempt_id}/finish` | MCP | extension | access: admin; MCP configuration and persisted sign-in lifecycle; unit `test_admin_mcp.py` |
| DELETE | `/v1/yunshu/mcp/servers/{name}/login/{attempt_id}` | MCP | extension | access: admin; MCP configuration and persisted sign-in lifecycle; unit `test_admin_mcp.py` |
| POST | `/v1/yunshu/mcp/servers/{name}/logout` | MCP | extension | access: admin; MCP configuration and persisted sign-in lifecycle; unit `test_admin_mcp.py` |
| GET | `/v1/mcp/client/status` | MCP | extension | Gateway-side MCP client state |
| GET | `/v1/mcp/client/tools` | MCP | extension | Gateway-side MCP client state |
| GET | `/v1/mcp/sse` | MCP | spec | MCP server (JSON-RPC over streamable HTTP; legacy SSE) |
| GET | `/v1/mcp/tools` | MCP | spec | MCP server (JSON-RPC over streamable HTTP; legacy SSE) |
| POST | `/v1/messages` | Anthropic | gaps | `service_tier`, `metadata.user_id` accepted and dropped; `top_n_sigma` not a Messages field; beta `thread` / `speed` ignored |
| GET | `/v1/messages/batches` | Anthropic | spec | Message Batches |
| POST | `/v1/messages/batches` | Anthropic | spec | Message Batches |
| DELETE | `/v1/messages/batches/{batch_id}` | Anthropic | spec | Message Batches |
| GET | `/v1/messages/batches/{batch_id}` | Anthropic | spec | Message Batches |
| POST | `/v1/messages/batches/{batch_id}/cancel` | Anthropic | spec | Message Batches |
| GET | `/v1/messages/batches/{batch_id}/results` | Anthropic | spec | Message Batches |
| POST | `/v1/messages/count_tokens` | Anthropic | spec | Counts like generation renders |
| GET | `/v1/models` | OpenAI | gaps | Each item carries OpenAI, Anthropic, OpenRouter, vLLM, LM Studio fields and the `yunshu` card |
| POST | `/v1/models/load` | Yunshu | extension | Model lifecycle; access: admin; `pin` on load pins the model (true) or releases the pin (false); absent leaves it as is |
| POST | `/v1/models/unload/{model_id:path}` | Yunshu | extension | Model lifecycle; access: admin; `pin` on load pins the model (true) or releases the pin (false); absent leaves it as is |
| GET | `/v1/models/{model_id:path}` | OpenAI | gaps | Each item carries OpenAI, Anthropic, OpenRouter, vLLM, LM Studio fields and the `yunshu` card |
| POST | `/v1/ocr` | OpenAI | extension | Not an OpenAI route (GLM-OCR) |
| POST | `/v1/omni/speech/stream` | OpenAI | extension | Qwen3-Omni speech-to-speech SSE |
| POST | `/v1/pooling` | vLLM / llama.cpp | gaps | Dense pooling; BGE-M3 `token_embed` / `token_classify` as on `/pooling`; text and float only for token tasks |
| GET | `/v1/props` | vLLM / llama.cpp | compat | llama.cpp `/props` subset |
| WS | `/v1/realtime` | OpenAI | gaps | GA schema, or beta with `OpenAI-Beta: realtime=v1`; differences in TRANSPORTS.md |
| POST | `/v1/realtime/calls` | OpenAI | spec | WebRTC (optional extra `yunshu[webrtc]`) |
| POST | `/v1/realtime/client_secrets` | OpenAI | spec | Ephemeral keys (`ek_...`) |
| POST | `/v1/realtime/sessions` | OpenAI | spec | Ephemeral keys (`ek_...`) |
| POST | `/v1/realtime/transcription_sessions` | OpenAI | spec | Ephemeral keys (`ek_...`) |
| GET | `/v1/requests` | Yunshu | extension | Request ids, cancel, queue visibility (API_EXTENSIONS.md); access: infer |
| DELETE | `/v1/requests/{request_id}` | Yunshu | extension | Request ids, cancel, queue visibility (API_EXTENSIONS.md); access: infer |
| PATCH | `/v1/requests/{request_id}` | Yunshu | extension | Let a live request wait, or not ([Request classes](../../frontend/docs/developers/request-classes.mdx)); access: infer |
| GET | `/v1/requests/{request_id}` | Yunshu | extension | Request ids, cancel, queue visibility (API_EXTENSIONS.md); access: infer |
| POST | `/v1/rerank` | vLLM / llama.cpp | compat | Cohere-style rerank |
| POST | `/v1/responses` | OpenAI | gaps | `include: [message.output_text.logprobs]` does not enable logprobs (extension `logprobs: true` does); see Known divergences |
| WS | `/v1/responses` | OpenAI | spec | Responses WebSocket mode (`response.create`) |
| POST | `/v1/responses/compact` | OpenAI | spec | Responses lifecycle |
| POST | `/v1/responses/input_tokens` | OpenAI | spec | Responses lifecycle |
| DELETE | `/v1/responses/{response_id}` | OpenAI | spec | Responses lifecycle |
| GET | `/v1/responses/{response_id}` | OpenAI | spec | Responses lifecycle |
| POST | `/v1/responses/{response_id}/cancel` | OpenAI | spec | Responses lifecycle |
| GET | `/v1/responses/{response_id}/input_items` | OpenAI | spec | Responses lifecycle |
| POST | `/v1/score` | vLLM / llama.cpp | compat | vLLM-style pooling endpoints |
| WS | `/v1/stream` | Yunshu | extension | Multiplexed generation socket |
| POST | `/v1/systemone` | Yunshu | compat | TypeSafe Jev / System One wire on the Decisions engine |
| POST | `/v1/tokenize` | vLLM / llama.cpp | compat | vLLM tokenizer schema |
| GET | `/v1/videos` | OpenAI | gaps | MiniMax-H3 text-to-video+audio; lists the jobs of this process (in memory); no `after`/`limit` paging |
| POST | `/v1/videos` | OpenAI | gaps | MiniMax-H3 text-to-video+audio; `prompt`, `model`, `seconds`, `size` per spec, plus `seed`, `num_inference_steps`, `turbo`; no `input_reference` |
| DELETE | `/v1/videos/{video_id}` | OpenAI | spec | Cancels a running job at the next denoise step boundary, then removes it |
| GET | `/v1/videos/{video_id}` | OpenAI | spec | Job status (`queued`, `in_progress`, `completed`, `failed`) with `progress` |
| GET | `/v1/videos/{video_id}/content` | OpenAI | gaps | MP4 with the audio track muxed; `variant=video` only (no thumbnail or spritesheet) |
| POST | `/v1/videos/{video_id}/remix` | OpenAI | gaps | Always 501: remix is not available for MiniMax-H3 |
| GET | `/v1/yunshu/bundle` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/bundle/manifest` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/cache` | Console | extension | Console backend; access: admin |
| POST | `/v1/yunshu/cache/clear` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/cache/tiers` | Console | extension | Console backend, read-only; access: infer |
| POST | `/v1/yunshu/cache/tiers/clear` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/config` | Console | extension | Console backend; access: admin |
| PATCH | `/v1/yunshu/config` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/cors` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/search/providers` | Console | extension | Console backend (search providers page); access: admin |
| POST | `/v1/yunshu/search/test` | Console | extension | Console backend (one test query through one provider); access: admin |
| PATCH | `/v1/yunshu/cors` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/downloads` | Console | extension | Console backend, read-only; access: infer |
| POST | `/v1/yunshu/downloads` | Console | extension | Console backend; access: admin |
| DELETE | `/v1/yunshu/downloads/{job_id}` | Console | extension | Console backend; access: admin |
| POST | `/v1/yunshu/downloads/{job_id}/pause` | Console | extension | Console backend; access: admin |
| POST | `/v1/yunshu/downloads/{job_id}/resume` | Console | extension | Console backend; access: admin |
| POST | `/v1/yunshu/downloads/{job_id}/first` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/downloads/search` | Console | extension | Console backend, read-only (asks the Hugging Face hub; nothing on the engine changes); access: admin |
| GET | `/v1/yunshu/downloads/fit` | Console | extension | Console backend, read-only (asks the Hugging Face hub); access: admin |
| GET | `/v1/yunshu/starters` | Console | extension | Console backend, read-only; access: admin |
| GET | `/v1/yunshu/downloads/{job_id}` | Console | extension | Console backend, read-only; access: infer |
| GET | `/v1/yunshu/events` | Yunshu | extension | Status and observability; access: infer |
| GET | `/v1/yunshu/history` | Yunshu | extension | Status and observability; access: infer |
| GET | `/v1/yunshu/host` | Yunshu | extension | Status and observability; access: infer |
| GET | `/v1/yunshu/icons/{kind}/{name}` | Console | extension | Console backend, read-only; the cached icon of a Hugging Face owner (`hf`) or a site (`site`); access: infer |
| GET | `/model/info` | Framework | extension | LiteLLM's model info list (`mode`, `supported_endpoints`); access: as `/v1/models` |
| GET | `/v1/model/info` | Framework | extension | The same list under `/v1`; access: as `/v1/models` |
| GET | `/v1/yunshu/key-help` | Console | extension | The command that makes an admin key for this server; access: public |
| GET | `/v1/yunshu/keys` | Console | extension | Console backend; access: admin |
| POST | `/v1/yunshu/keys` | Console | extension | Console backend; access: admin |
| DELETE | `/v1/yunshu/keys/{key_id}` | Console | extension | Console backend; access: admin |
| PATCH | `/v1/yunshu/keys/{key_id}` | Console | extension | Console backend; access: admin |
| POST | `/v1/yunshu/keys/{key_id}/rotate` | Console | extension | Console backend; access: admin |
| POST | `/v1/yunshu/session-secrets` | Console | extension | Registers or extends an inference-only credential held in memory for a program started by an administrator (the console's coding agent); not an API key; access: admin |
| POST | `/v1/yunshu/session-secrets/revoke` | Console | extension | Forgets one; access: admin |
| GET | `/v1/yunshu/logs` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/logs/stream` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/memory` | Yunshu | extension | Status and observability; access: infer |
| POST | `/v1/yunshu/models/cancel` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/models/impact` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/models/local` | Console | extension | Console backend, read-only; access: infer |
| POST | `/v1/yunshu/models/register` | Console | extension | Console backend; access: admin |
| DELETE | `/v1/yunshu/models/register/{model_id:path}` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/models/{model_id:path}/fit` | Console | extension | Console backend, read-only; access: infer |
| GET | `/v1/yunshu/models/{model_id:path}/hub` | Console | extension | Console backend, read-only (asks the Hugging Face hub); access: infer |
| DELETE | `/v1/yunshu/models/{model_id:path}/prepare` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/models/{model_id:path}/prepare` | Console | extension | Console backend, read-only; access: infer |
| DELETE | `/v1/yunshu/models/{model_id:path}/tune/spec` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/models/{model_id:path}/tune/spec` | Console | extension | Console backend, read-only; access: infer |
| POST | `/v1/yunshu/models/{model_id:path}/tune/spec` | Console | extension | Console backend; access: admin |
| POST | `/v1/yunshu/models/{model_id:path}/prepare` | Console | extension | Console backend; access: admin |
| POST | `/v1/yunshu/models/{model_id:path}/reload` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/qa/ab/{run_id}` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/qa/coverage` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/qa/coverage/trend` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/qa/runs` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/qa/runs/{run_id}` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/qa/runs/{run_id}/cells` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/qa/runs/{run_id}/sessions` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/qa/trend` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/qa/trends` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/requests/history` | Yunshu | extension | Observability; access: admin |
| GET | `/v1/yunshu/requests/recent` | Yunshu | extension | Status and observability; access: infer |
| GET | `/v1/yunshu/service` | Console | extension | Console backend; access: admin |
| POST | `/v1/yunshu/service/restart` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/spec-decode` | Yunshu | extension | Observability; access: admin |
| GET | `/v1/yunshu/status` | Yunshu | extension | Status and observability; access: infer |
| GET | `/v1/yunshu/usage` | Console | extension | Console backend; access: admin |
| GET | `/v1/yunshu/leases` | Yunshu | extension | Internal: memory and GPU time of jobs outside the server; this Mac only; access: admin |
| POST | `/v1/yunshu/leases` | Yunshu | extension | Internal: ask for a job lease; this Mac only; access: admin |
| GET | `/v1/yunshu/leases/check` | Yunshu | extension | Internal: whether a job of this size would be granted now; this Mac only; access: admin |
| PUT | `/v1/yunshu/leases/{lease_id}/hold` | Yunshu | extension | Internal: stop a job for its client, or let it go on; this Mac only; access: admin |
| GET | `/v1/yunshu/leases/{lease_id}` | Yunshu | extension | Internal: one job lease (`?wait=` seconds: answers when it changes); this Mac only; access: admin |
| DELETE | `/v1/yunshu/leases/{lease_id}` | Yunshu | extension | Internal: give a job lease back; this Mac only; access: admin |
| GET | `/v1/yunshu/maintenance` | Yunshu | extension | Serving pause state; access: infer |
| POST | `/v1/yunshu/maintenance` | Yunshu | extension | Pause / resume serving (unload all, inference 503); access: admin |
| POST | `/v1/yunshu/warmup` | Yunshu | extension | Load, warm kernels, seed the prefix cache; access: infer |
| GET | `/v1beta/models` | Gemini | spec | Model list / card |
| GET | `/v1beta/models/{name:path}` | Gemini | spec | Model list / card |
| POST | `/v1beta/models/{target:path}` | Gemini | gaps | `:generateContent`, `:streamGenerateContent`, `:countTokens`; `candidateCount` != 1 is a 400; `safetySettings` ignored, `cachedContent` a 400; `googleSearch` / `urlContext` / `codeExecution` run on the server tools (`groundingMetadata`, `urlContextMetadata`, `executableCode` parts; streamed per part after the loop); `googleMaps`, `fileSearch`, `computerUse`, `retrieval`, `mcpServers` are a 400; PDF and text `inlineData` are read as documents |
| GET | `/version` | Ops | compat | Public (no token); orchestrator probes |

## OpenAI

| Route | Status | Notes | Verified |
|---|---|---|---|
| `POST /v1/chat/completions` | kept, fixed | `stop` accepts a string or a list. `usage.prompt_tokens_details.cached_tokens` and `completion_tokens_details.reasoning_tokens` are always present. Context overflow is 400 `context_length_exceeded`. Images on a text-only model are a 400. An embedding-only model (sentence-transformers export) answers a 400 that points to `/v1/embeddings`. | real 2026-10-24: `routes` checks `agent-continuous-usage`, `agent-http-video`, `chat`, `vision_input`, `vision_media_cache`, `vllm_stream_usage` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B) + `wire` (SDK matrix, 76 rows each, jobs `1024-112352-00-realcheck-wire` 3B, `1024-142541-00-realcheck-wire08` 0.8B, `1024-142543-00-realcheck-wire9b` 9B-4bit); audio, image + audio and video input on gemma-4-e2b-it-4bit, stream and not, and the repeated-audio prefix cache (M5, job `1024-155915-00-realcheck-omni`: `omni_audio_in`, `omni_image_audio_in`, `omni_video_in`, `omni_media_cache`; the answers carry the spoken word and the colour); earlier: real 2026-10-06: `routes` + `wire` (SDK, typed) on 0.8B, 3B and (wire) 9B-4bit; image input on 0.8B, 400 on 3B; `input_audio` / `audio_url`, image + audio and `video_url` on gemma-4-e2b-it-4bit (M5, answers reflect the spoken word / the colour; stream and not). Parameters: see the table below |
| `GET /v1/chat/completions`, `GET/POST/DELETE /v1/chat/completions/{id}`, `GET /v1/chat/completions/{id}/messages` | added | Stored chat completions. `store: true` (with optional `metadata`, at most 16 string pairs) keeps the finished completion and its input messages in `YUNSHU_CHAT_COMPLETIONS_DIR` (default `~/.yunshu/chat_completions`, one JSON file each, the oldest evicted past `YUNSHU_CHAT_COMPLETIONS_MAX`, default 5000); a stream is stored once it ends with `[DONE]`, folded into one `chat.completion`. List takes `after` / `limit` (1-100) / `order` / `model` / `metadata[k]=v`; `messages` returns the request messages with ids and `content_parts`; `POST` updates `metadata`; `DELETE` returns `chat.completion.deleted`. Unknown id is 404. Requests without `store` are never kept. | real 2026-10-24: `routes` checks `chat_stored_completions` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit: the real `openai` SDK against a TestClient (retrieve, update, delete, list filters / pagination / order, messages with image parts, stream folding, eviction, 400s). real 2026-10-08 (M5, 0.8B): `routes` check `chat_stored_completions` passed (gpuq job `1008-075611-00-apiplanned-routes-1`: store, retrieve equals the returned completion, stream stored equals streamed text, list by metadata, messages, update, delete, 404) |
| `POST /v1/completions` | kept | `echo`, `logprobs` (int; also on the batch runner, streamed and not), `n`, `stop`, `seed`, `stream_options.include_usage`, prompt as string / list / token ids. A string prompt is raw text on every engine; token-id prompts retain the exact supplied IDs (decoded only for echo), including batched and streamed prompts: no chat template is applied, on VLM engines too. Chat and Messages keep the template. | real 2026-10-24: `routes` checks `agent-continuous-usage`, `completions`, `vllm_stream_usage` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B) + `wire` (SDK matrix, 76 rows each, jobs `1024-112352-00-realcheck-wire` 3B, `1024-142541-00-realcheck-wire08` 0.8B, `1024-142543-00-realcheck-wire9b` 9B-4bit); earlier: real 2026-10-06: `routes` + `wire` (SDK; basic, truncation, stop, usage). `echo`, `logprobs`, `n`, `seed`, token-id prompts: unit |
| `n > 1` with `stream: true` (chat completions and completions) | added | Chunks carry `choices[].index`; per-choice seeds are `seed + index` as without streaming; one usage chunk (prompt once, completions summed). Text-only models generate the choices on the round driver like VLM chat, concurrently. | real 2026-10-24: openai 3.31 SDK, Qwen2.5-3B (1024-113057-00-apigaps-n: chat n=3 and completions n=2 streamed by index, finish_reason per choice, usage); unit `test_n_stream.py`, `test_wire_n_choices.py` |
| `POST /v1/responses` | kept, fixed | `text.format` (`json_schema`, `json_object`) now maps to constrained decoding (it was ignored). `instructions`, input items, `previous_response_id` / `store`, `function_call` and `function_call_output`, `text.format` json_schema, `reasoning`, streaming event types (created, in_progress, output_item, content_part, output_text delta/done, completed). During a long prefill a `response.in_progress` event is sent every 4 s (next `sequence_number`) in addition to the SSE comment keep-alive (Responses streaming reference: `response.in_progress`). Usage details always present. Server-side tools run inside the generation loop: `web_search` (`web_search_call` items, `url_citation` annotations, `filters.allowed_domains`, `user_location`) and `{type: "mcp"}` (`mcp_list_tools`, `mcp_call`, `mcp_approval_request` / `mcp_approval_response`, `allowed_tools`, `require_approval`), see [Server-side tools](#server-side-tools). `generate: false` (Codex's WebSocket prewarm) prefills the prompt and returns a chainable empty response; `include: ["reasoning.encrypted_content"]` returns reasoning items that come back as `reasoning_content`; `namespace` tools are flattened; freeform `custom` tools map to a native input function and return `custom_tool_call` items / `response.custom_tool_call_input` events; custom text, regex and Lark formats are supported (see Agent-client additions below); unsupported combinations return a clear 400. `developer` messages and unknown input item types are accepted; `input_file` / `input_image` file ids resolve from the local Files store. The Response echoes the request configuration (`instructions`, `temperature`, `top_p`, `max_output_tokens`, `tools`, `tool_choice`, `text`, `reasoning`, `truncation`, `store`, `service_tier`, `max_tool_calls`, ...) in the body, the stored copy and every `response.*` event. `truncation: "auto"` drops the oldest input items when the prompt overflows the context (`"disabled"`, the default, answers 400); `max_tool_calls` caps the function calls of a response; `include`, `prompt_cache_key`, `safety_identifier` are accepted and echoed only. `x_yunshu` is in `usage`. | real 2026-10-24: `routes` checks `agent-custom-tools`, `agent-shell-search`, `mcp_connector`, `respfeat-computer`, `responses_basic`, `responses_custom_tool`, `responses_lifecycle`, `vision_input`, `vllm_responses_stream_sequence`, `web_search_provider` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B, multi) + `wire` (SDK matrix, 76 rows each, jobs `1024-112352-00-realcheck-wire` 3B, `1024-142541-00-realcheck-wire08` 0.8B, `1024-142543-00-realcheck-wire9b` 9B-4bit); earlier: real 2026-10-06: `routes` + `wire` (create, stream, tools, `json_schema`, `previous_response_id`, conversation, background, input image, `web_search` and MCP against a fake backend, WS). `generate: false`, `include`, `truncation`, `max_tool_calls`, `namespace` / `custom` tools, `developer` messages: unit `n` is not an OpenAI Responses field; Yunshu accepts it as an extension on non-streaming requests only (one output message per choice), and `n > 1` with `stream: true` is a 400 by design. |
| Stored Responses retention (`store: true`, `previous_response_id`) | documented | Held in memory only (lost on restart): the 1024 most recent responses and at most `YUNSHU_RESPONSES_STORE_MAX_BYTES` (default 256 MiB, 0 = no byte cap; typical turn 2-20 KiB, an agent turn with large tool outputs 100 KiB - 1 MiB). Least recently used (read or written) go first; the newest is always kept. A queued or in-progress response is never evicted (its payload is the only record while it generates). An evicted or foreign id answers 404 `previous_response_not_found` (also when it is an ancestor in a chain, and also from `POST /v1/responses/compact` and a Responses request's `context_management` over a chain, which no longer summarize a truncated history), and the byte evictions are counted as `evicted_by_bytes` in `GET /v1/yunshu/memory` (`host_structures`, `stored_responses`). | unit `test_stored_responses_byte_cap.py` |
| `GET/DELETE /v1/responses/{id}`, `POST /v1/responses/{id}/cancel` | kept, fixed | Cancelling a running background response answers `status: "cancelled"` (it answered the `in_progress` snapshot) and a poll agrees; cancelling a finished response returns it unchanged. | real 2026-10-24: `routes` checks `agent-custom-tools`, `responses_lifecycle` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` lifecycle (create `store` -> retrieve -> input_items -> chain -> background cancel -> delete -> 404) on 0.8B and 3B |
| Responses tools `code_interpreter`, hosted `shell` (`environment` `container_auto` / `container_reference`) | added, opt-in | Run by the server inside srt (`YUNSHU_CODE_EXECUTION`). `code_interpreter_call` items (`code`, `container_id`, `outputs` logs and images with `include: ["code_interpreter_call.outputs"]`), `shell_call` + `shell_call_output` items, the streaming events `response.code_interpreter_call.*`, `response.code_interpreter_call_code.*`, `response.shell_call_command.*`, `response.shell_call_output_content.*`, `container_file_citation` annotations for files the code made; `container` id or `auto` (reused through `previous_response_id`); `tool_choice` `{type: code_interpreter}` / `{type: shell}`. A `shell` tool with a `local` environment comes back as a `shell_call` for the client. `programmatic_tool_calling` and skills are not implemented. | real 2026-10-24: `routes` openai 3.x SDK via `codeexec2_real` (Qwen2.5-3B: plain, stream, state across responses, file output with citation and download, hosted shell, job 1024-141700-00-codeexec2-small6; after merging main, all steps again plus `background: true` with `code_interpreter` polled to completion, job 1024-154141-00-codeexec2-small8-merged; Qwen3.8-27B: SHA-256 CSV verified with hashlib, hosted shell, job 1024-141444-00-codeexec2-big1); unit |
| `background: true` with `stream: true` and with server tools; `GET /v1/responses/{id}?stream=true&starting_after=N`; custom tools beside server tools | added | The generation outlives the HTTP request; its events are kept in memory (64 responses, lost on restart; `YUNSHU_BG_STREAM_MAX_FRAMES`, default 65536, caps the frames kept per stream, and a reconnect with `starting_after` older than the oldest kept frame is a 410 instead of a replay with a gap; `YUNSHU_BG_STREAMS_MAX_LIVE`, default 64, caps unfinished streams, a new one past the cap is a 429 `rate_limit_exceeded`) and a reconnect replays from any `sequence_number`; cancel keeps `cancelled`. `web_search` / `mcp` work in background mode, and `custom`, `local_shell`, `tool_search`, `computer` can be combined with them (the client call ends the response). Streaming a response that was not created with background + stream is a 400 `response_not_streamable`. | real 2026-10-24: openai 3.31 SDK, Qwen2.5-3B (1024-124118-00-apigaps-bg2: stream, resume after 3, cancel mid-stream; 1024-115038-00-apigaps-st: background + web_search, background stream + web_search, custom + web_search); unit `test_responses_background_stream.py`, `test_responses_background_cancel.py` |
| `GET /v1/responses/{id}/input_items` | added | The stored response's own input as Responses items (`message` with `input_text` / `input_image`, `function_call`, `function_call_output`), `limit` 1-100, `order` (`desc` default), `after` / `before` cursors. `instructions` and system / developer messages are not listed (like the hosted API); history through `previous_response_id` belongs to the earlier responses. The route was missing (the SDK's `input_items.list` got a 404). | real 2026-10-24: `routes` checks `responses_lifecycle` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (SDK `input_items.list`) |
| `POST /v1/responses/compact` | kept | Server-side compaction: returns a `compaction` item the next request takes as input. A `previous_response_id` chain with a missing (evicted, deleted, foreign) response is 404 `previous_response_not_found` naming the missing id, as on the generation path; it never compacts a truncated history. All server-side compaction (this route, `compaction_trigger`, `context_management` here and on Messages) asks for the summary as the conversation's next turn: the same route, system prompt, tools, items and thinking mode, so the prefix cache holds it; tool calls are never run or returned, and no output setting of the request (schema, stop strings, token limit, penalties, forced tool) applies to it. The summary is asked for on its own through chat completions (and reads the conversation again) when the request has server-side tools, when the history needs several passes to fit the window, or when the turn gives no text or an implausibly short one. | real 2026-10-24: `routes` checks `responses_compact`, `responses_compact_history` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (SDK `responses.compact`, then the output used as input) |
| `POST /v1/responses/input_tokens` | added, fixed | The input tokens a request would use. It counted the raw text (no chat template, no tools, no history): 14 against a usage of 28. It now builds the prompt like generation (instructions, input items, conversation, compaction items, `previous_response_id` chain, function tools rendered natively when the template does it, injected otherwise) and counts the rendered template. Not counted: server-side tool definitions, the assistant prefill of a forced `tool_choice` on an engine without native tools, the compaction a `context_management` threshold would trigger. | real 2026-10-24: `routes` checks `responses_input_tokens` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes`, equal to the real call's `usage.input_tokens` for plain, tools, `previous_response_id` and conversation requests (0.8B, 3B) |
| `POST/GET/DELETE /v1/conversations`, `GET /v1/conversations/{id}`, `POST /v1/conversations/{id}`, `POST/GET /v1/conversations/{id}/items`, `GET/DELETE /v1/conversations/{id}/items/{item_id}` | added | Local conversation store (`YUNSHU_CONVERSATIONS_DIR`); a Responses request with `conversation` prepends its items and appends the turn. | real 2026-10-06: `routes` (SDK create / retrieve / update / items create, list, retrieve, delete / delete, and a response appended to it) |
| `POST /v1/embeddings` | kept | `dimensions`, `encoding_format=base64`, token-id input, L2-normalised, empty input 400. Multimodal (`Qwen3-VL-Embedding`, EmbeddingGemma 2: text / image / audio / video) as an extension: object items, vLLM-style `messages`, `task`, `instruction` (docs/API.md). | real 2026-10-06: `routes` served on Qwen3-Embedding-0.6B (SDK typed): 1024 dimensions, unit length, similar > unrelated, a batch equals the singles, `dimensions=256`, base64, empty input 400. Multimodal (`Qwen3-VL-Embedding`): unit + audit. Also answers on chat models used as embedders (not a served-path check) |
| `GET /v1/models`, `GET /v1/models/{id}` | kept, extended | Works for every modality. Each item is the model's card in every dialect: OpenAI spec, Anthropic `ModelInfo`, OpenRouter, vLLM, LM Studio, plus the full card under `yunshu`. See [Model cards](#model-cards). | real 2026-10-24: `routes` checks `models` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (`openai` and `anthropic` SDKs, list + retrieve) on 0.8B, 3B and the multi-model server |
| `POST /v1/audio/transcriptions`, `/v1/audio/translations` | kept | Translation needs a Whisper model (other ASR models answer 501 with the reason). | real 2026-10-06: `routes` served on Qwen3-ASR-1.7B-bf16: the Qwen3-TTS output transcribed back and matched to the input text (json, `verbose_json`, text, srt, vtt), a non-audio upload is a 400. Translations: only Whisper-family models translate; Qwen3-ASR answers the documented 501 (error path). real 2026-10-06 whisper-large-v3-mlx (M5; the M3 run waits for the allowlist to reach the daemon): Chinese speech made by Qwen3-TTS ("今天天气很好，我们一起去公园散步吧。") came back as "The weather is very good today, let's go for a walk in the park." (json, SDK, `response_format=text`)  real 2026-12-13 (M5, gpuq jobs `1213-204200-00-s36-win-A-s40` and `1213-204201-00-s36-win-B-s40`, a private server with Qwen4 decoding one or two streams): the route served whisper-small-mlx, whisper-large-v3-mlx, Qwen3-ASR-1.7B-bf16, cohere-transcribe-2.0 and cohere-transcribe-2.0-nano on a Kokoro-made sentence (`language=en`, `temperature=0`; WER 0.048, the one "nine" written as 9, and 0.0 for Qwen3-ASR) back to back for 10 s per cell with the main model decoding; Cohere language detection, word times and 14-language parity were measured through the engine, not over HTTP |
| `POST /v1/audio/speech`, `/v1/audio/speech/stream` | kept | MP3 by default (stream: PCM). | real 2026-10-06: `routes` served on Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16: valid 24 kHz WAV of plausible duration and non-silent (one-shot, SDK, and the SSE stream: header, audio chunks, done); mp3 / opus / aac / flac are encoded in process (PyAV, `audio` extra); a failed encode or a missing PyAV is a 503 that says so |
| `GET /v1/audio/voices` | kept | Used by `yunshu voices`. | real 2026-10-24: `routes` checks `respfeat-voices` (M5, gpuq job `1024-141424-00-realcheck-routes2`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` on the TTS server |
| `POST /v1/images/generations` (+ `/stream`), `/v1/images/edits`, `/v1/images/variations` | kept | `edits` and `variations` take multipart/form-data like the OpenAI SDK sends (JSON with a base64 `image` also works); they accepted only JSON, so `client.images.edit(...)` was a 400. | real 2026-10-06: `routes` served on Z-Image-Turbo-MLX-4bit: generations (+ `/stream`), edits and variations through the SDK return a valid 256x256 PNG (2 steps), the same seed gives the same image, a bad size is a 400 |
| `POST /v1/ocr` | kept, extension | GLM-OCR. Not an OpenAI route; kept because `yunshu ocr` and the release gate use it. | real 2026-10-06: `routes` served on GLM-OCR-bf16: a rendered text image returns its text, a non-image upload is a 400; Qwen3.5-0.8B reads an image through the VLM fallback, Qwen2.5-3B answers 503 naming the fix |
| `WS /v1/realtime` | kept | OpenAI Realtime, GA schema (what `client.realtime.connect()` speaks) or beta with `OpenAI-Beta: realtime=v1`. Differences from the hosted API are listed in [TRANSPORTS.md](../../frontend/docs/guides/transports.mdx); `scripts/dev/realtime_conformance.py` is the SDK conformance script. | real 2026-10-24: `routes` checks `realtime_lazy_load`, `ws_realtime` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B, multi); voice cascade and transcription-only session, M5: `realtime_voice_cascade` (job `1024-155915-00-realcheck-omni`: gemma-4-e2b-it-4bit + Qwen3-ASR-1.7B + Qwen3-TTS, spoken "The secret word is pineapple." in, same words in `input_audio_transcription.completed`, 96-104 KB of speech out, GA and beta paths) and `realtime_transcription_only` (job `1024-181537-00-realcheck-omni2`: `?intent=transcription`, GA `session.update` type transcription and beta `transcription_session.update`: the committed speech is transcribed, no `response.*` event, `response.create` answers `transcription_only`). Native Qwen3-Omni speech: not re-run (earlier evidence below); earlier: real 2026-10-06: `routes` raw-socket text turn (`session.created` -> `response.done` with usage) and a disconnect mid-response on 0.8B and 3B. Voice turn, real 2026-10-06 (M5): cascade on gemma-4-e2b-it-4bit + Qwen3-ASR-1.7B + Qwen3-TTS (spoken "The secret word is pineapple." in; `input_audio_transcription.completed` carries the same words; 150 KB of speech out) and native speech on Qwen3-Omni-30B-A3B-4bit. The SDK conformance script: unit (fake engine) |
| `WS /realtime` | kept | Legacy path, beta schema. | real 2026-10-24: `routes` checks `realtime_lazy_load`, `ws_realtime` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B, multi); voice cascade and transcription-only session, M5: `realtime_voice_cascade` (job `1024-155915-00-realcheck-omni`: gemma-4-e2b-it-4bit + Qwen3-ASR-1.7B + Qwen3-TTS, spoken "The secret word is pineapple." in, same words in `input_audio_transcription.completed`, 96-104 KB of speech out, GA and beta paths) and `realtime_transcription_only` (job `1024-181537-00-realcheck-omni2`: `?intent=transcription`, GA `session.update` type transcription and beta `transcription_session.update`: the committed speech is transcribed, no `response.*` event, `response.create` answers `transcription_only`). Native Qwen3-Omni speech: not re-run (earlier evidence below); earlier: real 2026-10-06: same checks as `/v1/realtime` (`routes`); voice turn on the beta schema (`modalities`) on the same cascade (gemma-4-e2b-it-4bit + ASR + TTS) and on Qwen3-Omni-30B-A3B-4bit (M5) |
| `POST /v1/realtime/client_secrets`, `POST /v1/realtime/sessions`, `POST /v1/realtime/transcription_sessions` | added | Ephemeral keys for browser / device clients. The caller authenticates normally and gets an `ek_...` value (default 600 s, `expires_after.seconds` 10-7200 else 400) with the effective session (GA `realtime` or `transcription`, or the beta shapes). The `/v1/realtime` socket accepts the secret as its bearer token until it expires, starts with that session configuration and the secret's session id, and a secret can open several sockets. In memory only; a restart drops every secret. A transcription session (`?intent=transcription`, a transcription secret, GA `session.update` with `session.type: "transcription"`, or the beta `transcription_session.update` answered by `transcription_session.updated`) transcribes committed audio with the loaded ASR model (`conversation.item.input_audio_transcription.completed`) and answers `response.create` with a `transcription_only` error; its transcription settings: `model` picks the ASR model (a registered one that is not loaded is loaded on demand: `session.updated` carries `x_yunshu_notice` while it loads and again when it is ready, audio sent meanwhile is kept) and `language` is passed to engines that take one; `prompt`, `keywords`, `delay` are echoed, not acted on. Expiry prevents new connections, not already accepted sessions. | real 2026-10-24: `routes` checks `realtime_client_secrets` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit: the real `openai` SDK (`realtime.client_secrets.create`, `beta.realtime.sessions` / `transcription_sessions`) and a TestClient websocket with a static token set (secret accepted and applied, unknown or expired refused). real 2026-10-08 (M5, 0.8B): `routes` check `realtime_client_secrets` passed (same job: an `ek_` secret opens `/v1/realtime`, session id and instructions applied, a text turn ends in `response.done`, beta sessions, TTL 1 is 400) |
| Realtime events added 11-26 | added | `conversation.item.retrieve` answers `conversation.item.retrieved` (`item_not_found` error otherwise); input transcription sends several `.delta` events as the text is decoded (Qwen3-ASR, Cohere and the omni model per token, Whisper per 30 s window; a model that takes audio as it arrives, such as Voxtral Realtime, while the person is still speaking), then `.completed` with the whole transcript and its duration `usage`; `audio.output.speed` (0.25-1.5) is validated, echoed and passed to TTS. Accepted and not acted on: GA `tracing`, `truncation`, `prompt`, `include` (no transcription logprobs), `eagerness`; `semantic_vad` runs the Fish ATD detector when `YUNSHU_REALTIME_TURN_MODEL` is set, else `server_vad`; MCP tools in a Realtime session and `input_audio_transcription.segment` are not implemented. | unit (`test_realtime_item_retrieve.py`); real: `gateway_sdk_real.py` (`openai` GA + beta clients) |
| `POST /v1/realtime/calls` (WebRTC) | optional extra | `yunshu[webrtc]`: SDP offer/answer, GA data channel, PCM/RTP audio. No public ICE relay. Missing extra: 503 and WebSocket alternative. See [TRANSPORTS.md](../../frontend/docs/guides/transports.mdx). | real 2026-10-24: `routes` checks `respfeat-webrtc` (M5, gpuq job `1024-141424-00-realcheck-routes2`; Qwen2.5-3B, Qwen3.5-0.8B); aiortc 1.15.0 peer through the `openai` SDK `realtime.calls.create`: SDP answer, the `oai-events` data channel delivers `session.created`, a text turn over it ends `response.done` completed. Audio over RTP: unit (two-peer tests), not exercised on a real server |
| `WS /v1/responses` | kept | OpenAI Responses WebSocket mode (`client.responses.connect()`): `response.create` in, raw `response.*` events out, `stream_id` lanes. | real 2026-10-24: `routes` checks `ws_responses`, `ws_responses_sdk` (M5, gpuq job `1024-112350-00-realcheck-routes`, `1024-141424-00-realcheck-routes2`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` raw socket (two chained turns, malformed message, disconnect mid-generation) + SDK `client.responses.connect()` on 0.8B and 3B; unauthenticated upgrade refused (multi-model server with a token) |
| `WS /v1/stream` | kept, extension | Yunshu protocol: many chat.completions / completions / responses / messages requests on one socket, cancel / stop / max_tokens update by id, heartbeats, backpressure. Anthropic has no official WebSocket mode. | real 2026-10-24: `routes` checks `ws_stream` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (all four APIs on one socket, cancel by id, malformed message, disconnect mid-generation) on 0.8B and 3B |
| Unix socket (`yunshu serve --uds PATH`) | kept | Same app; `curl --unix-socket`, httpx `uds=`. | unit + audit |
| HTTP/2 (h2c) | not offered | uvicorn is HTTP/1.1 only; see [TRANSPORTS.md](../../frontend/docs/guides/transports.mdx). | not offered |
| `POST/GET /v1/files`, `GET/DELETE /v1/files/{id}`, `GET /v1/files/{id}/content` | added | Local file store (`YUNSHU_FILES_DIR`, 512 MB per file). OpenAI shape, or the Anthropic Files shape when the request carries `anthropic-version`. unit + OpenAI SDK. | real 2026-10-24: `routes` checks `files` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` lifecycle (SDK upload, list, retrieve, content, delete, 404 after delete; Anthropic Files shape: upload, list, metadata, download of an uploaded file refused 403 like the hosted API, `document` block by file id) |
| `POST/GET /v1/containers`, `GET/DELETE /v1/containers/{id}`, `POST/GET /v1/containers/{id}/files`, `GET/DELETE /v1/containers/{id}/files/{file_id}`, `GET /v1/containers/{id}/files/{file_id}/content` | added, opt-in | OpenAI containers API over the code execution containers (off: `400`, no srt: `503`). Ids `cntr_...` / `cfile_...`; `expires_after` (anchor `last_active_at`) is the idle lifetime capped by `YUNSHU_CODE_EXECUTION_TTL_MIN`, `memory_limit` a ceiling under `YUNSHU_CODE_EXECUTION_MEMORY_MB`, `network_policy` can only narrow `YUNSHU_CODE_EXECUTION_NETWORK_ALLOW`; `skills` / `domain_secrets` refused; files are `/mnt/data/<name>` (`source` user or assistant), upload by multipart `file` or Files API `file_id`; delete answers `204`; owner-scoped. See [CODE_EXECUTION.md](../../frontend/docs/guides/code-execution.mdx). | real 2026-10-24: `routes` openai 3.x SDK via `codeexec2_real` (create, retrieve, list, files create / list / retrieve / content / delete, delete, 404 after delete; job 1024-141700-00-codeexec2-small6, 1024-141444-00-codeexec2-big1); unit |
| `POST/GET /v1/batches`, `GET /v1/batches/{id}`, `POST /v1/batches/{id}/cancel` | added | JSONL input file, one background worker calling this server over loopback, resumes after a restart; output and error files. unit + OpenAI SDK. | real 2026-10-24: `routes` checks `batches` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (SDK: file -> create -> poll -> output file rows -> cancel an in-flight batch -> cancelled; bad input file 4xx) |
| `/v1/fine_tuning`, `/v1/moderations`, `/v1/assistants`, `/v1/vector_stores`, `/v1/uploads` | not applicable | Hosted-platform features with no local-engine meaning. | not applicable |

### Chat completions: parameters and fields

| Item | Status | Verified |
|---|---|---|
| `messages` (system, developer, user, assistant, tool; content parts; `image_url`) | implemented (image needs a VLM; audio input on omni models) | real 2026-10-06: `wire` (system, user, assistant, tool messages) and `routes` (`image_url` on 0.8B; image block on gemma-4-e2b-it-4bit answers "blue"). Messages has no audio block (Anthropic API). `developer` role: unit |
| `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `n`, `seed`, `stop`, `presence_penalty`, `frequency_penalty`, `logit_bias` | implemented | real 2026-10-06: `max_tokens` / `max_completion_tokens` (`wire` truncation). The sampling fields, `n`, `seed`, `stop` lists beyond single characters, `logit_bias`: unit. Omitted sampling fields take the model's `generation_config.json` value, else the API default (see [Sampling defaults](../../frontend/docs/guides/sampling.mdx)). `do_sample: false` in `generation_config.json` means greedy (temperature 0), as HF `GenerationConfig` defines it; the OpenAI and Anthropic references define no default for that key |
| `user` | accepted, logged only (no effect on generation, caching or routing) | unit: written to the request log only (`routers/chat.py`) |
| `prompt_logprobs` | implemented on text and all round-driver layers; non-streaming chat choices and single-prompt completions return `[null, {token_id, logprob, top_logprobs?}, ...]`; `0` scores realized tokens only. Scoring recomputes the prompt, bypassing APC/replay restore; readouts are reduced in bounded chunks. | unit: tiny generic / Flash-Next reference and gateway round-trip tests; M5 packed tiny test PASS; 27B real HTTP oracle (2026-11-09): two 23-token prompts, exact plain-forward realized/top-3 scores (max error 0), APC restore bypassed; yv identity: 12 cells, 0 mismatches |
| `logprobs`, `top_logprobs` (also streamed) | implemented | unit (scripted engine); audit on the batch runner |
| `logprobs` count | one entry per generated token, `len(entries) == usage.completion_tokens`, including the reasoning tag tokens (`<think>`, `</think>`) that show no text (before: those two were dropped, 47 entries for 48 tokens on Qwen3.8-27B) | unit `test_think_tag_logprobs` (engine events and the completions format); real-server cell `declp` (entries == `usage.completion_tokens`) |
| `tools`, `tool_choice` (`auto`, `none`, `required`, named function), `parallel_tool_calls`, tool result messages | implemented; streamed `tool_calls` deltas | real 2026-10-06: `wire` (`auto`, `none`, `required`, named, `parallel_tool_calls: false`; stream and not) on 0.8B, 3B, 9B-4bit |
| `response_format` `json_object`, `json_schema` (strict) | implemented (constrained decoding) | real 2026-10-06: `wire` (`json_schema`, stream and not; chat, Responses, Ollama). `json_object`: unit |
| `stream`, `stream_options.include_usage` | implemented; the usage chunk has empty `choices` | real 2026-10-06: `wire` + `routes` (usage-only chunk, usage equal to the non-stream call) |
| `reasoning_effort`, `enable_thinking` | implemented; `reasoning_content` carries the reasoning | real 2026-10-06: thinking on Qwen3.5 (`wire` usage `reasoning_tokens`). Effort levels and template mapping: unit |
| `store`, `metadata` | implemented: `store: true` keeps the completion for the stored-completions routes (at most 16 string `metadata` pairs) | unit `test_chat_stored_completions.py` |
| `service_tier` | accepts tier strings; unknown words are named in `ignored_fields`; response reports actual processing tier `default`, streamed too | unit `test_wire_usage_invariants.py` |
| `audio` output modality | not applicable here (use `/v1/audio/speech` or Realtime) | not applicable |
| Finish reasons `stop`, `length`, `tool_calls` | implemented | real 2026-10-06: `wire` (`stop`, `length`, `tool_calls`; stop sequences on Messages) |
| Errors `{error:{message,type,param,code}}`, 400 / 401 / 404 / 429 / 500 / 503 | implemented, also for streaming errors before the first chunk and for malformed JSON | real 2026-10-06: `wire` error requests (all four dialects, status and shape) and every `routes` error answer; 401 / 404 / 400 seen. 429 / 500 / 503 shapes: unit |

## Anthropic

| Route | Status | Notes | Verified |
|---|---|---|---|
| `POST /v1/messages` (and `/messages`) | kept, fixed | `system` (string or blocks with `cache_control`), `tools`, `tool_choice` (`auto`, `any`, `tool`, `none`), `thinking` (`budget_tokens` must be < `max_tokens`), `stop_sequences` (`stop_reason: stop_sequence` and the matched string, streaming and not), `metadata`, `top_k`, `tool_use` / `tool_result` / `image` (base64; a 400 on a text-only model, like OpenAI `image_url`) / `document` (text source) blocks. Streaming: `message_start`, `content_block_start/delta/stop` (`text_delta`, `thinking_delta`, `input_json_delta`), `message_delta`, `message_stop`. Usage includes `cache_read_input_tokens` and `cache_creation_input_tokens`. | real 2026-10-24: `routes` checks `agent-anthropic-client-tools`, `agent-documents-citations`, `mcp_connector`, `messages`, `respfeat-citations`, `vision_input`, `web_fetch_ssrf`, `web_search_provider` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B, multi) + `wire` (SDK matrix, 76 rows each, jobs `1024-112352-00-realcheck-wire` 3B, `1024-142541-00-realcheck-wire08` 0.8B, `1024-142543-00-realcheck-wire9b` 9B-4bit); earlier: real 2026-10-06: `routes` + `wire` (SDK; stream and not, tools, `tool_choice`, stop sequences, image block on 0.8B, 400 on 3B, the `/messages` alias). `thinking.budget_tokens`, `cache_control` breakpoints, `document` text source, `top_k`, `metadata`: unit |
| `POST /v1/messages/count_tokens` | kept | Counts system, messages, tools, images. Tools are rendered the way generation renders them (natively when the chat template does it), so the count equals the call's usage (it counted an injected prompt generation no longer uses: 101 against 272). | real 2026-10-24: `routes` checks `agent-documents-citations`, `count_tokens` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (SDK): equal to the real call's usage without and with tools; alias path; 400 without messages |
| API version `2026-10-21` (`anthropic-version`, `Authorization: Bearer`, `role: "system"`) | added | Requests with `anthropic-version` 2026-10-21 or later (Python `anthropic` 2.x, TypeScript 1.x, `ant` 2.x send it) get the official 400 `invalid_request_error` for a `document` block directly in an `assistant` message (documents nested in tool results stay accepted) and for a non-empty `citations` array on `text` blocks in `user` messages (also inside `search_result`; assistant citations and `citations: {enabled: true}` stay accepted), on `/v1/messages`, `/v1/messages/count_tokens` and every request of a Message Batch (400 at creation, `requests.N.params.messages...`). `2023-06-01` or no header: unchanged. `temperature` / `top_p` / `top_k` are not rejected (hosted API: 400 at 2026-10-21; local sampling stays configurable). The SDK's Bearer key authenticates (also the `x-api-key` form). `role: "system"` entries in `messages` are lifted into the system prompt; beta `clear_at: "next_user_message"` drops the message once a later `user` message exists; a system message with only `output_config` is accepted and dropped, per-message `output_config.effort` is **planned** (effort applies from the top-level `output_config`). Beta `thread` (server-held conversation state) and `speed` are accepted and ignored (clients resend history). | unit: `tests/unit/test_anthropic_version_2026.py` (anthropic 2.2.0 SDK against the app: Bearer, 400s on both versions, batch, system role, `clear_at`). real 2026-10-23 (M5, Qwen2.5-3B-Instruct-4bit, token auth, anthropic 2.2.0 SDK; gpuq job `1023-231704-00-anth1021-real`, `scripts/research/anth1021_real.py`): plain, stream, forced tool call, count_tokens, 2026-10-21 document-in-assistant 400, same body on 2023-06-01 200, citations-in-user 400 (messages and count_tokens) and 200 on the old version, batch creation 400, `role: "system"`, `clear_at`, wrong key 401 |
| `POST /v1/messages` with `web_search_20250305`, `web_fetch_20250910` | added | Server tools, run inside the generation loop: `server_tool_use` + `web_search_tool_result` / `web_fetch_tool_result` blocks, text with `citations` (`web_search_result_location`), `max_uses`, `allowed_domains` / `blocked_domains`, `user_location`, `usage.server_tool_use`, `pause_turn` at the iteration cap. Search defaults to the keyless sources (Wikipedia plus the weather and news feeds; DDG HTML is opt-in with `YUNSHU_WEB_DDG=1`); when disabled, `web_search_tool_result_error` `unavailable` with an `x_yunshu` hint. SDK (`messages`, `beta.messages`) + unit + Claude Code end to end. See [Server-side tools](#server-side-tools). | real 2026-10-24: `routes` checks `agent-anthropic-client-tools`, `agent-documents-citations`, `mcp_connector`, `messages`, `respfeat-citations`, `vision_input`, `web_fetch_ssrf`, `web_search_provider` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B, multi); earlier: real 2026-10-06: `routes` against a fake SearXNG (forced `web_search`: `server_tool_use` + `web_search_tool_result`, `max_uses`, stream assembled by the SDK, `usage.server_tool_use`); no provider configured (the `unavailable` error blocks); `web_fetch` of a loopback page refused with `web_fetch_tool_result_error`. Citations, `allowed_domains`, `pause_turn`, a real search provider and a real page fetch: unit |
| `POST /v1/messages` with `mcp_servers` (beta `mcp-client`) and `mcp_toolset` | added | The gateway connects to the named MCP servers (streamable HTTP or legacy SSE) and runs their tools: `mcp_tool_use` / `mcp_tool_result` blocks, `authorization_token`, `tool_configuration.allowed_tools`, per-tool enable. | real 2026-10-24: `routes` checks `agent-anthropic-client-tools`, `agent-documents-citations`, `mcp_connector`, `messages`, `respfeat-citations`, `vision_input`, `web_fetch_ssrf`, `web_search_provider` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B, multi); earlier: real 2026-10-06: `routes` against a fake MCP server (initialize, tools/list reach it; tool call when the model makes one). `authorization_token`, `allowed_tools`, per-tool enable: unit |
| `thinking: {type: "adaptive"}`, `output_config.effort` | partial | `adaptive` uses the local model's template default; effort maps to `reasoning_effort`. | unit; Claude Code census |
| `context_management` (`clear_tool_uses_20250919`, `clear_thinking_20251015`, `compact_20260112`) | implemented | The edits run before generation; the reply carries `context_management.applied_edits` (in `message_delta` when streaming) and `count_tokens` returns `original_input_tokens`. `compact_20260112` summarizes with the served model (the Responses compaction machinery; how the summary is asked for: see `POST /v1/responses/compact` above) when the input crosses `trigger` (default 150000, minimum 50000), prepends a `compaction` block (`compaction_delta` streamed, `usage.iterations`), supports `instructions` and `pause_after_compaction` (`stop_reason: compaction`), and a compaction block sent back replaces the earlier turns. `count_tokens` does not compact. An unknown edit type or a trigger below 50000 is a 400. Compaction repeats whenever the trigger is crossed again, inside one task too: the block (and the Responses compaction item) holds the summary, the current task and the newest tool call / result pairs word for word (up to a quarter of the trigger), so later turns render the same text. Unlike Anthropic, which ignores everything before the block, the newest user message with a picture from before it is still sent, right behind the summary (a client that cuts its history itself loses it). | real 2026-10-24: anthropic 2.2 SDK, Qwen2.5-3B (gpuq 1024-113054-00-apigaps-cm: 3 tool uses cleared, input 1114 -> 336, stream and count_tokens; 1024-141525-00-apigaps-compact2: 57689-token history compacted, pause, round trip 162 input tokens, block then text); unit `test_anthropic_context_management.py` |
| `thinking.display` (`summarized`, `omitted`, `updates`) | implemented with local limits | `omitted` / `updates` hide reasoning in streaming and non-streaming responses without changing generation or usage. Local models have no separate Claude progress-update channel. Omission of `display` retains local visible reasoning. Thinking streams emit `signature_delta` before block stop; hidden reasoning round-trips in Yunshu's local opaque signature envelope (base64, not encryption or authentication); visible reasoning remains unsigned. | real 2026-10-22: 27B census thinking.display probes 6/6 (gpuq 1022-201925; base 1022-194030 0/6); unit `test_anthropic_thinking_display.py` |
| `POST/GET /v1/messages/batches`, `GET .../{id}`, `.../{id}/results`, `.../{id}/cancel`, `DELETE .../{id}` | added | Message Batches over the same loopback worker as `/v1/batches`; results JSONL. unit. | real 2026-10-24: `routes` checks `messages_batches` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (SDK: create -> poll -> results -> cancel an in-flight batch -> delete -> 404) |
| `POST/GET /v1/files` (Anthropic Files, beta `files-api-2025-04-14`) | added | Same paths as OpenAI Files, dispatched on `anthropic-version`; `document` / `image` blocks with `source: {type: "file"}` are inlined before generation. | real 2026-10-24: `routes` checks `files` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (SDK `beta.files`: upload, list, metadata, delete; a `document` block by file id is inlined) |
| `GET /v1/models`, `GET /v1/models/{id}` | kept, extended | Same route as OpenAI. `ModelInfo` is complete: `display_name`, `created_at`, `max_input_tokens`, `max_tokens` and the `capabilities` object (`thinking`, `effort.{low,medium,high,xhigh,max}`, `image_input`, `structured_outputs`, ...). Verified with `anthropic.models.list/retrieve`. | real 2026-10-24: `routes` checks `models` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (`openai` and `anthropic` SDKs, list + retrieve) on 0.8B, 3B and the multi-model server |
| Errors `{type:"error", error:{type,message}}` | implemented | `invalid_request_error`, `authentication_error`, `permission_error`, `not_found_error`, `request_too_large`, `rate_limit_error`, `api_error`, `overloaded_error`. | real 2026-10-06: `wire` Anthropic error requests and every Anthropic-dialect `routes` error (batches, files, count_tokens, image on a text model); all seen as `{type: error, error: {type, message}}` |
| `x-api-key`, `anthropic-version`, `anthropic-beta` headers | accepted | `x-api-key` is honoured as the bearer token when `YUNSHU_AUTH_TOKEN` is set. | real 2026-10-06: `routes` (token as `x-api-key` on the multi-model server) |
| Code execution (`code_execution_20250522`, `_20250825`, `_20260120`, `_20260521`; sub-tools `bash_code_execution`, `text_editor_code_execution`, `code_execution` (Python); `container`, `container_upload`; `allowed_callers` on client tools) | added, opt-in | Runs locally inside Anthropic's sandbox-runtime (srt) when `YUNSHU_CODE_EXECUTION=1`: result blocks and error codes as the official docs, `container {id, expires_at}` reuse, Files API `$OUTPUT_DIR` capture, streaming. `20250522` is Python-only (fresh process per call), `20250825` bash and editor, `20260120` / `20260521` add a Python REPL whose state persists per container (killed and replaced cleanly on timeout, memory overrun, output overflow, idle or delete). Programmatic tool calling: a client tool with `allowed_callers` is an async Python function in the interpreter; the turn ends with `tool_use` blocks that carry `caller`, and the next request (with the `container`) continues the cell. Off: `400`; srt missing: `503`. No Content Credentials. See [CODE_EXECUTION.md](../../frontend/docs/guides/code-execution.mdx). | real 2026-10-24: `routes` anthropic 2.x SDK via `codeexec2_real` (Qwen2.5-3B: Python REPL state across two requests, programmatic tool call with pause and resume, job 1024-141700-00-codeexec2-small6; Qwen3.8-27B: parallel programmatic tool calls, job 1024-141444-00-codeexec2-big1); earlier bash / editor checks `codeexec_real` (jobs 1024-002732-00-codeexec-small2, 1024-002723-00-codeexec-27b); unit |
| Computer use, memory and other hosted server tools | not applicable | Hosted services without a local meaning. | not applicable |

## Server-side tools

The two APIs let the model call tools the *server* runs. Yunshu runs them inside the generation loop, off the
MLX thread: generate, the model calls a server tool, the tool runs (async, with timeouts), the result is
appended, generation continues. Every round re-renders the same conversation plus the new turn, so the prefix
cache serves the shared prefix and a continuation prefills only the new tokens (per-round
`input_tokens` / `cache_read_input_tokens` are in `x_yunshu.server_tools.round_usage`).

| Tool | Anthropic | OpenAI Responses |
|---|---|---|
| Web search | `web_search_20250305` | `web_search`, `web_search_preview` |
| Web fetch | `web_fetch_20250910` | not part of the API |
| MCP connector | `mcp_servers` + `mcp_toolset` | `{type: "mcp"}` |
| Code execution (opt-in, [guide](../../frontend/docs/guides/code-execution.mdx)) | `code_execution_20250522` and later | `code_interpreter`, hosted `shell` |

Configured MCP servers can be selected without a URL: Responses `{type:"mcp",server_label:"design"}`,
Messages `mcp_servers:[{type:"url",name:"design"}]`, Chat extension `mcp_servers:["design"]`. Streaming and non-streaming
use the existing loops, alongside web search and client tools. Admin rights and the outward gate are required.
`allowed_tools` applies at discovery and execution; `auto_approve` is the operator ceiling. Responses asks for approval;
Messages and Chat withhold tools needing it and explain why. Full original results reach the client (Chat:
`x_yunshu.mcp`); model context defaults to 16000 characters with an omission notice. Configured servers have per-server
`max_result_chars` and shared `max_concurrent_calls` (default 4). URL servers use 16000 characters and 4 concurrent
calls per server per request. Repeated identical polls respect `min_interval_s` without sleeping; unknown results
are never resent within the loop. See [MCP](../../frontend/docs/api/mcp.mdx). Ollama, Gemini and Realtime have no hosted MCP loop.

Zero-config keyless sources (Wikipedia plus the weather and news feeds; DDG HTML is opt-in with `YUNSHU_WEB_DDG=1`); queries leave the machine. Configured providers take precedence (settings, see [AGENT_COMPAT.md](../../frontend/docs/developers/agent-compat.mdx#server-side-tools)): a self-hosted SearXNG,
Brave, Tavily or Exa for search; `web_fetch` needs no provider and blocks private, loopback and link-local
addresses (also after redirects and DNS resolution). With no provider a search request gets the API's own error
shape and `x_yunshu.server_tools` carries the hint that says how to configure one; `GET /v1/models` shows the
state under `yunshu.server_tools`. The streamed blocks follow the specs; the differences that remain:
`page_age` is whatever the provider returns, `encrypted_content` is an opaque envelope of the result text (a
local server has nothing to hide from its own client), and citations come from the `[n]` markers the model writes
next to the results it used.

## Model cards

`/v1/models` returns more than an id. Every field is derived from the checkpoint files (`config.json`, the chat
template, `generation_config.json`, safetensors headers, `model_index.json`) or from the engine's own routing tables
(`spec_select` for speculative decoding); nothing is guessed from the name except the same embedding / reranker name
rule the engine's own detector uses. Code: `python/yunshu_engine/model_card.py` (card), `python/yunshu_gateway/model_card_formats.py`
(wire formats), `python/yunshu_gateway/model_cards.py` (registry lookup).

One item carries every dialect, since the field names do not collide:

| Dialect | Fields |
|---|---|
| OpenAI | `id`, `object`, `created`, `owned_by` |
| Anthropic | `type: "model"`, `display_name`, `created_at`, `max_input_tokens`, `max_tokens`, `capabilities` (object form; flat LM Studio / vLLM booleans `vision`, `trained_for_tool_use`, `tools`, `function_calling`, `reasoning`, `embedding` ride inside it) |
| OpenRouter | `name`, `canonical_slug`, `description`, `context_length`, `architecture.{modality,input_modalities,output_modalities,tokenizer}`, `pricing` (all `"0"`), `top_provider.{context_length,max_completion_tokens}`, `supported_parameters`, `default_parameters` |
| vLLM | `root`, `parent`, `max_model_len`, `task` (`generate`, `embed`, `score`, `transcription`, `speech`, `image_generation`, `ocr`) |
| LM Studio (`/api/v0/models`, `/api/v1/models`) | its own fields and words, from the card; `/v1/models` carries only `publisher` |
| Ollama (`/api/show`) | `capabilities`, `model_info`, `details` (see above) |
| Yunshu | everything else, nested under `yunshu` so strict parsers ignore it |

### The `/v1/models` contract

Every top-level key belongs to the server or gateway that defines it and carries only its values; a key that does not
apply to a model is left out. LM Studio's and Ollama's routes speak their own vocabularies.

| Keys | Owner | Values |
|---|---|---|
| `id`, `object`, `created`, `owned_by` | OpenAI | string, `"model"`, seconds, `"yunshu"` |
| `type`, `display_name`, `created_at`, `lifecycle` | Anthropic | `lifecycle` is `active` |
| `max_input_tokens`, `max_tokens` | Anthropic | left out where there is no context |
| `capabilities` | Anthropic, Mistral | every key of Anthropic's `ModelCapabilities`, beside Mistral's flat booleans |
| `name`, `canonical_slug`, `description` | OpenRouter | strings |
| `context_length` | OpenRouter | left out for a model without a context (pictures, speech) |
| `architecture` | OpenRouter | inputs `text image audio file video`; outputs `text image video audio speech transcription embeddings rerank decisions`; no output word for a classifier |
| `pricing`, `top_provider` | OpenRouter | all `"0"`; no empty key |
| `supported_parameters` | OpenRouter | only OpenRouter's words (collected from its live model list); the rest is in `yunshu.supported_parameters` |
| `default_parameters` | OpenRouter | object or null |
| `supported_voices` | OpenRouter | speech models that name their voices |
| `root`, `parent`, `max_model_len`, `permission` | vLLM | as vLLM sends them |
| `publisher` | LM Studio | who made the model; left out when unknown |
| `model_type` | OpenRouter | `chat`, else the first of `output_modalities` (`image video speech transcription embeddings rerank decisions audio text`); absent for a classifier, which has no output word there |
| `yunshu` | Yunshu | everything of ours (`kind`, `state`, `size_gb`, `stats`, endpoints, ...) |

`yunshu.request_parameters` says what the route of a picture, speech, recognition or embedding model takes, read from
the engine, in the descriptor shape of OpenRouter's [image models list](https://openrouter.ai/api/v1/images/models)
(`{"type": "enum", "values"}`, `{"type": "range", "min", "max"}`, `{"type": "boolean"}`): size, steps, transparent
background, ControlNet, LoRA; formats, speed, sample rate, languages, cloning (`ref_audio`); translation and
timestamps; embedding `dimensions`.

`GET /model/info` and `/v1/model/info` answer as LiteLLM's proxy does (`model_name`, `litellm_params`, `model_info`
with `mode` and `supported_endpoints`; [litellm 1.115.1](https://github.com/BerriAI/litellm), proxy_server.py
`model_info_v1`, types/utils.py). Open WebUI tells picture models apart with it.

**Clients that judge a model by its name only** (nothing a server says changes it): Cherry Studio 1.6 and Yunxin's
`openai` provider type. Pick a connection type that reads the list: OpenRouter-style (reads `architecture`), vLLM
(reads `model_type`) or LM Studio (`/api/v0/models`); for pictures in Open WebUI, an OpenAI image connection (it asks
`/model/info`).

OpenAI's media fields. A field takes effect or is a `400` that names it; only the caller's identifier (`user`,
`safety_identifier`) is accepted and unused.

| Field | What happens |
|---|---|
| images `output_format` `png` / `jpeg` / `webp`, `output_compression` 0-100 | converted; compression is the encoder's quality, jpeg and webp only |
| images `quality` | when no `num_inference_steps` is given: `low` half the model's steps, `medium` / `auto` its own, `high` 1.5x, `xhigh` / `max` 2x |
| images `stream`, `partial_images` 0-3 | `image_generation.*` / `image_edit.*` events; partial pictures only from a model that decodes previews (fewer may come); one picture per stream |
| images `size: auto` | generations 1024x1024; edits the source picture's size on the 64 px grid |
| images `background: transparent` | only a model with an alpha channel |
| images `moderation` `auto` / `low` | accepted: nothing is filtered |
| images `style`, `input_fidelity`, `complexity`, `frame_*`, `markup`, `svg`, more pictures than the model takes | `400` |
| speech `instructions` (also mlx-audio's `instruct`) | the voice description, for models that take one |
| speech `stream_format: sse` | `speech.audio.delta` / `speech.audio.done` as the model makes the audio: Qwen3-TTS, Orpheus, CSM and Drama-3 (Fish) send a piece every `YUNSHU_TTS_STREAM_INTERVAL`, other models one per text segment; in the `response_format` asked for |
| transcriptions `chunking_strategy: auto` | what happens to every file; a VAD object, `include`, `known_speaker_*` are `400` |
| rerank `max_tokens_per_doc` | each document cut to that many tokens |
| rerank `rank_fields` | the named fields of object documents, joined, are ranked |
| rerank `priority`, embeddings `user` | accepted, changes nothing |

Sources (read 2026-12-25): OpenAI [openai-python 3.68.0 types/model.py](https://github.com/openai/openai-python);
Anthropic [anthropic-sdk-python 2.20.0 types/model_info.py](https://github.com/anthropics/anthropic-sdk-python);
OpenRouter [models API](https://openrouter.ai/docs/guides/overview/models) and
[its live list](https://openrouter.ai/api/v1/models); vLLM
[v0.11.0 `protocol.py`](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/entrypoints/openai/protocol.py);
Mistral [mistralai 3.14.0 `ModelCapabilities`](https://pypi.org/project/mistralai/3.14.0/); LM Studio
[REST v0](https://lmstudio.ai/docs/developer/rest/endpoints) and [v1](https://lmstudio.ai/docs/developer/rest/list);
Ollama [`types/model/capability.go`](https://github.com/ollama/ollama/blob/main/types/model/capability.go).
Other servers' words for the same thing: LiteLLM `mode` and some gateways say `tts`, `stt`, `embedding` and
`image_generation`; Xinference `model_type` says `LLM`, `image`, `audio`. vLLM and SGLang define no type field.

### Capability contract (`yunshu.contract`)

Every card carries a `contract` object, built by `yunshu_engine/capability_contract.py` from the checkpoint, and
every generation route enforces the same object (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`;
`/api/chat` and `/api/generate` through the chat route they call), each answering in its own error shape (OpenAI `{"error": {...}}`,
Anthropic `{"type": "error", ...}`, Ollama `{"error": "..."}`):

| Contract key | States |
|---|---|
| `tools` | `supported`, `mode` (`template` when the chat template renders tools, else `prompt` injection), `parallel`, `tool_choice` values |
| `structured_output` | `json_object`, `json_schema.engines` (`in-house`, plus `llguidance` for schemas outside the in-house subset), `regex`, `choice`, `grammar` (Lark via llguidance) |
| `logprobs`, `reasoning` | support, `max_top_logprobs`, effort levels |
| `embeddings` | `supported` (embedding models only), native `dimensions`, `pooling`, `normalized`, `dimensions_option` (`truncate_then_renormalize`) and `encoding_formats` |
| `media` | accepted input and produced output modalities beyond text |
| `speculative` | `mode` (`mtp`, `dflash2`, `none`) and `lossless` |
| `cache_tiers` | `ram` (`kv_prefix` or `apc`) and `ssd` when that tier is enabled |
| `context` | window and maximum output tokens, and `policy`: a prompt that leaves no room is a 400, `max_tokens` is clamped to the remaining window, nothing is truncated silently |
| `seed` | `supported`, `sampler` (`position-keyed`: the token at position g depends only on logits, seed and g), `scope` (same checkpoint and build), `speculation_invariant`; `n > 1` uses `seed + index` |
| `admission` | `queue_limit` (`YUNSHU_QUEUE_LIMIT`), `queue_full` 429, `memory_pressure` 503 (both with `Retry-After`) and, for image / speech / embedding requests held 120 s behind running work, `memory_busy` 503 (`Retry-After: 5`), the `X-Yunshu-Deadline-Ms` header and its 504 |

A request that uses what the contract rules out returns 400 naming the field: an `image` / `audio` / `video` content part the model does not accept
(also inside an Anthropic `tool_result` or a Responses `function_call_output`), and tools, `response_format`,
guided decoding or `logprobs` on a model that does not generate text. `reasoning_effort` / `thinking_budget` on a model without
a reasoning mode are accepted and have no effect (coding agents send an effort on every request; the card's `reasoning` field
says whether it applies). A checkpoint whose config cannot be read has no contract and is not gated.

## Ollama-compatible (`/api/*`)

A thin translation layer over the chat route: `/api/chat` and `/api/generate` run `create_chat_completion` in-process with the caller's own request (one admission by the auth middleware, the same `can_infer` check, no loopback socket; tests: revoked key, quota, concurrency slot, CORS); models and embeddings still call this server over loopback. The `ollama` SDK is not a dependency of the server; the real check `scripts/dev/gateway_sdk_real.py` drives every route through the official `ollama` Python client. `/api/embed` takes strings or `{text, image}` objects (`audio` is a 400) and forwards `keep_alive`; `truncate` has no effect on an embedder; embedding `options` are ignored with one log line per option name per process. Generation `options` not mapped below (`num_ctx`, `num_keep`, `repeat_last_n`, `penalize_newline`, `num_batch`, `num_gpu`, ...) are likewise logged once and ignored, preserving Ollama client compatibility. `GET /` ("Ollama is running") is not served.
Streaming is NDJSON. Auth follows the app-wide token.

| Route | Status | Notes | Verified |
|---|---|---|---|
| `POST /api/chat` | implemented | `messages` with `images`, `tools` (arguments are objects), `tool` role, `format` (`"json"` or a schema; on a VLM thinking defaults to off when `format` is set, because the constraint masks the output from the first token), `think`, `options` (`temperature`, `top_p`, `top_k`, `min_p`, `seed`, `num_predict`, `stop`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `typical_p`, `mirostat` (0 or 2), `mirostat_tau`, `mirostat_eta`; `num_predict` absent or nonpositive uses the model output/context limit; numeric values are truncated to integers; `num_ctx` and other unmapped options are logged once per name and ignored; `think` is a boolean or an effort word; `keep_alive` and `X-Request-Id` are forwarded), `logprobs` + `top_logprobs` (per-token `{token, logprob, bytes, top_logprobs}`), `total_duration`, `load_duration`, `prompt_eval_count/duration`, `prompt_eval_cached_count` (prefix-cache hit), `eval_count/duration` (ns, from the engine stats) in the final chunk. An empty `messages` loads the model (`done_reason: load`) or, with `keep_alive: 0`, unloads it (`unload`). `tool` results pair with the assistant's calls by `tool_name`; the image type is sniffed (png / jpeg / gif / webp). | real 2026-10-24: `routes` checks `ollama_generate`, `vision_input` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B) + `wire` (SDK matrix, 76 rows each, jobs `1024-112352-00-realcheck-wire` 3B, `1024-142541-00-realcheck-wire08` 0.8B, `1024-142543-00-realcheck-wire9b` 9B-4bit); earlier: real 2026-10-06: `routes` + `wire` (raw HTTP: Ollama has no SDK dependency here; non-stream, NDJSON stream, `images` on 0.8B). `think`, `format` schema (wire), `keep_alive`, the options list: unit |
| `POST /api/generate` | implemented | Verified on the batch runner too (with `think` the reasoning arrives in `thinking`). Errors from the OpenAI routes pass through: images on a text-only model and chat on an embedding model are 400s. `prompt`, `system`, `images`, `format`, `options`; an empty prompt loads the model, `keep_alive: 0` unloads it (`done_reason: unload`). `raw` (no chat template) and `suffix` (fill in the middle) run on the completions route (`logprobs` up to 5 there, no `images`); `template` and `context` are 400s. `logprobs` / `top_logprobs` as on chat. | real 2026-10-24: `routes` checks `ollama_generate` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B) + `wire` (SDK matrix, 76 rows each, jobs `1024-112352-00-realcheck-wire` 3B, `1024-142541-00-realcheck-wire08` 0.8B, `1024-142543-00-realcheck-wire9b` 9B-4bit); earlier: real 2026-10-06: `routes` + `wire` (non-stream and NDJSON) |
| `POST /api/embed`, `POST /api/embeddings` | implemented | | real 2026-10-06: `routes` served on Qwen3-Embedding-0.6B (`/api/embed` equals `/v1/embeddings`, similar > unrelated; `/api/embeddings`). `show`, `tags`, `ps`, `version`: chat models |
| `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `GET /api/version` | implemented | Built from the model card: `size` is the weight bytes, `details` has family / parameter size / quantization, `show` returns `capabilities` (`completion`, `tools`, `vision`, `thinking`, `embedding`) and `model_info` (`general.architecture`, `general.parameter_count`, `<arch>.context_length`, `<arch>.embedding_length`). `show` 404s for an unknown model. | real 2026-10-24: `routes` checks `ollama_native` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (tags, ps, version, `show` with `capabilities` and `details`) |
| `POST /api/pull`, `/api/create`, `/api/copy`, `DELETE /api/delete` | implemented for native models | Multi-model mode, administrative token; native HF safetensors pull, persistent names sharing weights, `create {model, from}`, deletion inside the configured model directory. Unsupported create options are 400. See the native management contract below. | real 2026-10-24: `routes` checks `ollama_management` (M5, gpuq job `1024-112350-00-realcheck-routes`; multi); earlier: real 2026-10-07: M3 `routes` 12-check API sweep (`3e365a31`, `agentapi-smoke-routes-3e365a31-1007`), existing-model pull / alias lifecycle / copied model generation; new network downloads: unit only |
| `HEAD` / `POST /api/blobs/{digest}` | not applicable | No blob store: HEAD is 404, POST is 501 (`create` takes `from`). | unit |
| `POST /api/push` | not applicable | Ollama registry uploads are unsupported (501). | real 2026-10-06: `routes` error-path check, exempt from the served gate |

## Gemini API (`/v1beta`)

One request parser (`wire/parsers/gemini.py`) maps a Gemini body onto the chat-completions body and the chat route runs it in-process (auth, quotas, model routing, prefix cache, tools and constrained decoding are the chat route's); one encoder (`wire/encoders/gemini.py`) writes the answer back as `GenerateContentResponse` objects from the canonical events of `wire/events.py`. The non-stream body is the fold of the stream. The key is read from `x-goog-api-key`, `Authorization: Bearer` or `?key=` (Gemini paths only); denials and errors use Google's `{"error": {"code", "message", "status"}}` envelope. Model names may carry the `models/` prefix.

| Route | Status | Notes | Verified |
|---|---|---|---|
| `POST /v1beta/models/{model}:generateContent` | implemented | `contents` with `text`, `thought`, `inlineData` (image / audio / video), `fileData` (http(s) / data URIs), `functionCall`, `functionResponse` parts; `systemInstruction`; `tools.functionDeclarations`; `toolConfig.functionCallingConfig` (`AUTO`, `NONE`, `ANY`, one allowed name forces that function); `generationConfig` (`temperature`, `topP`, `topK`, `maxOutputTokens`, `stopSequences`, `seed`, `presencePenalty`, `frequencyPenalty`, `responseMimeType` + `responseSchema` / `responseJsonSchema`, `responseLogprobs`, `thinkingConfig.thinkingBudget` / `thinkingLevel` / `includeThoughts`). `usageMetadata` counts thoughts apart from candidates. `toolConfig` `allowedFunctionNames` restrict the declared functions in every mode (`VALIDATED` is `AUTO`; an undeclared name is a 400); `responseMimeType` `text/x.enum` + an enum `responseSchema` constrains to the choices; `responseLogprobs` + `logprobs` answer `logprobsResult` and `avgLogprobs`; `usageMetadata` carries `promptTokensDetails` / `candidatesTokensDetails` (TEXT). `safetySettings` are validated and accepted (no safety classifier runs, so no `safetyRatings` / `promptFeedback`). Not supported and a 400, never silently ignored: `candidateCount` other than 1, hosted tools other than the three that run (`googleMaps`, `fileSearch`, `computerUse`, `retrieval`, `mcpServers`, ...), `responseModalities` other than TEXT, `speechConfig`, other `responseMimeType` values. `mediaResolution`, `labels`, `serviceTier` are ignored (no effect on a local model). | unit: request mapping, byte goldens of all 22 chat scenarios, fold == stream, error envelope, header / query key, revoked key, quota; unit with the `google-genai` SDK (`test_gemini_sdk.py`); real: `routes` check `gemini_generate` (raw HTTP plus the SDK when installed) |
| `POST /v1beta/models/{model}:streamGenerateContent` | implemented | `?alt=sse` streams `data:` events (`\r\n\r\n`); without it a JSON array. A mid-stream failure is a final `{"error": ...}` object. | as above |
| `POST /v1beta/models/{model}:countTokens` | implemented | The chat template's token count of `contents` (and `generateContentRequest`); `totalTokens` and `promptTokensDetails`. | unit; real: `gemini_generate` |
| `POST /v1beta/models/{model}:embedContent`, `:batchEmbedContents` | implemented | Text `content.parts` through the embeddings route (`outputDimensionality` = Matryoshka `dimensions`; `taskType` / `title` are accepted and have no effect on a local embedder). Non-text parts, a model different from the URL's and an empty batch are 400s. Response `{embedding: {values}}` / `{embeddings: [{values}]}`. `asyncBatchEmbedContent` is not served. | unit (`test_gemini_parity.py`); real: `gateway_sdk_real.py` (`google-genai` `embed_content`) |
| `GET /v1beta/models`, `GET /v1beta/models/{model}` | implemented | `name`, `baseModelId`, `inputTokenLimit`, `outputTokenLimit`, `temperature` / `topP` / `topK` defaults, `maxTemperature`, `supportedGenerationMethods` (embedding models: `embedContent`, `batchEmbedContents`; others: generation + `countTokens`), `pageSize` / `pageToken` / `nextPageToken`. | unit; real: `gemini_generate`, `gateway_sdk_real.py` |

Gemini CLI: it speaks this API with `GOOGLE_GEMINI_BASE_URL` set to the server, `GEMINI_API_KEY` set and `security.auth.selectedType = gemini-api-key` in its settings. Real run 2026-11-24 (`scripts/dev/gemini_real.py`, M5, gpuq job `1124-123307-00-arch-gemini-real4`, Qwen2.5-3B-Instruct-4bit): raw HTTP, `google-genai` 3.6.1 (generate, stream, usage, function call, JSON-schema output, count_tokens) and Gemini CLI 0.71.0 headless (`-m <model> -p ...` answered) all passed, 15 of 15.

## Tokenizer (vLLM schema)

| Route | Status | Notes | Verified |
|---|---|---|---|
| `POST /tokenize` and `/v1/tokenize` | kept, rewritten | Body: `prompt` (string or list) **or** `messages` (chat template; `add_generation_prompt`, `continue_final_message`, `tools`, `chat_template_kwargs`), plus `add_special_tokens`, `return_token_strs`, `model` (optional). Returns `count`, `max_model_len`, `tokens`, `token_strs`. `text` and `input` are accepted as aliases of `prompt`. | real 2026-10-24: `routes` checks `tokenize` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (both paths, round trip with detokenize; `messages` count equal to the chat usage's prompt tokens; 400 without input) |
| `POST /detokenize` and `/v1/detokenize` | kept, rewritten | `{tokens, skip_special_tokens (true)}` returns `{prompt}`. | real 2026-10-24: `routes` checks `tokenize` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (round trip on text with CJK) |
| `POST /apply-template` and `/v1/apply-template` | added, compat | `{messages, tools?, add_generation_prompt (true), chat_template_kwargs?, model?}` returns `{prompt}`: the rendered chat template, with no generation. | unit: `test_agent_client_compat.py::test_apply_template_and_props_routes`, `test_cpu_tokenize_matches_generation.py` |
| `GET /props` and `/v1/props` | added, compat | The llama.cpp subset: `default_generation_settings.n_ctx` (the model's context window), `model_path`, `chat_template`, `total_slots` (always 1). 503 when no model is loaded. Needs inference access. | unit: `test_agent_client_compat.py::test_apply_template_and_props_routes` |
| `POST /v1/messages/count_tokens` | kept | Anthropic. | real 2026-10-24: `routes` checks `agent-documents-citations`, `count_tokens` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (see Anthropic) |

## Retrieval (vLLM-style)

| Route | Status | Notes | Verified |
|---|---|---|---|
| `POST /v1/score`, `/v1/rerank`, `/v1/pooling`, `/v1/classify` | kept | On a model that cannot embed (hybrid architectures, Qwen3.5) all four answer a 400 that says so (`classify` answered a 500). | real 2026-10-06: `routes` served on Qwen3-Embedding-0.6B (embedding-similarity scoring, not a trained reranker): pooling width, score similar > unrelated, rerank puts the relevant document first, classify picks the right label and sums to 1. On chat models: Qwen2.5-3B answers 200, Qwen3.5-0.8B the 400 "cannot be used as a text embedder" (error path) |

## Decisions (OpenAI Decisions API, TypeSafe System One)

| Route | Status | Notes | Verified |
|---|---|---|---|
| `POST /v1/decisions` | added | OpenAI's Decisions API (public beta 2026-10-06), wire format from the `openai` 3.26 types (`Decision`, `DecisionCreateParams`). `input` is a string or user messages with `input_text` and inline `input_image` (base64 data URLs only; at most 128). `questions` are `predicate`, `choice` (typed `value`: a string `"true"` and a boolean `true` collide, so they are a 400) and `score` (`levels`); the response lists `answers` in question order with probabilities, a `refusal` for a question whose logits are not finite (never a made-up value), and `usage` (`output_tokens` 0, nothing is generated). Stateless, non-streaming. Served by a decision checkpoint (`ModelType.DECISION`): Cloudflare Clef / Clef-flash in MLX format (backbone through mlx-vlm plus the joint schema head, one forward pass). A chat model, or a checkpoint whose head is not the Clef joint schema head, is not served: a 400 / a load error, never a plain LLM that drops the head. Images need the checkpoint's vision tower, else 400. An input over 16384 tokens (state + images + schema) is a 400, not truncated. `safety_identifier` is accepted (64 characters) and ignored. | unit: fake engine, request validation, error shape, and the real `openai` 3.26 client (`client.decisions.create` -> typed `Decision`); the MLX head against a torch transcription of the reference. real 2026-10-08 (M5, `scripts/research/decisions_verify.py`, gpuq job `1008-002058-00-decisions-verify-clef4-c`): `yunshu serve` on abenzerps/Clef-MLX 4-bit (detected as DECISION, loaded in 6 s), the `openai` 3.26 client: a rainy text gives rain 0.92 / dry 0.02, a complaint routes to `support` and scores 0.35 against 3.91 for a glowing review, a boolean choice stays boolean, reordering choices or repeating a request is bit-identical, base64 red and blue images are answered red and blue, `/v1/chat/completions` on the decision model is a 400; about 0.23 s for one question and 0.53 s for five on a 235-token input (informal, not a quiet-CPU timing) |
| `POST /v1/systemone` | added | TypeSafe Jev / System One wire on the same engine and one shared internal request: `{model, state (string, object or array), questions: {id: {type: noul / choice / score, instructions, criteria}}, images?}` returning `{model, answers: {id: ...}, usage: {input_tokens, output_tokens}}` with `noul`, `choice` + `confidence` + `probabilities` and `score` + `legend`, rounded to 4 places like the reference. Validation errors are 422 (as TypeSafe documents). | unit: as above. real 2026-10-08: same job, `/v1/systemone` routes the same complaint to `support` (noul 0.79, score 0.55) |

## Other

| Route | Status | Notes | Verified |
|---|---|---|---|
| `GET /health`, `/health/live`, `/health/ready`, `GET /version` | kept | | real 2026-10-24: `routes` checks `health` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (no token needed; `ready` true; the multi-model server with nothing loaded is ready, was 503) |
| `GET /metrics` | kept, moved | Prometheus. Was `/api/v1/gw/monitoring/prometheus` behind a deny-by-default check; now always mounted and covered by the app-wide token. | real 2026-10-24: `routes` checks `metrics` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (Prometheus text) |
| `GET /debug/*` (`engine`, `system`, `models`, `requests`, `kv-cache`, `spec-decode`, `memory-guard`, `memory-census`, `optimizations`, `weight-residency`, `kernel-fallbacks`, `ssd-cache`, `per-model`, `prometheus`, `all`) | kept, off by default | Mounted only with `YUNSHU_DEBUG_ROUTES=1`; they need the token (or `YUNSHU_AUTH_DISABLED`). `yunshu status` uses them when enabled. | unit (off by default) |
| `POST /v1/cancel`, `GET /v1/active-generations` | kept | Cancel an in-flight generation by request id. | real 2026-10-24: `routes` checks `cancel_live`, `operations` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (a real stream cancelled by `X-Request-Id`, ends early, disappears from the list) |
| `POST /v1/models/load`, `/v1/models/unload/{id}` | kept | Multi-model mode; token required. | real 2026-10-24: `routes` checks `models_multi` (M5, gpuq job `1024-112350-00-realcheck-routes`; multi); earlier: real 2026-10-06: `routes` on a token-protected `--models-dir` server (0.8B + 3B): load, chat, unload, unload again, unknown model 404, empty 400, reload by chat; refused without a token (401) |
| `POST /v1/mcp`, `GET /v1/mcp/sse`, `/v1/mcp/tools`, `/v1/mcp/client/*` | kept | JSON-RPC; protocol versions `2024-11-05` to `2026-07-28`; sessions, SSE answers with progress, cancellation, `Origin` check. | real 2026-10-06: `routes` (initialize, tools/list, unknown method is a JSON-RPC error, notification, `GET /v1/mcp/tools` equals tools/list, SSE endpoint event, client status and tools); 2026-12-28: official Python and TypeScript SDK clients, Claude Code, Codex and opencode against the server with a stand-in engine |
| `POST /v1/omni/speech/stream` | kept | Qwen3-Omni Thinker to Talker over SSE. A client disconnect stops the generation before its next step (it used to run to the end of the turn). | real 2026-10-06: Qwen3-Omni-30B-A3B-Instruct-4bit (M5, the only small-enough-to-test speech-out checkpoint Yunshu serves; 20 GB, never on the M3): text in, audio-in ("pineapple" answered) and image-in ("Red") each stream `text` + 24 kHz `audio` + `done` + `[DONE]`; unknown speaker is a 400 |

## Known divergences

What a client can send that the server accepts without acting on, and the places a response differs from the reference. A
field the schema does not declare is dropped silently (no 400), like the hosted APIs' tolerance for unknown fields. Fields
that are implemented but beyond the official specs are in [Yunshu extensions](#yunshu-extensions) and the table at the end of
this section.

| Route | Field or behaviour | State |
|---|---|---|
| `POST /v1/chat/completions` | `service_tier` | scheduling hints do not select a hosted tier; unknown words are named in `ignored_fields`; the response reports actual local tier `default` |
| `POST /v1/chat/completions` | `prediction`, `verbosity` | not in the schema, dropped |
| `POST /v1/chat/completions` | `tools.custom.format` | text custom tools are served, including forced calls and history; grammar formats are refused by name (use Responses for grammar-constrained custom input) |
| `POST /v1/chat/completions` | `modalities` / `audio` with audio output | 400 when the model cannot produce audio (capability contract); chat never returns audio (use `/v1/audio/speech` or Realtime) |
| `POST /v1/chat/completions`, `POST /v1/messages` | `metadata` | chat keeps it on stored completions only; Messages `metadata.user_id` is accepted and dropped |
| `POST /v1/messages` | `service_tier`; beta `thread`, `speed` | response reports actual `usage.service_tier: standard`; `thread` and `speed` ignored |
| `POST /v1/messages` | `top_n_sigma` | not a Messages field (dropped); the other extra samplers work |
| `POST /v1/completions` | `suffix` | fill-in-the-middle when the tokenizer declares FIM tokens, otherwise 400; one text prompt, not with `echo` |
| `POST /v1/completions` | `best_of` | implemented; 400 with `stream: true` or several prompts |
| `POST /v1/responses` | `include: ["message.output_text.logprobs"]` | does not turn logprobs on; the extension `logprobs: true` does |
| `GET /v1/responses/{id}` | stored background responses | carry no `x_yunshu` object (`api_matrix.json`, checked on the polled response) |
| `POST /v1/models/load` | `pin` | pins (true) / unpins (false) the model |
| `POST /v1/evals/{id}/runs/{run_id}/cancel` | a run that already finished | 200 with the run unchanged (like cancelling a finished response), not an error |
| `POST /v1/batches` | `completion_window` | only `24h` is accepted (400 otherwise); `endpoint` is one of `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`; each line's `url` must equal it; at most 50000 lines (Message Batches: 100000 requests) |
| `POST /v1beta/models/{model}:generateContent` | `candidateCount` other than 1 | 400 |
| `POST /v1beta/models/{model}:generateContent` | `safetySettings` (no safety classifier runs), `generationConfig` keys not listed in the Gemini section | ignored. `cachedContent` is a 400 (the prefix cache is automatic), and hosted tools are not ignored either: `googleSearch`, `urlContext` and `codeExecution` run on the server tools and answer in Gemini's shape, every other hosted tool is a 400 |
| `POST /api/chat`, `POST /api/generate` | `options.num_ctx` and every Ollama option not listed in the Ollama section | logged once per option name per process and ignored; `num_predict` nonpositive / absent uses the model output/context limit |
| `POST /api/generate` | `raw`, `suffix`, `template`, `context` | not supported |
| `POST /api/push` | any | always 501 |
| `POST /v1/embeddings`, `/v1/pooling` | `pooling_type` (`MEAN`, `CLS`, `LAST`) | implemented; embeddings use the checkpoint's own pooling when unset, pooling defaults to `CLS` |

Request fields beyond the specs, implemented on the route named:

| Route | Fields |
|---|---|
| `POST /v1/audio/speech`, `/v1/audio/speech/stream` | `instruct` (voice description for VoiceDesign models), `repetition_penalty` (0 - 2, default 1.0), `top_k` (50), `top_p` (0.95), `max_tokens` (4096), `ref_audio` / `ref_text` (voice cloning), `language`, `seed`, `segment_size` (50 - 2000 characters, default 300: long input is synthesised in segments) |
| `POST /v1/images/generations`, `/edits`, `/variations` | `num_inference_steps` (1 - 100, default 4), `seed`, `denoise_strength` (edits / variations, 0 - 1, default 0.6 for edits, image-to-image models only; see the Images guide), `preview_interval` (generations: decode a preview every N steps, 0 = off), `control_image` / `control_scale` (0 - 2, default 0.8; ControlNet), `embed_metadata` (write the settings that made the picture into the picture: AUTOMATIC1111's `parameters` chunk and the exact recipe as JSON, EXIF for jpeg / webp; off unless asked — see the Images guide), inline `<lora:name:weight>` in the prompt |
| `POST /v1/score` | `scoring_type` (`cosine` default, `dot`, `euclidean`), `use_activation`, `instruction` |
| `POST /detokenize` | `skip_special_tokens` (default true) |
| `POST /v1/omni/speech/stream` | `thinker_max_new_tokens` (0 - 512), `history` (earlier text turns), `temperature` / `top_p` / `top_k` / `min_p` / `seed` / `repetition_penalty` / `frequency_penalty` / `presence_penalty` / `logit_bias` (the Thinker row's sampler; greedy when absent); any other field is refused by name |
| `POST /v1/cancel` | `cancel_all: true` (admin only; a non-admin gets 403) next to `request_id` |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages` | Engine options named as vLLM names them: `min_tokens` (EOS masked until N tokens), `ignore_eos`, `stop_token_ids`, `suppress_tokens` (token ids that can never be sampled), `lora_adapter` (per-request LoRA by adapter id; the packed Qwen3.5 and Flash-Next layers reject it), `logits_processors` (in-process only: a non-empty list over HTTP is a 400) |
| `POST /v1/chat/completions`, `/v1/completions` | `guided_regex`, `guided_choice`, `guided_grammar` (EBNF / Lark, 32768 characters at most), `guided_json`: vLLM aliases of the constrained-decoding fields (`grammar`, `response_format`) |
| `POST /v1/chat/completions`, `/v1/responses` | `prompt_cache_options` (breakpoint plan options such as `ttl`; `prompt_cache_retention` fills `ttl` when absent) |
| `POST /v1/messages` | beta `output_format` (`{type: "json_schema", schema}`, structured outputs; the GA form is `output_config.format`) |
| `POST /v1/responses` | `client_metadata` (up to 16 string pairs, like `metadata`) |
| `POST /v1/audio/transcriptions` | `timestamp_granularities` (also as `timestamp_granularities[]`) |
| `GET /v1/evals` | `order_by` (`created_at` or `updated_at`) |
| `GET /debug/memory-census` | `min_mib` (default 64): the smallest live MLX array reported |
| `GET /v1/yunshu/requests/recent` | `limit` (1 - 512), `model`, `since`, `after_seq` (cursor; the answer reports `missed` rows) |
| `GET /v1/yunshu/qa/trend` | `cell`, `metric`, `model`, `ctx` |

## Yunshu extensions

Additive and namespaced; the SDKs above ignore all of it. Design and rationale:
[API_EXTENSIONS.md](../../frontend/docs/api/extensions.mdx). Checked by `tests/unit/test_api_extensions.py` and
`scripts/realmodel/smoke_api_extensions.py` (an earlier real-model run, not part of `m3sweep`).

| Route / field | Status | Notes | Verified |
|---|---|---|---|
| `X-Request-Id` request header, echoed on every response (errors too) | added | Accepted when 1-128 chars of `[A-Za-z0-9._:-]`, else generated (`req_...`). | real 2026-10-06: used by the `routes` cancel check (the id addresses the live request) |
| `GET /v1/yunshu/status` | added | Version, state, uptime, models (loaded, keep-alive, expires), memory, active requests by phase, recent throughput, the last finished request (`last`: cache hit, TTFT, decode speed; `yunshu statusline` shows it in Claude Code). | real 2026-10-24: `routes` checks `operations` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` |
| `GET /v1/requests`, `GET /v1/requests/{id}` | added | Live phase (`queued` / `prefill` with tokens, %, ETA / `decode`) of in-flight requests; poll it for a non-streaming long prefill. | real 2026-10-24: `routes` checks `cancel_live`, `operations` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (live request found by id while streaming, 404 afterwards) |
| `GET /v1/yunshu/requests/recent?limit=&model=&since=` | added | The finished-request ring (512), newest first: path, model, finish reason, queue wait, TTFT, token counts, prefill / decode speed, cache tier and reload time, speculative stats, `reasons`, `turn_stages_ms` (host stages before the first token), `itl_ms` (this request's max and p95 inter-token gap), cancelled, and `offsets_ms` (arrive, admit, first token, last token, done, in ms after arrival; null for a phase not reached) with `t0_wall`. Numbers and enums only, never prompt text. The same `t0_wall` / `offsets_ms` are in `x_yunshu` and the live progress object. | real 2026-10-24: `routes` checks `console_data`, `console_host_latency` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B, multi); earlier: unit-tested |
| `GET /v1/yunshu/history?since=&step=` | added | Columnar samples (`t` plus one array per field: active / cache / footprint GB, pressure, active and queued requests, decode / prefill tok/s, TTFT p50 / p95, prompt / completion tok/s) from a preallocated in-memory ring, 12 h at 5 s (`YUNSHU_HISTORY_HOURS`, `YUNSHU_HISTORY_INTERVAL_S`; 0.46 MiB fixed). `step` averages into buckets. Not persisted; `enabled: false` when the sampler is off. | real 2026-10-24: `routes` checks `console_data` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested |
| `GET /v1/yunshu/memory` | added | Unified-memory ledger: `owners[]` (weights per loaded model, prefix cache RAM and warm tier, reusable finished KV storage (`apc_restore_buffers`), MLX cache, live KV, residual `other`) with `bytes`, `reclaimable`, `estimated`, `source`; MLX active / cache / peak / recommended working set, process footprint, host pressure level / swap / wired limit, limits, free. Every figure from a counter; unknown is null (live KV is null until it is counted). `idle`: the idle-trim counters (`collections`, `trims`, `beats`) and, per engine owner that registered an idle releaser (LLM runner, image, speech, embedding ...), `count` / `bytes` / `failures` of what it dropped before the allocator pool was cleared. `host_structures`: the gateway's bounded in-memory structures with their caps; `stored_responses` includes `evicted_by_bytes`. `admission`: verdict counts per request (`admit` / `hold` / `refuse`) from the one memory ledger every host is judged by. `memory_busy`: `count` of 503 `memory_busy` refusals, with the `last_reason` and `last_t` of the latest. `unmaterialized_kv`: `bytes` / `gb` the LLM runner admitted but has not allocated. `limits.restore_pool_*`: the allocator pool limit the `apc_restore_buffers` owner is kept under. `/debug/kv-cache` `caches[].apc` adds `anchor_bytes` and `anchor_budget_bytes`. The console shows them on the model page and the cache page. | real 2026-10-24: `routes` checks `console_data` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested |
| `GET /v1/yunshu/config?include=stable\|all` | added | Effective settings (`yunshu config` as JSON): value, default, source (cli / env / file / default), category, stability, type, choices, description (240 chars), warnings, experimental count / max. Secrets are `***`. Each row also has `applies` (`live` / `reload` / `restart`), `minimum` and `secret`. | unit-tested; real-server check `console_data` added, not yet run |
| `PATCH /v1/yunshu/config` | added | Body `{settings: {NAME: value or null}, confirm_experimental?, dry_run?}`. Validates type, choices and minimum (422 `errors` per name, nothing written on any error); experimental / internal names need `confirm_experimental` (400). Saves to the config file in use (else `~/.yunshu/config.toml`); `null` resets. Per setting: `status` = `applied` (live) / `needs_reload` / `needs_restart` / `overridden` (env or `--set` wins at runtime), plus `restart_required`, `restart` hint. Secrets are write-only (no value echoed). `YUNSHU_CONFIG` is read-only here. Needs the `admin` permission. | real 2026-10-24: `routes` checks `console_admin_config` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested |
| `GET /v1/yunshu/downloads/fit` | added | `?repo=org/name` (optional `revision`, repeated `allow_patterns` as the download takes): download size, free disk and the engine's memory verdict (`fits` / `tight` / `wont_fit`) before downloading. `admin`. CLI: `yunshu pull`, `yunshu doctor -m`. | unit-tested; in the real-server route checks, not yet run |
| `GET /v1/yunshu/starters` | added | Models with a real-server receipt, each with `verdict` / `fits` for this Mac and one `recommended`. CLI: `yunshu model starters`, `yunshu setup`. | unit-tested; in the real-server route checks, not yet run |
| `GET /v1/yunshu/service` | added | launchd agent: `label`, `plist`, `installed`, `loaded`, `pid`, `state`, `last_exit_code`, `log`, `under_launchd` (this process is the agent's pid), `version`, `uptime_s`, CLI equivalents. `admin`. | real 2026-10-24: `routes` checks `console_admin_config` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested (launchctl mocked) |
| `POST /v1/yunshu/service/restart` | added | Body `{confirm: true}`. Only when this server runs under the `yunshu service` agent: answers 202, waits for in-flight requests up to `YUNSHU_DRAIN_TIMEOUT`, then `launchctl kickstart -k`. Otherwise 409 `not_under_launchd` with the manual command. `admin`. CLI: `yunshu service restart`. | real 2026-10-24: `routes` checks `console_admin_config` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested (launchctl mocked) |
| `GET /v1/yunshu/cors`, `PATCH /v1/yunshu/cors` | added | Allowed origins (`origins`, `wildcard`, `credentials`, `source`, `warnings`, `request_origin_allowed`). PATCH `{origins, allow_any_origin?}`: URL origins only (`scheme://host[:port]`, no path), at most 50, `null` resets; `*` needs `allow_any_origin` and is never combined with other origins or credentials, and warns loudly. Applies live (the CORS middleware re-reads `YUNSHU_CORS_ORIGINS`); an env value still wins. Bind address / LAN exposure stay read-only. `admin`. | real 2026-10-24: `routes` checks `console_admin_config` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested |
| `DELETE /v1/requests/{id}` | added | Cancel by the client's `X-Request-Id` (or the completion id). `POST /v1/cancel {request_id}` accepts the same ids. | real 2026-10-24: `routes` checks `cancel_live`, `operations` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` (cancels a live stream) |
| `POST /v1/yunshu/warmup` | added | Load the model, run a 1-token generation, optionally prefill `prompt` / `messages` into the prefix cache; takes `keep_alive`. | real 2026-10-24: `routes` checks `operations` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: real 2026-10-06: `routes` |
| `GET /v1/yunshu/keys` | added | Stored API keys (admin scope): `id`, `name`, `prefix` (first characters, display only), `created`, `last_used`, `enabled`, `scopes` (`infer`, `admin`; admin implies infer), `expires` (epoch or null), `quotas` (`requests_per_day`, `tokens_per_day`, `max_concurrent`; null = unlimited) and the live rolling-24h `window` (requests, tokens, inflight). Never the secret or hash. | real 2026-10-24: `routes` checks `api_keys` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested |
| `POST /v1/yunshu/keys` | added | Create a key from `{name, scopes?, quotas?, expires?}`. 201 with the key object plus `secret` (`ysk-...`), shown once; only its SHA-256 is stored in `~/.yunshu/keys.json` (0600). Any stored key turns auth on, like `YUNSHU_AUTH_TOKEN`, which stays a full admin key. | real 2026-10-24: `routes` checks `api_keys` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested |
| `PATCH /v1/yunshu/keys/{key_id}` | added | Change `name`, `enabled`, `scopes`, `quotas` (merged), `expires`. 400 on unknown fields, 404 on an unknown id. | real 2026-10-24: `routes` checks `api_keys` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested |
| `DELETE /v1/yunshu/keys/{key_id}` | added | Remove a key and its usage. | real 2026-10-24: `routes` checks `api_keys` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested |
| `POST /v1/yunshu/keys/{key_id}/rotate` | added | New secret for the same id (returned once); the old one stops working at once. | real 2026-10-24: `routes` checks `api_keys` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested |
| `GET /v1/yunshu/usage?key=&since=&group=day\|key\|total` | added | Per-key usage by UTC day: `requests`, `prompt_tokens`, `completion_tokens`, `cached_tokens`, `errors` (status >= 400). `since` is `YYYY-MM-DD` or `7d`. Tokens are counted once, from the finished-request record. Admin scope. | unit-tested; real-server check `api_keys` added, not yet run |
| `POST /v1/yunshu/downloads` | added | Body `{repo, revision?, allow_patterns?}` (`org/name`). Lists the repo's files first, refuses with 507 `{message, needed_bytes, free_bytes, path}` when the disk cannot hold the remainder (plus 5%, at least 256 MB), 502 when the hub cannot be read, then queues the download into `<models dir>/<org>/<name>` (the `yunshu pull` layout) and answers 202 with the job. One download runs at a time, the rest queue; the same request while one is active returns that job; a model already complete on disk answers a finished job with `already_present`. Resume: the hub's `.incomplete` files stay after a cancel or failure, so posting again continues. On success the folder is checked (weights complete) and registered with the model manager. `admin`. | real 2026-10-24: `routes` checks `console_downloads` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested with a fake hub |
| `GET /v1/yunshu/downloads`, `GET /v1/yunshu/downloads/{id}` | added | Job: `id`, `repo`, `revision`, `state` (`queued` / `running` / `done` / `failed` / `cancelled`), `error`, `path`, `bytes_total` and `bytes_done` (real bytes from the hub's progress bars), `files_total`, `files_done`, `active_files`, `rate_bps` (last 10 s), `eta_s`, timestamps, `registered`, `already_present`. The list adds `active`, `free_bytes` and `models_dir` and is small (no per-file array, 50 finished jobs kept); `{id}` adds `files[]` (name, bytes). | real 2026-10-24: `routes` checks `console_downloads` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested with a fake hub |
| `GET /v1/yunshu/downloads/search?q=&limit=&mlx=` | added | Searches the Hugging Face hub for a model to download, most downloaded first: `q` (2-100 characters), `limit` (1-30, default 12), `mlx` (default true: only repos tagged `mlx`). Answers `{object: "list", query, data: [{repo, downloads, likes, pipeline}]}`; 502 when the hub cannot be reached. Network only, nothing on the engine is read or written. `admin`. | real 2026-11-29: the hub answered `qwen3 4b` with MLX repos, most downloaded first, fields filled (no gpuq job: network only); unit-tested with a fake hub |
| `POST /v1/yunshu/downloads/{id}/pause`, `/resume`, `/first` | added | `pause` stops a running or waiting job and keeps it (state `paused`, partial files stay); `resume` puts it at the end of the queue and continues from those files; `first` makes a waiting job the next to run. Jobs carry `queue_position` (0 = next, null when not waiting). A cancelled paused job is `cancelled`. 404 for an unknown id. `admin`. | unit-tested with a fake hub |
| `DELETE /v1/yunshu/downloads/{id}` | added | Cancel a queued or running download (the transfer stops at the next progress tick; partial files stay for resume). Returns the job. `admin`. | real 2026-10-24: `routes` checks `console_downloads` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen2.5-3B, Qwen3.5-0.8B); earlier: unit-tested with a fake hub |
| `POST /api/pull` (Ollama) | extended | Streams by default like Ollama: `pulling manifest`, then `{status: "pulling <id>", digest, total, completed}` lines (one aggregate layer, real bytes), then `success`; failures (also out of disk) are a final `{error}` line. `stream: false` blocks and answers `{status: "success"}`. Backed by the same registry, so the job is visible and cancellable under `/v1/yunshu/downloads`; a client disconnect does not cancel it. | real 2026-10-24: `routes` checks `ollama_management` (M5, gpuq job `1024-112350-00-realcheck-routes`; multi); earlier: unit-tested with a fake hub |
| `GET /v1/yunshu/models/local?refresh=` | added | Every model on disk, registered or not (models dir and Hugging Face cache): `id`, `path`, `source`, `size_bytes`, `model_type`, `kind`, `architecture`, `family`, `parameters`, `quantization {bits, group_size}`, `context_length`, `capabilities[]` (from the model card), `complete` and `complete_reason`, `registered_as`, `loaded`; plus `total_bytes`, `models_dir`, `free_bytes`. Directory sizes are cached for 15 s (`refresh=true` rescans). | real 2026-10-24: `routes` checks `console_manage` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen3.5-0.8B); earlier: unit-tested |
| `POST /v1/yunshu/models/{id}/reload` | added | Admin only. Unloads and loads the same model so settings that `PATCH /v1/yunshu/config` reports as `needs_reload` take effect (multi-model mode; a single-engine server answers 400 and restarts instead). Body `{force?: bool}`: refuses with 409 while the model has running requests or leases, unless `force` (running requests are torn down). Answers `{status: reloaded, model, was_loaded, forced, elapsed_s}`; 404 unknown model, 409 while a load/unload of it is in flight, 500 if the load after the unload fails (the model then stays unloaded). | real 2026-10-24: `routes` checks `console_reload` (M5, gpuq job `1024-112350-00-realcheck-routes`; multi); earlier: unit-tested, real-server check |
| `GET /v1/yunshu/models/{id}/fit` | added | Dry run of the load-time memory check (multi-model mode): `weights_bytes`, `kv_reserve_bytes`, `needed_bytes`, `budget_bytes`, `used_bytes`, `free_bytes`, `would_evict[]` (LRU order, only models the load itself may evict), `verdict` = `fits` / `tight` (fits with under 5% of the budget spare, or only after evicting) / `wont_fit`, `reason`, `basis.estimated`. Nothing is mutated; the verdict agrees with `_ensure_memory_available`. | real 2026-10-24: `routes` checks `console_fit` (M5, gpuq job `1024-112350-00-realcheck-routes`; multi); earlier: unit-tested against the real manager |
| `GET /v1/yunshu/models/{id}/hub` | added | What the Hugging Face Hub knows of a model on this Mac: `known`, `repository` (proved by the sizes of the weight files, `match` = `files` / `folder`), `build` (`kind`, `by`, `date`, `method`, `tool {name, version}`), `finetuned_from`, `upstream` (the original: `repo`, `author`, `created`, `license`, `license_link`, `languages`, `parameters`, `description`). `{known: false}` when the Hub knows nothing, was not reachable or lookups are off (`YUNSHU_HUB_LOOKUP`, `HF_HUB_OFFLINE`); 404 for a model that is not on this Mac. Only public repository names are sent; answers are kept for 30 days. | unit-tested with a fake hub |
| `GET\|POST\|DELETE /v1/yunshu/models/{id}/prepare` | added | Faster cold start for Flash-Next (the PLE repack behind `yunshu prepare`). GET: `applicable`, `prepared`, `storage` in use, `table_bytes`, `needed_bytes`, `free_bytes`, `job {state, bytes_done, bytes_total, eta_s, error}`. POST (`admin`): start in the background, 202; 507 `{needed_bytes, free_bytes, path}` when the disk is short. DELETE (`admin`): cancel a running repack, else remove the prepared copy (409 while the model is loaded). | real 2026-11-13: `GET` on a live server (port 18991, Qwen3.8-Flash-Next-oQ2.5e-mtp, M5, gpuq job `1113-145905-00-pleprep-real-serve`): `prepared: true`, `storage: ssd-rows`; unit: 507 / start / remove through a TestClient |
| `GET /v1/yunshu/cache/tiers?entries=` | added | Prefix-cache view per loaded VLM-runner model: `tiers[]` (`ram` / `warm` / `ssd`: `used_bytes`, `cap_bytes`, `entries`, `hits`; SSD adds `hit_bytes`, `read_bps`, `effective_read_bps`, `cost_rejected`, `path`), `lookups {hit, miss, by_tier}` and `entries[]` capped at 200 (`key` = 8-hex hash label, `tokens`, `bytes`, `tier`, `lru_rank` (0 = newest), `hits`, `last_hit_age_s`; never token ids or text). Hit counts are an accounting side table (4,096 boundaries, O(1) per lookup) and never feed a lookup. | real 2026-10-24: `routes` checks `console_manage` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen3.5-0.8B); earlier: unit-tested on the real cache manager |
| `POST /v1/yunshu/cache/tiers/clear` | added | Body `{tier?: ram\|warm\|ssd, model?}` (no body: every tier of every model). Drops the entries (RAM entries are dropped, not demoted), runs on the MLX thread, keeps the counters, returns `cleared[]` and `freed_bytes`. `admin`. | real 2026-10-24: `routes` checks `console_manage` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen3.5-0.8B); earlier: unit-tested on the real cache manager |
| `GET /v1/yunshu/logs?level=&since=&since_id=&q=&limit=` | added | Newest `limit` (max 2,000) of an in-memory ring of 2,000 server log records, oldest first: `records[] {id, t, level, logger, msg}`, `next_id` (cursor for `since_id`), `dropped`, `capacity`. Messages are redacted when emitted (credentials, tokens, echoed request payload fragments), cut at 2 KB, and exceptions show only their type. `admin`. | real 2026-10-24: `routes` checks `console_manage` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen3.5-0.8B); earlier: unit-tested |
| `GET /v1/yunshu/logs/stream?level=&q=&since_id=` | added | The same records as server-sent events (`id:` = record id), from the tail, with a keepalive comment every 15 s; a record reaches the stream as it is logged (no 1 s poll). `admin`. | real 2026-10-24: `routes` checks `console_manage` (M5, gpuq job `1024-112350-00-realcheck-routes`; Qwen3.5-0.8B); earlier: unit-tested on the generator |
| `GET /v1/yunshu/events?topics=status,host,memory,requests,downloads` | added | One server-sent-event stream per console tab: `hello` (boot_id), then each topic's full payload (the same JSON as its polled endpoint, under `d`, with `v` version and `skipped` count) when it changes, plus a re-send every 10 s and a keepalive comment every 15 s. One shared sampler per topic however many tabs are open; a slow reader gets the newest payload, never a queue. `can_infer` (same auth as the polled endpoints). The polled endpoints remain the fallback. | unit-tested (hub + route); real-engine measurement in the console push line |
| `keep_alive` on `/v1/chat/completions` and `/v1/completions` | added | Ollama semantics (`"5m"`, `300`, `-1`, `0`); multi-model mode frees the model after that idle time. Single-model mode never frees its model. | unit |
| `typical_p`, `mirostat` / `mirostat_tau` / `mirostat_eta`, `dry_multiplier` / `dry_base` / `dry_allowed_length` / `dry_sequence_breakers` on chat, completions, Responses and Messages | added | Per-request samplers, named as llama.cpp's server names them; all off by default (output unchanged). `typical_p` in (0, 1]: locally typical filter, applied after top-k and before top-p (llama.cpp's order). `mirostat: 2` (v2 only; 1 is a 422): `tau` (default 5.0) / `eta` (0.1), replaces top-k / top-p / min-p, state per row, no speculation. DRY: a candidate that would extend a repeat of at least `dry_allowed_length` (default 2) tokens loses `multiplier * base ** (length - allowed)` (base default 1.75); the breakers (default `\n`, `:`, `"`, `*`) are strings whose first token ends a match. Ollama `options` carry `typical_p`, `mirostat`, `mirostat_tau`, `mirostat_eta`. Details: [API_EXTENSIONS.md](../../frontend/docs/api/extensions.mdx#extra-samplers) | unit (`test_sampler_math.py`: reference arithmetic; `test_sampler_extras_driver.py`: row independence on the round driver; `test_sampler_extras_wire.py` and the `typical_p` / `mirostat` / `dry` rows of `api_matrix.json`) |
| `: yunshu-progress {...}` SSE comment (streaming chat / completions) | added | Every `YUNSHU_PROGRESS_INTERVAL_S` (default 2 s) before the first token: phase, prompt / processed tokens, %, tokens/s, ETA, queue position. | unit |
| `x_yunshu` object: chat / completions JSON body, streaming usage chunk (or `: yunshu-stats` comment without `include_usage`); inside `usage` on Messages and Responses | added | TTFT, queue wait, prefill / decode tokens/s, cached tokens, speculative mode and acceptance, llama.cpp-style `timings`. `null` when unknown. | unit; `wire` reads usage only |
| `X-Yunshu-*` response headers | added | `Queue-Position`, `Queue-Est-Wait-Ms` (all streaming and non-streaming generation responses); `TTFT-Ms`, `Prefill-Tps`, `Decode-Tps`, `Cached-Tokens`, `Queue-Wait-Ms`, `Total-Ms`, `Spec`, `Spec-Acceptance` (non-streaming chat / completions). | unit |
| `error.x_yunshu.hint` / `.request_id`; `(hint: ...)` appended to `error.message` (OpenAI-format errors) | added | The fix, e.g. context too long, 401, 429, model loading. | real 2026-10-06: seen on every error answer of the `routes` checks (hint appended to the message) |
| `cache_salt` (Chat Completions, Completions, Responses, Messages) | added | A caller-supplied string partitions prefix-cache reuse; requests with different salts cannot reuse one another’s cached prefix. | unit `test_cache_salt.py`; see [Prompt caching APIs](../../frontend/docs/guides/prompt-caching.mdx) |
| `server_timeout_minutes` (Messages) | partial | Integer 15–60; wall deadline includes queue time and cancels generation. If omitted, Yunshu sets no limit (Anthropic's default is 60 minutes). A timeout returns an error. | unit `faults/test_admission.py` |
| `resumption` (Messages) | partial | Disabled has no effect; enabled reports unavailable at max-token and server-tool pause stops, and no continuation token is issued. Unknown tokens and malformed values are rejected. A cut streamed block at a max-token stop ends with `incomplete: true`; a streamed server timeout emits an error without that marker. | unit `test_anthropic_encoder.py`, `faults/test_admission.py`, `test_server_tools_anthropic.py` |
| `X-Yunshu-Deadline-Ms: N` request header (generation routes) | added | Wall time the client will wait, from arrival, queue wait included. Past it the generation is cancelled: `504` `deadline_exceeded` (`timeout_error` on Messages) before the stream starts, one terminal error event after. A malformed value is a 400. | unit |
| `X-Yunshu-Cache-Store: off` request header (generation routes) | added | The request reuses a cached prefix but its own prompt is not stored (VLM APC and text prefix cache); for one-shot callers so they do not evict multi-turn prefixes. Other values store as usual. Prefill plan unchanged. | unit |
| `429` `queue_full` / `503` `memory_pressure` with `Retry-After` (generation routes) | added | `YUNSHU_QUEUE_LIMIT` requests in flight, or memory nearly full while others run: refused at once in the route's dialect (`rate_limit_error` / `overloaded_error` on Messages) with `error.x_yunshu.queue_depth`, never queued without bound. | unit |
| `x_yunshu.cancelled` / `X-Yunshu-Cancelled: true` | added | The answer was cut short by `DELETE /v1/requests/{id}`, `POST /v1/cancel` or a deadline, so it is not mistaken for a finished one. | unit |
| `x_yunshu.context_policy` / `X-Yunshu-Context-Policy` | added | When the context-window manager (or Responses `truncation: "auto"`) removed turns: policy, tokens before / after, messages and roles removed, the budget. Streams carry it in the usage chunk / `: yunshu-stats` (headers are already sent). | unit |
| `x_yunshu.budget` | added | `max_tokens` (and `thinking_budget`) clamped to the room the prompt leaves in the context window: requested vs granted. A prompt that fills the window is a 400. | unit |

## Removed

| Route | Why |
|---|---|
| `POST /v1/video/generations` | Backend missing (`mlx_video`); the route answered 503 on every real setup. |
| `POST /v1/batch`, `/v1/batch/*` | A custom format that is neither the OpenAI Batch API nor used by anything. |
| `/sleep`, `/wake-up`, `/v1/sleep`, `/v1/wake-up`, `/sleep/status` | Management surface; nothing needs a sleeping server. |
| `/v1/start_profile`, `/v1/stop_profile`, `/v1/profile/*` | Debug tooling; use Instruments or the bench scripts. |
| `/api/v1/bench/*` (roofline, latency, throughput, bfcl-eval, model, batch) | In-server benchmarks; the CLI (`yunshu bench`) and `scripts/` cover them. |
| `/api/v1/gw/monitoring/*` dashboards for dead subsystems (`radix-tree`, `auto-tuner`, `request-coalescer`, `token-scheduler`, `attention-eviction`, `inflight-prefix-sharing`, `health-dashboard`, `batch-size`, `ane-embeddings`, `memory-pressure`, `response-cache`, `thinking-segments`, `reasoning-tokens`, `prefill-progress`) | Reported state of subsystems that no longer exist or never served anything. |
| `/v1/cachedContents/*` and the `cached_content` field | Gemini-style handle API; the automatic prefix cache and Anthropic `cache_control` do the same job. |
| `/v1/images/inpaint`, `/controlnet`, `/depth-guided` | Not OpenAI routes; half-built. |
| `/v1/audio/speech-to-speech/*`, `/v1/audio/voice-pipeline` | Not OpenAI routes; Realtime covers voice. |
| `/v1/token_count` | Replaced by `/tokenize` (`count`) and Anthropic `count_tokens`. |
| `scripts/audit_closure.py` | A self-grading endpoint tracker. |

The engine code only those routes used (video engine and pipeline, ControlNet block engine, STS engine) is deleted too. Loading a
video or speech-to-speech checkpoint fails with a clear message; image generation, including the real
Z-Image ControlNet through `control_image`, is unchanged.

## CLI

See [CLI guide](../../frontend/docs/guides/cli.mdx) for first-run selection, model management, monitoring, JSON and shell completion.

| Command | Status | Notes |
|---|---|---|
| `serve`, `chat`, `pull`, `doctor`, `config` (`set`, `unset`, `path`), `service` (`install`, `uninstall`, `start`, `stop`, `restart`, `status`, `logs`, `rotate-logs`), `cache` (`status`, `gc`), `model` (`list`, `info`, `load`, `unload`, `download`) | kept | Smoke-tested; `model load/unload` need the token on the server. |
| `setup`, `models` (`list`, `pull`, `show`, `rm`), `top`, `completion` (`zsh`, `bash`, `fish`) | added | First-run guidance; global `--json` produces machine-readable results; `top` JSON is one snapshot. |
| `launch claude` / `codex` / `opencode` / `pi` (`--dry-run`, `--effort`) | extended | Reads the model card and configures the agent with the real context window, output limit, reasoning levels and vision support; see [AGENT_COMPAT.md](../../frontend/docs/developers/agent-compat.mdx#launching-an-agent). |
| `status`, `diagnose gpu`, `diagnose server`, `diagnose bundle`, `launch list` | kept | `diagnose gpu` and `bench roofline` printed thousands of TFLOPS because the lazy matmuls were never evaluated; fixed. |
| `complete`, `embed`, `tokenize`, `detokenize`, `rerank`, `score`, `classify`, `transcribe`, `speak`, `ocr`, `image`, `image-edit`, `image-variations`, `voices`, `cancel` | kept | Talk to a running server. |
| `bench roofline`, `latency`, `throughput`, `memory`, `eval` | kept | |
| `image-inpaint`, `image-controlnet`, `image-depth`, `video`, `audio-enhance`, `audio-separate`, `audio-transform`, `voice-pipeline` | removed | Their routes are gone. |

### Native model management and retrieval contracts

Ollama `pull`, `copy`, `create` and `delete` use the Ollama body and response shapes in
multi-model mode. `pull` accepts Hugging Face native safetensors repositories (or an
already registered model), with a final `status: success` in JSON or NDJSON. `copy`
and `create {model, from}` persist a symlink name without duplicating weights. `delete`
unlinks that name, or removes checkpoint data inside the configured models directory;
external checkpoint paths are refused. Delete copies before deleting their source.
`create` rejects custom templates, system/messages, parameters, adapters, blobs and
quantization; GGUF conversion and Ollama registry downloads/uploads are unsupported.
These operations use the same administrative authorization as `/v1/models/load`.
`ps` lists only loaded models even when `/v1/models` omits private state fields.
Verification: unit regressions and the `ollama_management` real-server check; a real
run is required before claiming a dated result.

Responses freeform custom tools preserve plain-text `input` outward and in chained history,
with SDK-typed custom delta/done events. The model sees one internal string parameter;
that transport detail is not exposed in the public tool definition. Custom CFG formats
and custom + server-side tool combinations are refused with 400 rather than silently dropped.
Verification: real 2026-10-07 M3 `responses_custom_tool` on 0.8B and 3B,
stream / non-stream + chained tool output (`d26ebaaf`, `agentapi-smoke-custom-routes-1007b`).

Forced tools are checked before streaming headers. A tool grammar that cannot compile
(unsupported marker tokenization or recursive references) returns 400 with
`Cannot guarantee forced tool_choice`; auto retains its existing fallback.
Realtime `?model=` uses the HTTP lazy loader, including aliases, and emits an error
and closes on an unknown model or load failure. It never silently selects a different
model. Verification: unit + `forced_tool_uncompilable` / `realtime_lazy_load` checks.

`score` accepts vLLM's `queries/documents`, `queries/items`, `data_1/data_2` and the
legacy `text_1/text_2` names. A cross-encoder scores each pair jointly and receives
`instruction`; `chat_template_kwargs.instruction` takes precedence. A bi-encoder
ignores scoring instructions, matching [vLLM's score-template contract](https://docs.vllm.ai/en/latest/models/pooling_models/scoring/).
Other score template kwargs are rejected explicitly. `classify` remains Yunshu's
label-similarity extension (`input`, `labels`, temperature), rather than vLLM's
trained classification-head API (`input` or `messages`, no candidate labels,
`data[].probs/num_classes`). No trained classification head is implemented here;
clients must not treat its zero-shot scores as those probabilities.

## SDK coverage walk

`scripts/dev/api_coverage.py` reads the resource modules of the installed `openai` and `anthropic` SDKs (AST only) and lists every
endpoint they can request (600 on openai 3.31.0 / anthropic 2.2.0, websockets included). `tests/unit/test_api_coverage.py` fails when
one is neither served by the gateway nor declared in `scripts/dev/api_coverage_na.json` as `not_applicable` or `planned`, each with a
reason, and when a declaration matches nothing or still calls a served route planned/not applicable. An `implemented` declaration documents completed work but cannot hide a missing route. This replaces building the matrix from the routes
we already had (which is how `POST /v1/decisions` was missed). Current state: 75 implemented, 0 planned, 525 not applicable (OpenAI and Anthropic
skills, which mount into hosted sandboxes, SIP call control, organization and admin APIs, fine-tuning, Assistants/Threads, vector stores, hosted
agent platforms, video, containers, webhooks, ChatKit, Live).
Upgrading an SDK is the trigger: a new endpoint fails the test until someone decides.

## Known gaps

Accepted-but-ignored fields and response differences from the official references are in [Known divergences](#known-divergences); the rows below are behaviours, not fields.

| Item | State |
|---|---|
| Unknown `model` in single-model mode | Served, not 404 (deliberate, see the top). |
| Tool calling on tiny models with thinking off | Qwen3.5-0.8B without thinking emits malformed `<tool_call>` markup; the 27B and thinking-on paths pass the release gate. |

## Wire contract

`tests/unit/test_wire_*.py` drive the routers with the official `openai` and `anthropic` SDKs (Ollama over raw NDJSON in the unit tests; the real server runs use the `ollama` client) against a **scripted engine (mock)**; `m3sweep` runs the same client adapters (`tests/support/wire_clients.py`) against a real server (`wire` job), so one generation can be compared across dialects, stream against not.

| Guarantee | Where it is checked |
|---|---|
| Event order and field shapes: chat chunks (role first, one finish chunk, usage-only chunk, `[DONE]`), completions, Messages (`message_start` .. `message_stop`, thinking before text, `tool_use` blocks), Responses (`response.created` .. `response.completed` / `.incomplete`, ascending `sequence_number`, reasoning item before the message), Ollama NDJSON | `test_wire_stream_shapes.py` |
| Tools: single, parallel, `tool_choice` `required` / named / `none`, `parallel_tool_calls=false` / `disable_parallel_tool_use`, JSON schema reaching the engine, on chat, Messages, Responses and Ollama, stream and not | `test_wire_tools_matrix.py` |
| Usage: prompt / completion / reasoning / cached agree between stream and non-stream and across dialects for plain, cached, thinking, truncated, stop-string, zero-output and cut-off-while-thinking generations; details never exceed their totals; Anthropic `message_delta.usage` restates the prompt split (`input_tokens`, `cache_*`) and the cumulative output | `test_wire_usage_matrix.py`, `test_wire_usage_invariants.py` (shapes in `yunshu_gateway/usage_shapes.py`) |
| A failure after the stream headers is one terminal error event on the same response, never a second HTTP response and never a clean-looking finish: chat / completions `data: {"error": ...}` then `[DONE]`; Messages `event: error` (no `message_delta` / `message_stop`); Responses `response.failed`; Ollama `{"error": ...}` line; `/v1/stream` ends with `done(reason=error)`; Realtime sends `error` then `response.done` with `status: failed` and `status_details`. Cancel stops generation on `/v1/stream`, Responses WS and Realtime | `test_wire_errors.py` |
| The capability contract answers every dialect in its own error shape | `test_capability_contract_dialects.py` |

Known, accepted differences: with `tool_choice: none` a model that still emits tool-call markup has it returned as plain text when
streaming; non-streaming chat and Messages strip it. A non-stream answer's content
is whitespace-trimmed, a stream's concatenated deltas are not.

### Tool arguments while they are written

A streamed call sends its id and name once the name is certain and allowed, then its arguments as a growing prefix of the final JSON
string: `tool_calls[].function.arguments` (chat), `input_json_delta` (Messages), `response.function_call_arguments.delta` then `.done`
(Responses). The pieces of a delivered call join to exactly the non-streamed arguments. Declared string arguments arrive as they are
written; numbers, objects, undeclared values and values that start with white space arrive with the whole call. A call that is cut
off or turns out ambiguous after pieces were sent is never closed: its JSON does not parse, chat ends with `length`, Messages with
`max_tokens`, Responses with `response.incomplete` (the call is not in `response.output` and has no `.done` event). Gemini and Ollama
send whole calls, as their protocols carry complete arguments. These formats send whole calls (`tool_partial.WHOLE` says why):
Llama 3 JSON and pythonic, pythonic, JSON message, DeepSeek V3, MiniCPM5, Phi-4 mini, Cohere2 MoE, Ergo, Inkling, MiniMax M3 and
template-derived formats. While nothing is ready the stream carries a keep-alive comment every 5 s (Responses: an
`response.in_progress` event every 4 s).

## Sampling contract

`logprobs` and `top_logprobs` report the model distribution after request logit
processors and constraint masks, before temperature, top-k/top-p/min-p, XTC or
Mirostat truncation. This applies to plain rows and speculative windows alike;
requesting a report does not change the token draw.

- **Seeded sampling is position-keyed.** On every VLM-runner path (the round driver, alone or
  mixed with other requests) the token drawn at generation index `g` is a function
  of `(logits, seed, g)` only, so the same `seed` gives the same stream whatever the admission
  path or concurrency, given batch-invariant logits. Unseeded requests draw a random seed.
  Exceptions that stay stateful: XTC (`xtc_probability > 0`) and the round driver's own sampler. Different paths are different (equally correct) random
  streams, not a distribution bias.
- **`top_p`** always keeps the most probable token; `top_p = 0` therefore means greedy over the
  filtered row.
- **`top_k`** at or above the vocabulary size means "no truncation" (no error); `0` disables it.
- **`n > 1`** choice `i` uses seed `seed + i` reduced to 64 bits (choice 0 keeps `seed`),
  identically on chat, completions and responses.
- **`seed`** may be any integer of any width: it is reduced to the 64 bits the sampler keys on, so
  `7`, `2**64 + 7` and `-(2**64) + 7` ask for the same stream.

Prompt-cache boundaries on the batch runner are resolved against the full rendered
chat template. Anthropic `cache_control` on system text blocks, native tool
JSON definitions, message text, text documents and tool-result text creates an
exact hybrid checkpoint at that token endpoint. Top-level automatic
`cache_control` moves to the last eligible block. Up to four writes, `5m` and
`1h` inactivity TTLs are supported; a successful read refreshes TTL. RAM and
entry budgets can evict an endpoint earlier. A marker inside a BPE token keeps
that token in the uncached suffix. Diagnostic rendering must reproduce the
original prompt exactly. Image placeholder expansions are verified against the
processor's actual token IDs; an endpoint inside a media span is rejected.

`cache_creation_input_tokens` counts only successfully stored breakpoint tokens
beyond the restored prefix. `cache_read_input_tokens` counts the actual restored
prefix; those two fields plus `input_tokens` equal the rendered prompt length.
OpenAI chat/Responses `cached_tokens` is the actual restored token count, without
cloud billing rounding. OpenAI text content blocks carrying
`prompt_cache_breakpoint: {"mode": "explicit"}` use the same renderer mapping.
Automatic APC remains available without hints. Proprietary cloud model minimum
lengths, cloud billing rates and guaranteed 24-hour residency are not emulated.

Explicit endpoints have a separate numerical cache identity. Their suffixes
finish the same absolute prefill spans as a cold request; restores from a
different earlier breakpoint plan are rejected. These endpoints are retained
within this process's bounded APC policy; a restart may require a new write.

### Text reranking and classification heads

Text `Qwen3-Reranker` checkpoints use the model-card Transformers prompt and the
last-position yes/no logits, with a sigmoid of the logit difference. Original
`BertForSequenceClassification`, `RobertaForSequenceClassification` and
`XLMRobertaForSequenceClassification` safetensors checkpoints use their trained
heads, including published quantized encoder/head weights through mlx-vlm.
Other head architectures return a load error; Jina v3 `JinaForRanking` is a
separate unsupported architecture. Encoder heads require the `vision` extra
(mlx-vlm); no mlx-embeddings source or reconstructed classifier is used. Model cards report the effective
serving window: Qwen3 scoring caps at 8192 tokens; RoBERTa position padding offsets
and the tokenizer window constrain encoder inputs. Busy scoring work blocks
non-forced model unload, including when its HTTP waiter has been cancelled.

`POST /v1/rerank` retains `query`, `documents`, `instruction`, `top_n`, and
`return_documents`, and the existing `results[{index,relevance_score,document?}]`
shape. Text cross-encoders require string inputs; image objects require a VL reranker.

`POST /v1/score` uses joint query/document scoring for single-label head models
(sigmoid) and Qwen3 rerankers (yes/no probability), and cosine similarity for
embedding models. vLLM's `queries` / `documents` names are accepted alongside the
existing `text_1` / `text_2`. Scalar/list and length-one broadcasting preserve one
result per pair. `use_activation: false` returns the trained raw logit (Qwen3:
yes-minus-no logit), while omission or `null` uses probability scores. `instruction`
is passed to the Qwen3 prompt. `dot` / `euclidean` remain embedding-only extensions.

For trained heads, `POST /v1/classify` accepts `input` as a string or list and no
`labels`. It returns `data[{object:"classification",index,probs}]` with checkpoint
`labels` in head order: softmax for single-label multiclass, sigmoid for one logit
or a checkpoint declaring `multi_label_classification`. A scalar input also returns
the existing sorted `results[{label,score,index}]` convenience field. Providing
candidate labels selects the existing embedding-based zero-shot mode and is rejected
on trained heads. `temperature` applies only to the embedding-based mode.

The rerank probe (`scripts/research/rerank_parity.py`, one gpuq job at priority -1; [probe table](VERIFICATION.md#probe-scripts-that-run-directly))
checks candidate HTTP scores against independent float32 CPU Transformers recipes
on four small original checkpoints (five pairs, including a long document, and
three classification inputs). This capability stage uses the original
checkpoint as its numerical oracle; the base commit is pinned and recorded, but
has no trained-head endpoint to compare against. Scores must differ by at most
0.003 and preserve every ranking. No speed claims are made by this stage.

The recipes follow the [Qwen model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)
and [vLLM scoring semantics](https://docs.vllm.ai/en/latest/models/pooling_models/scoring/).

Verified 2026-10-07 on M5, code commit `08a91d28`, yv base `5269e9e5`:
Qwen3-Reranker-0.6B, BGE-reranker-base, MiniLM-L-6-v2 (five pairs, including the
5840-character document), and BERT-tiny SST2 (three inputs). The candidate used
`TextScoringEngine` through `instantiate_engine`; all rankings matched independent
CPU Transformers float32 inference. Maximum probability errors were respectively
0.000208504, 0.000011891, 0.000037973 and 0.000001683 (limit 0.003). Raw score
activation, broadcasting and the registered embed-route checks passed. Evidence: the run's `verdict.json` (kept outside the repository).
This is numerical and API evidence, with no speed or retrieval-quality claim.

### Published retrieval checkpoints

EmbeddingGemma 2 published bf16/4bit loading, quantized BERT-family trained heads,
and Qwen3-VL retrieval wrapper contracts are described in
[PRIOR_ART_FORMATS.md](../../frontend/docs/developers/prior-art-formats.mdx). Jina v3 `JinaForRanking` remains
explicitly unsupported. Empty VL embeddings return `[]` without processor work.

### Evals

All 12 OpenAI Evals endpoints are served under `/v1/evals`: create/list/retrieve/update/delete evals; create/list/retrieve/cancel/delete runs; list/retrieve run output items. SDK 3.26 tests and the `evals` real-server route check cover them. See the [official Evals reference](https://developers.openai.com/api/reference/resources/evals/methods/create).

Runs accept `jsonl` and `completions` data sources, with inline `file_content`, Files API `file_id`, or `stored_completions` filtered by model, metadata and inclusive creation timestamps. `completions` can sample the local model using message templates or an item reference. Items are validated against the eval's JSON schema before scheduling. Stored completions read the exact atomic JSON storage format of apiplanned (`fc28350d`) without copying its module; merged stored-completion support supplies `store=true` ingestion.

Supported graders: `string_check` (`eq`, `ne`, substring `like`/case-insensitive `ilike`), `text_similarity`, `score_model`, and `label_model`. Similarity is model-free: token-frequency cosine, character SequenceMatcher fuzzy match, effective-order sentence BLEU without smoothing, GLEU, ROUGE n-gram F1 (1–5), ROUGE-L F1, and exact-token METEOR with fragmentation penalty on both candidate and reference alignments (no stemming/synonym corpus). Lexical metrics return 0 for empty token inputs or unavailable n-grams; character fuzzy match preserves its raw-string equality/whitespace behavior. Scores use a caller-supplied pass threshold; local model graders request schema-constrained JSON through `/v1/chat/completions`. SDK Evals text/image/audio content blocks are normalized to the ordinary chat wire format. Python graders and Responses sampling sources return 400 as unsupported.

**x-yunshu extension grader `yunshu.answer_match`** (not in the OpenAI spec; the spec graders are unchanged and a client that never sends it sees no difference). It extracts the answer from a free-form reply, then compares: `extract: "choice_letter"` (`letters`, default `ABCD`; the letter of `reference`), `"last_number"` (the last number against the last integer of `reference`), `"contains_any"` (any of `references`, a list or JSON list string, case-insensitively) or `"python_tests"` (the reply's code runs against `tests` defining `check(candidate)` for `entry_point`, with `prompt` completing a body-only reply; it runs in the code sandbox with its time, memory and network limits, never in the server process). `input`, `reference`, `references`, `tests`, `entry_point` and `prompt` are templates like every grader field. The grade is 0 or 1. `yunshu eval` uses it, so the CLI benchmarks are one more client of this route.

State uses atomic JSON replacement under `YUNSHU_EVALS_DIR` (default `~/.yunshu/evals`). Source rows and grader definitions are snapshotted per run; credentials stay in memory. Pure lexical grading uses one dedicated CPU worker with cooperative cancellation, keeping metadata and cancel routes available during long comparisons. Cancellation interrupts CPU grading and the active normal request, preserving completed items. Deleted evals cascade to their runs; parent checks and progress writes are serialized with deletion, and recovery removes orphan children after an interrupted cascade. Interrupted runs become `failed` on server restart; they are not automatically replayed. Reports are available through output-item routes (`report_url` is empty; no hosted dashboard). Maximum 10,000 rows per run; list pages accept 1–100 items with cursor/order/status filtering.
### Single-operator console backend

All five routes below use the model-management admin authentication contract:
set `YUNSHU_AUTH_TOKEN` and present it as Bearer / `x-api-key`, or explicitly opt
into `YUNSHU_AUTH_DISABLED`. Unconfigured admin access is denied.

| Route | Contract |
|---|---|
| `GET /v1/yunshu/host` | CPU-only `pmset -g therm`, `pmset -g batt`, OS memory pressure and memory/swap bytes. Cached 15 s; failed probes return `state: unknown` and `reason`. No root required. A console read (`can_infer`): 200 with no token configured, 401 without the token once one is set. | real 2026-10-24: gpuq 1024-122717-00-apigaps-host2 (no token: 200), 1024-113052-00-apigaps-hosttoken (token: 401 without, 200 with) |
| `POST /v1/yunshu/models/register` | `{model, path}`: validate local config/model type and complete safetensors shards; register without loading or copying. Accepts an HF cache snapshot directory, including shard symlinks into `blobs/`; index filenames must be relative and cannot contain `..`. Requires multi-model mode; registration lasts for this process. Duplicate id: 409; invalid checkpoint: 400. |
| `DELETE /v1/yunshu/models/register/{model_id}` | Remove only an unloaded, non-loading registration (409 otherwise). Does not delete checkpoint files or HF cache. |
| `POST /v1/yunshu/models/cancel` | `{model}`: mark an active load and/or HF pull for cooperative cancellation. 202-style `status: cancelling` response (HTTP 200); poll status until loading clears. MLX work already executing is safely drained, then stopped and discarded, never handed to waiters. HF partial files remain resumable. No active operation: 404. |
| `GET /v1/yunshu/requests/recent?limit=50` | Latest completed successful requests, newest first (limit 1–512), including `latency`. In-memory bounded metadata only; no prompt/response bodies. |

`x_yunshu.latency` and recent rows expose `milestones_ms` relative to gateway
receive, and `durations_ms` for model lease, gateway admission, engine queue,
template/tokenize (including media preparation on VLM), APC lookup/restore,
prefill, first decode and SSE first flush. All use the same monotonic
`perf_counter` clock. Missing or fused stages are `null`, not invented zeroes.
The first-flush boundary is completion of ASGI `send` for the first content event,
not network delivery at the client. Engine prefill completion is a host callback
boundary, not a GPU profiler measurement; upstream may fuse its last forward
with first-token sampling. Gateway admission precedes model acquisition; runner
admission follows templating, so these milestones describe actual execution order.

Real-server coverage is registered in `scripts/research/route_checks.py`;
`scripts/research/consolefeat_routes.py --model PATH --src CAND/python --out FILE` (a gpuq job at priority -1;
[probe table](VERIFICATION.md#probe-scripts-that-run-directly)) runs the small-model cancellation, registration,
host and SSE-latency probe on the pinned candidate.

### Host power and request energy

`GET /v1/yunshu/host` preserves consolefeat host fields and adds cached `telemetry`
(CPU/GPU/ANE/DRAM/package watts, active GPU MHz/ratio, die temperatures, explicit
unknown reasons), as a console read (`can_infer`). `x_yunshu.energy` and
`GET /v1/yunshu/requests/recent` expose GPU+DRAM phase-window estimates. See
[TELEMETRY.md](../../frontend/docs/guides/telemetry.mdx) for the exact schema, cache ages, and concurrency limits.

### Console round 10 backend data

All routes require the same admin authentication as model management. OpenAPI lists
the routes and query parameters. M5 Qwen3.5-0.8B-MLX-bf16 pilot (2026-10-08, `1159a343`) passed all six console checks via job `1008-142909-00-consolegaps-tiny-pilot-1008-console-cand-a1-44f5`: entries/events, schema enforcement, bundle/manifest, impact, clear and history after restart. A second M5 served check at `e9ddd468` also passed all six checks (`1008-145849-00-consolegaps-tiny-final-1008-console-cand-a1-5911`); the final worker report carries merge-gate evidence.

| Route | Behavior |
|---|---|
| `GET /v1/yunshu/spec-decode` | Process-lifetime VLM MTP/DFlash counters and drafted/accepted tokens per zero-based draft depth; tree siblings share the depth denominator. Prometheus `yunshu_spec_decode_*_total`, labelled by engine/mode/position, uses the same totals. |
| `GET /v1/yunshu/cache?limit=&offset=` | A page of APC entries (`limit` default 500, max 5000; `count` is the total, `offset` / `limit` echo the page): model, namespace, tokens, logical/attributed physical bytes, tier, last hit and process hits. Up to 512 lifecycle events, reason and originating request ID when known. Read-side snapshots run on the existing MLX executor. |
| `POST /v1/yunshu/cache/clear` | Refuses if any loaded engine cannot be proven idle (409). Clears resident APC, including pending WARM encode results; keeps SSD files and WARM configuration. Scope is explicitly `resident_apc`. |
| `GET /v1/yunshu/requests/history?limit=50&before=CURSOR` | Newest-first rotated serve-log metadata; limit 1–512, opaque exclusive cursor. Disabled log returns `enabled:false`. Unknown old measurements remain null. `YUNSHU_SERVE_LOG_RETENTION_DAYS` filters aged records; MAX_MB/KEEP bound stored bytes. No prompt/output/token IDs. |
| `GET /v1/yunshu/bundle/manifest` | Exact top-level fields included by `yunshu_gateway.diagnostics.bundle.build`, redaction/exclusion policy and line caps. |
| `GET /v1/yunshu/bundle` | JSON attachment from the diagnostics builder (`yunshu_gateway.diagnostics`, also used by `yunshu diagnose bundle`); no upload. |
| `GET /v1/yunshu/models/impact?model=ID` | Non-forced unload rejects in-flight requests (does not wait or interrupt). Advisory pre-load budget/slot LRU eviction list; post-load pressure is rechecked separately. Multi-model mode required. |

Recent rows now carry `model`, `speculative` (rounds and per-depth counts), cache
provenance and `structured_output`. Response `x_yunshu.structured_output` reports
`requested`, `enforced`, `engine`, `grammar_backend` and a reason. Enforcement means
the actual constraint was installed; output JSON validation remains a client task,
and a response cut short by max_tokens can be incomplete. No constraint setup
failure is represented as enforced. Status request rows always include `model`
(null only before the requested model has been attributed).

Cache physical bytes mean attributed array/storage bytes, not allocator footprint.
SSD file physical bytes include headers; primary logical bytes are tensor payload size, lower-tier logical bytes are restored raw-file size. `device` names a configured lower tier; unknown metadata is null. Entry hit
counts are bounded process metadata and restart at zero. Events are bounded and
may omit earlier lifecycle changes; a null request ID denotes an unattributed
background/legacy operation. Persistent history cursors are exclusive; concurrent
rotation can omit a row that leaves retention while paging.

### Agent-client additions (2026-10-07)

Responses client tools `custom`, legacy `local_shell`, and client-executed `tool_search`
are adapted to the model's function template and returned as `custom_tool_call`,
`local_shell_call`, and `tool_search_call`. `call_id` survives manual history and
`previous_response_id`; legacy shell outputs may identify the call with `id`.
Custom input supports text, regex, and Lark formats. Forced custom input streams
incrementally through the constrained decoder. Auto mode preserves text streaming;
a selected grammar-bearing custom call adds a constrained generation, sharing the
request's output-token budget. Deferred schemas remain hidden until loaded by a
client `tool_search_output`. Hosted tool search and duplicate names across namespaces
are rejected explicitly.

Anthropic documents accept text, custom content, stored-file references, and bounded
PDF base64/HTTPS sources. Vision models receive PDF page images and the text layer;
image-only PDFs require a vision model. Citations use checked character, page, or
content-block ranges and round-trip as `citations_delta` events. Document requests with
citations enabled stream live: only a possible partial `[[cite:...]]` marker is
held, and validated markers emit `citations_delta` immediately. Invalid source ranges
emit an SSE error without a successful terminal event. Client tool
schemas cover versioned bash, text editor, and legacy computer tools; computer zoom
is opt-in, and text-editor `max_characters` is tool configuration. The newer
`computer_toolset_20260801` member protocol is not implemented.

Chat and text completions support `stream_options.continuous_usage_stats` together with `include_usage`.
HTTP(S) video fetches use DNS-pinned redirects, TLS verification, and
`YUNSHU_MEDIA_MAX_VIDEO_BYTES` (100 MiB by default). `POST /apply-template` renders the
loaded tokenizer's template; `GET /props` exposes minimal loaded-model properties.
Both have `/v1` aliases.

CPU regression evidence: `test_agent_client_compat.py`. The served checks are the cells `agent_custom_tool_formats`,
`agent_local_shell_tool_search`, `agent_anthropic_client_tools`, `agent_document_citations`,
`agent_continuous_usage` and `agent_http_video_url` (`yunshu-verify run --model <id> --only 'agent_*'`) and the route
check `agent-template-props`, which `yunshu-verify probe client_compat` runs on two small models on the M3, on the
commit-pinned tree, failing closed on a missing or unsuccessful check.
Real-server evidence: the `client_compat` (M3 lane, `codexcompat-m3-1008u`) and `client_compat_m5` (`codexcompat-m5-tiny-short-1008x`) yv suites passed on 2026-10-08 at commit `0d427de7` with the 0.8B and 3B text models only; the probes have not been re-run on the 27B or on current main.


### Responses computer and local voice enrollment

`tools: [{"type":"computer"}]` maps to a local function schema with nine action
variants. Responses expose `computer_call.actions` in order, and
`computer_call_output` screenshots (URL or local file ID) retain their `call_id` and
vision content. The client executes every action. The gateway does not execute a
computer action or invent model safety checks; `pending_safety_checks` is empty.
Legacy single `action` input calls can be replayed, while the new tool emits `actions`.

`POST /v1/audio/voice_consents` records multipart `name`, `language`, `recording`.
`POST /v1/audio/voices` accepts `name`, `consent` and `audio_sample` through the OpenAI
SDK. Consent IDs are local; OpenAI-hosted consent IDs cannot be resolved here.
Audio must decode locally, be at most 10 MiB and 60 seconds, with at most 10 MiB
of decoded PCM. Enrollment keeps the reference and metadata in the bounded Files
store (`YUNSHU_FILES_DIR`, quota and TTL apply). It records a submitted consent;
it does not authenticate a speaker's identity. `GET /v1/audio/voices` includes
custom records. Speech accepts `voice: {"id":"voice_..."}` only for TTS models with
an explicit `ref_audio` generate parameter. Other models return a clear 400.
Qwen3-TTS Base also requires `ref_text` (sample transcript): submit it at enrollment
with SDK `extra_body` or in the speech request. Its CustomVoice/VoiceDesign variants
ignore cloning references and are rejected. Prompt-designed Live voices are
unsupported. Enrollment requires the audio extra.

CPU SDK and streaming evidence: `tests/unit/test_respfeat.py`. Real-server checks
are `respfeat-computer`, `respfeat-citations`, `respfeat-voices`, `respfeat-webrtc`;
`scripts/research/respfeat_routes.py --device m5` runs one M5 Qwen3.5-0.8B job with a ten-minute budget ([probe table](VERIFICATION.md#probe-scripts-that-run-directly)).
Enrollment evidence does not claim a real TTS voice-cloning round trip.
## Memory units

All engine-returned `*_gb` fields use binary GiB: 1 GiB = 1024^3 bytes,
with exact integer `*_bytes` siblings. This includes status memory, model `size_gb` /
`size_bytes`, model-pool memory, hardware info and trace host statistics.
A 128 GB Mac reports `total_gb: 128.0`; earlier decimal values were about 7% higher.
Prometheus memory metrics remain in bytes. See [API extensions](../../frontend/docs/api/extensions.mdx#memory-units).

### API keys and quotas

A key is presented like the token (`Authorization: Bearer ysk-...` or `x-api-key`). Over a quota the answer is 429 in the route's own error dialect (OpenAI `rate_limit_error`, Anthropic `rate_limit_error`, JSON-RPC for `/v1/mcp`) with `Retry-After` and `code` `requests_per_day_exceeded`, `tokens_per_day_exceeded` or `max_concurrent_exceeded`. The day is a rolling 24 h window in 5-minute buckets; token usage is counted when a request finishes, so a token quota stops the next request after it is crossed. A disabled, expired or unknown key is 401; an `infer` key on an admin route is 403. The realtime WebSocket accepts keys (infer or admin scope) but does not count against quotas.

### Native agent census (2026-10-22)

The census starts from `8036c167` and uses isolated Claude Code, Codex CLI and
opencode installations, scripted request capture, real CLI tasks, official SDK
server-tool checks, and request replay on one M5 Qwen3.8-27B server. Raw evidence,
job IDs and the comparison with the 2026-10-07 census are recorded in the worker
report. A scripted mock's HTTP 200 establishes what the client sends, not what
Yunshu implements; live replay and task results establish the served behavior.
No inference arithmetic changes are part of this census.

The earlier `thinking.display` description in AGENT_COMPAT.md treated it as
meaningless locally. The Anthropic [thinking display](https://platform.claude.com/docs/en/build-with-claude/thinking#controlling-thinking-display)
and [streaming](https://platform.claude.com/docs/en/build-with-claude/streaming#thinking-delta)
contracts require hiding reasoning for `omitted` / `updates`; this is now enforced
at the public Messages boundary, including document and server-tool wrappers.
Hidden thinking uses the existing local Responses reasoning envelope for stateless
continuity. This envelope is base64, not encryption or authentication; foreign
provider signatures cannot be restored. Claude progress updates are not generated. Context edits and deferred Anthropic MCP schema loading remain
partial, even when their request objects validate.

Finished speculative-request KV storage can serve as the next APC restore destination. Its bytes are deducted from the configured allocator-pool budget, are reported as `apc_restore_buffers`, and are released by the 30-second idle trim. Stored checkpoint values and zero padding overwrite the destination before use.


Chat also translates deprecated `functions` / `function_call` into the function-tool path,
returns `message.function_call` / streamed `delta.function_call` and finish reason `function_call`,
and pairs old `role: "function"` results by name (a missing name is inferred from the preceding call, otherwise 400). Modern `tools` and message `tool_calls` take precedence over legacy fields. Empty/null legacy calls are absent; malformed history calls return a named 400. Stored input messages retain their original legacy/custom dialect.
Custom chat tools use `tool_calls[].custom` with raw string `input`; streamed custom input is buffered
until its internal JSON string is complete, so escaping never leaks. Text format is supported;
`tools.custom.format` grammar is refused by name. CPU evidence: `test_chat_tool_compat.py`.
`best_of` already samples all candidates, ranks mean completion logprob, returns `n`, and bills all
candidates; echo prompt scores do not enter the ranking (`test_completions_best_of_and_prompt_billing_routes.py`).


Usage details (`prompt_tokens_details.cached_tokens` / `completion_tokens_details.reasoning_tokens`,
Responses `input_tokens_details` / `output_tokens_details`, Messages cache split) are present on
both generation modes, including the usage-only chunk requested by `stream_options.include_usage`.
Zero-token completions also carry those details and honor SSE. Modality token counts that the engine
does not measure remain omitted optional fields; they are not fabricated as zero.
The actual-tier behavior follows the [OpenAI Chat reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).


Ollama sampling options use the same validators and limits as Chat Completions, including negative
`top_k` meaning disabled and large `top_k` meaning no truncation. Numeric `num_predict` is truncated to an integer; nonpositive values use the model output/context limit and positive values obey the shared output bound. Strings and booleans return a named 400. Unmapped options (all options on embeddings) are logged once per name per process and ignored; no new Ollama response field is added. Raw/suffix `top_logprobs` accepts 0–20 and caps the completions representation at 5.
`load_duration` reports the request's measured cold lease/load time in nanoseconds and is zero
for a model already loaded. This also works for in-process chat/generate rounds and empty load
requests. `keep_alive` reaches normal, raw/suffix and embedding requests; existing admin scope and
idle-unload semantics apply. CPU evidence: `test_ollama_api.py`, `test_ollama_load_duration.py`.


CPU speculative-logprob parity (`test_round_driver_dense.py::test_a_dense_logprobs_row_drafts_and_reports_the_plain_values`):
a random-weight tiny Llama emits the same 48 token IDs in order with n-gram speculation on/off;
21 drafted tokens are accepted. Chosen logprobs have maximum absolute difference 0; ordered top-2
IDs agree and their values differ by less than 1e-4. This is CPU dense-layer evidence, not a new
GPU MTP/DFlash measurement. Existing Metal tests cover the packed speculative paths.
