# Historical reference snapshot

Retained from the guide at `dca4e7974` during documentation consolidation. Dates and measurements below belong to their original runs; this page is not current configuration guidance.

# Coding-agent compatibility


> Console docs: the maintained, translated version of this page is `/docs/developers/agent-compat` (source `frontend/docs/developers/agent-compat.mdx`). This file stays as the repository-side reference read by tooling.
Yunshu's goal for coding agents is near-native fidelity: Claude Code, Codex CLI, opencode and the SDKs
should find every endpoint, header, beta, tool type and server-side tool they use working like the real
Anthropic / OpenAI APIs, not only correct generation. This page is the evidence: what each agent
actually calls (a census of the real CLIs), what Yunshu does with it, and what is still missing.

The raw census data is private (a local, ignored per-date `agent-census` directory the census scripts write to); the tools that
produce it are in `scripts/research/agent_compat/` (below).

## Method

| Piece | What it does |
|---|---|
| `census_server.py` | A scripted, recording mock model server. Records **every** request (method, path, query, headers, body), answers a script of tool calls so the agent walks a session, returns 404 for unknown paths, and answers `web_search_*` requests with spec-shaped server-tool blocks so the client parser is exercised. No GPU. |
| `census.py` | Runs the pinned CLIs (Claude Code 2.1.285, Codex 0.157.1, opencode 1.18.33 from `agentic-clis`) through 27 scripted sessions: plain, bash / edit, sub-agents, web search / fetch, MCP, images, thinking, `/context`, `/cost`, `/compact`, status line, model discovery, Codex reasoning / compaction / websocket / catalog, opencode. Isolation: scrubbed env, isolated `HOME` / `CLAUDE_CONFIG_DIR` / `CODEX_HOME`, `sandbox-exec` denying everything but loopback. |
| `census_tui.py` | Drives an agent's interactive TUI in a pty (`/status`, `/model`). |
| `replay.py`, `replay_report.py` | Replays every recorded request against a real Yunshu (baseline vs current) and compares status / stream validity. |
| `e2e_agents.py`, `e2e_sdk.py`, `capture_proxy.py`, `fake_searxng.py`, `tiny_mcp.py` | End-to-end runs of the real agents and the official SDKs against a real model, with a fake SearXNG (fixed corpus with a checkable fact), a tiny MCP server and a full-capture proxy. |

## What the agents call

### Claude Code 2.1.285

| Request | When | Yunshu |
|---|---|---|
| `POST /v1/messages?beta=true`, `stream: true` | every turn. `anthropic-beta: claude-code-20250219,interleaved-thinking-2025-05-14,thinking-token-count-2026-05-13,context-management-2025-06-27,prompt-caching-scope-2026-01-05,mid-conversation-system-2026-04-07,mid-conversation-tool-changes-2026-07-01,effort-2025-11-24`. Body: `system` as 3 blocks (`cache_control: ephemeral` on blocks 1-2, block 0 is `x-anthropic-billing-header: ...`), `messages` including `role: "system"` entries mid-conversation, 18-20 client tools, `thinking: {type: "adaptive"}`, `output_config: {effort}`, `context_management: {edits: [clear_thinking_20251015]}`, `metadata.user_id`, `max_tokens: 32000` | served. `adaptive` thinking and `output_config` used to be a 422 (`thinking.type must be 'enabled' or 'disabled'`); fixed. |
| `POST /v1/messages/count_tokens?beta=true` | `/context` (14 calls: one per tool group and message category), beta `token-counting-2024-11-01` | served (counts system, messages, tools) |
| `GET /v1/models?limit=1000` | only with `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1`: fills `/model` | served, with `max_input_tokens`, `max_tokens`, `capabilities` |
| `POST /v1/messages` with `tools: [{type: "web_search_20250305", name: "web_search", max_uses: 8}]`, `tool_choice: auto`, the prompt "Perform a web search for the query: ..." | its WebSearch tool: the search runs **server-side** and the client renders the `web_search_tool_result` blocks | implemented (server tools, below) |
| small-model calls (`ANTHROPIC_SMALL_FAST_MODEL`, Haiku alias) | titles, summaries, the WebFetch page summary | served |
| MCP servers | **client-side**: the CLI connects, tools reach the model as `mcp__server__tool` function tools | nothing to serve; needs ordinary tool calling |
| WebFetch | **client-side** fetch, then a small-model summary call | nothing to serve |
| sub-agents (`Agent` / `Task`), `/compact` | ordinary `/v1/messages` calls | served |

With traffic to Anthropic blocked, nothing else was requested: no telemetry, OAuth or update calls. The
interactive TUI runs a preflight against `api.anthropic.com/api/hello` only during first-run onboarding.

Facts the CLI does **not** learn from a custom server: the context window (it assumes 200K for an unknown
model id, which is why `CLAUDE_CODE_MAX_CONTEXT_TOKENS` exists; `/v1/models` `max_input_tokens` feeds the
picker only) and prices (it prints a made-up cost for the unknown model). `yunshu launch claude` sets the
window; the cost line is Claude Code's own arithmetic and cannot be corrected from the server.

### Codex CLI 0.157.1

| Request | When | Yunshu |
|---|---|---|
| `POST /v1/responses`, `stream: true`, `store: false` | every turn. Body: `instructions` (~17 KB), `input` items (`developer` and `user` messages with `input_text`, `function_call`, `function_call_output`, `reasoning`), `tools` of type `function`, `namespace` (`multi_agent_v1`, with nested `tools`) and `web_search`, `parallel_tool_calls`, `reasoning: {effort?, summary: "auto"}`, `include: ["reasoning.encrypted_content"]`, `prompt_cache_key`, `client_metadata`. Headers `originator: codex_exec`, `session-id`, `thread-id`, `x-codex-*` | served; the `namespace` and `web_search` tools used to be a 422 (the tool model required a `name`); fixed |
| `GET /v1/responses` with `Upgrade: websocket`, `OpenAI-Beta: responses_websockets=2026-02-06` | only when the provider sets `supports_websockets = true`; three attempts, then POST | `WS /v1/responses` exists (see TRANSPORTS.md) |
| compaction | local: an ordinary `POST /v1/responses` with `tools: []`, `parallel_tool_calls: false` and the summary prompt; **no** `/responses/compact` for a custom provider | served |
| model metadata | **never** fetched from a custom provider (no `GET /models`); without a catalog Codex prints "Model metadata not found", sends no reasoning effort and offers only its built-in OpenAI models in `/model` | `yunshu launch codex` passes `model_catalog_json` |
| `web_search` (`web_search = "live"`) | adds a `{type: "web_search"}` tool; expects `web_search_call` items | implemented |
| MCP servers | client-side (function tools) | nothing to serve |

### opencode 1.18.33

| Request | When | Yunshu |
|---|---|---|
| `POST /v1/chat/completions`, `stream_options: {include_usage: true}`, `max_tokens: 32000` | every turn; 9 function tools; title generation runs a first request with `reasoning_effort: "low"`; headers `x-session-id`, `x-session-affinity` | served |
| `/models` | not fetched (`OPENCODE_DISABLE_MODELS_FETCH`); limits come from `provider.*.models.*.limit` | `yunshu launch opencode` passes them |

## Drift against the latest CLIs

The tables above describe the pinned census CLIs. `scripts/dev/agentcompat` (below) reruns the census with
the newest releases and fails when anything new is not written down here. Last run: 2026-12-27 —
Claude Code 2.1.358, Codex 0.180.0, opencode 1.19.6 (the newest published at that date).

| New item | Seen in | Yunshu |
|---|---|---|
| `anthropic-beta: thinking-display-updates-2026-08-18` | Claude Code 2.1.291, every turn | accepted; betas are never rejected |
| `thinking.display` (`thinking: {type: "adaptive", display: "updates"}`) | Claude Code 2.1.291 | `omitted` / `updates` hide local reasoning (streaming and non-streaming); no separate progress-update channel is generated. `summarized` / absent preserve local visible reasoning. Hidden thinking round-trips through a local opaque signature envelope (base64, not encryption); streams emit the matching `signature_delta` before block stop. See API_SURFACE.md |
| header `x-opencode-session-id` | opencode 1.18.34 | ignored (no session header is read; the prefix cache matches by content) |
| `GET /health` | not an agent: one `python-httpx/0.28.1` request reached the census mock in the middle of the Claude Code `cc_task` session (2026-11-10); every CLI request in that session came from `claude-cli/2.1.316` | served (`GET /health`, the liveness route) |
| `anthropic-beta: advanced-tool-use-2025-11-20` | Claude Code 2.1.316 | accepted; betas are never rejected |
| `/v1/messages` `tools[].defer_loading` | Claude Code 2.1.316 | accepted and ignored on Messages: the tool stays in the prompt (Responses `tool_search` honors it, see API_SURFACE.md) |
| `/v1/responses` `input[].status` | Codex 0.166.0 (output items sent back with their `status`) | accepted and ignored on input items |
| `/v1/responses` custom tool `tools[].format` (`tools[].format.type` `grammar`, `tools[].format.syntax` `lark` / `regex`, `tools[].format.definition`) | Codex 0.166.0 (`apply_patch` as a freeform tool) | supported: the grammar constrains the tool input; calls come back as `custom_tool_call` items |
| headers `x-claude-code-session-id`, `x-app` | Claude Code 2.1.356 (captures of 2026-12-23, against a fake server) | ignored |
| header `x-claude-code-request-class` (`main` / `subagent`) | Claude Code changelog after 2.1.336; not in the captures | ignored |
| headers `originator`, `session-id`, `thread-id`, `x-client-request-id`, `x-codex-window-id`, `x-codex-turn-metadata` | Codex 0.180.0 | ignored |
| headers `x-codex-exclude`, `x-codex-exclude-stream-fields` | Codex 0.180.0 | ignored: the full response is sent |
| header `x-codex-beta-features: remote_compaction_v2` (input item `compaction_trigger`) | Codex 0.180.0 | supported: the turn answers with one `compaction` item. Codex asks for it only from a provider named `OpenAI` (also when pointed here with `openai_base_url`), an Azure one, or one with `capabilities.remote_compaction = "v2"`; any other custom provider compacts itself |
| `/v1/responses` tools: namespaces `goals`, `message_user`; functions `list_agent_models`, `view_image` | Codex 0.180.0 | accepted, as other namespace and function tools |
| `/v1/responses` `client_metadata.originator` (and the other sub-fields `session_id`, `thread_id`, `root_turn_id`, `turn_id`, `x-codex-window-id`, `x-codex-installation-id`, `x-codex-turn-metadata`) | Codex 0.180.0 (census 2026-12-27; the same values the `originator` / `session-id` / `thread-id` headers carry) | accepted and ignored: `client_metadata` is a free-form dict on the request model |

### Found by the latest-CLI run and the SDK-field inventory (2026-10-06)

The census CLIs were only a few releases behind (Claude Code 2.1.291 vs 2.1.285), so version drift explained little.
What the doc missed was never tested: a real server, the official field lists, and a stream validator.

| Symptom | Cause | Fix |
|---|---|---|
| Claude Code turn after an image `Read`: SSE `error` "cache breakpoint was removed or duplicated by rendered template" (the E2E `cc_image` failed on a real 9B) | an explicit `cache_control` marker that the chat template drops made the whole request fail; markers are hints | the request is served without explicit checkpoints, the log names the marker |
| `"temperature": null`, `"max_tokens": null`, `"stream": null` (LangChain, LiteLLM, Vercel AI SDK, Zed) answered 400 on all four generation routes | request models typed the field without `None` | explicit null means unset (`schemas/nulls.py`) |
| `top_k: -1` (LiteLLM, Cline) 400 | `ge=0` | negative `top_k` means disabled |
| Omitted `max_tokens` cut chat answers at 512 tokens, Responses at 2048 (reasoning models spent it all thinking); `YUNSHU_DEFAULT_MAX_TOKENS` existed but was never read | hard-coded field defaults | the default is now the model's output limit (`YUNSHU_DEFAULT_MAX_TOKENS` 0, or an operator cap); the context budget still clamps it; caps raised to 1,048,576 |
| chat `tool_choice: {"type": "allowed_tools"}` 400; Responses form silently degraded to a prompt-injected tool call | not modelled | folded into `tools` + mode on both routes |
| Responses `usage.input_tokens_details` lacked `cache_write_tokens`, which the current `openai` `Response` type requires | field added upstream | present (0; real writes are in `x_yunshu`) |

Known gaps (listed with reasons in `test_spec_field_inventory.py`): custom
tools with a grammar in chat (plain text input works), Responses `prompt` templates, messages with no `user` turn, Responses `input` omitted. Yunshu ends Responses streams
with `data: [DONE]` (the real API does not); every SDK and Codex stop on it, so the validator tolerates it.

## Verifying the claims: `scripts/dev/agentcompat`

Documents drift, so the claims above are re-earned by one command with one verdict
(`verdict.json` in a local, ignored per-date `agentcompat-<commit>` directory, exit 0 only on positive evidence):

| Stage | What it proves |
|---|---|
| `install` | installs the newest Claude Code / Codex / opencode under an isolated directory outside the repository (never global; `install_agents.sh` with `*_V=latest`) |
| `census` | the scripted sessions with those CLIs against the recording mock; diff against the pinned census (paths, query keys, headers, beta values, body fields, tool / block types); every new item must be named in this file |
| `m3` | two bounded (20 min) gpuq M3 serve jobs (`m3_serve.py`, Qwen3.5-9B-4bit, loopback only) behind an `ssh -L` forward. Job 1: the first and last request of every census session plus nine SDK-shaped synthetic requests (`synthetic_requests.py`) are replayed (status 2xx, SSE event order and fields, bodies validated by the official `anthropic` / `openai` models). Job 2: the scripted agent tasks run with the latest CLIs (edit, bash, MCP, image, /context). Each job is stopped over a loopback control port; a dropped tunnel kills the client and fails the run; a job that does not end cleanly fails it and means the laptop must be checked by a person (the lane quarantines itself, never clear that marker unseen) |

`python/` spec drift is covered by a unit test (`test_spec_field_inventory.py`): every parameter of the installed
`openai` / `anthropic` SDK request types is either a field of our request model or listed with a reason, so a new
SDK release that adds a field fails CI instead of being silently dropped. Run as an extra stage of `yunshu-verify m3sweep` with
`scripts/dev/agentcompat --stages m3`. Without a second machine, `AGENTCOMPAT_LOCAL=1` runs the two serve jobs on this Mac's gpuq lane.

## Feature matrix

Status: **works** (verified, evidence named), **partial**, **missing**, **n/a** (the agent never asks for it).
"E2E" = the real pinned agent against a real Yunshu (Qwen3.5-9B and Qwen3.8-27B-oQ4e-mtp, launch-helper
configuration, capture proxy); "SDK" = the official SDK against a real server; "unit" = `tests/unit` with fakes.
Last full rerun: current main plus the fixes listed under "Found and fixed by the last rerun".

| Feature | Claude Code | Codex | opencode | SDK users | Evidence |
|---|---|---|---|---|---|
| Streaming generation, tool calls | works | works | works | works | E2E edit / bash tasks in all three, unit |
| Mid-conversation system messages (per-turn notes) | works (text and image turns) | works (`developer` items) | n/a | works | unit; the image-turn case was broken, see below |
| Thinking / reasoning blocks in the native shape | works (`thinking` blocks, `adaptive` accepted) | works (`reasoning` items, `encrypted_content` round-trip) | works (`reasoning_content`) | works | unit, SDK |
| Effort control | works (`output_config.effort` -> template `reasoning_effort`) | works (`reasoning.effort` via catalog levels) | works (`reasoning_effort`) | works | unit, launch |
| Web search, server-side | works (WebSearch tool, fake SearXNG fact found) | works (`web_search`, fact found) | n/a (client tool) | works (Messages, Responses, streamed and not; a Responses request that also carries Codex custom / namespace tools runs the same loop) | E2E, SDK |
| Web fetch | client-side in the CLI | n/a | n/a | works (server-side, public page and SSRF-guarded loopback) | SDK |
| MCP | client-side, works (tiny MCP server, answer 42) | client-side, works (answer 42) | n/a | server-side connector works (Messages, Responses) | E2E, SDK |
| Images (tool result / input) | works after the fix (Read of a PNG, answer "red") | n/a in exec | n/a | works | E2E |
| Model discovery / picker | works (`/model` lists the served model, launch env) | works (catalog: `/model` lists it with its description) | n/a | works | TUI capture, census |
| Context window / auto-compact point | works (`/context` 262.1k window, 33k autocompact buffer) | works (catalog `context_window`) | works (`limit.context`) | works | E2E `/context`, launch |
| Cost display | shows `$0.0000` in `/cost` (real: nothing is billed); the per-turn `total_cost_usd` is Claude Code's own arithmetic for an unknown model and cannot be changed server-side | n/a | n/a | n/a | TUI capture |
| Rate-limit headers | n/a: no agent needs them for an API-key / custom provider; Yunshu has no quota, so it reports none (never invented) | n/a | n/a | n/a | census (no agent read them) |
| `count_tokens` | works | n/a | n/a | works | census replay |
| Usage fields | works (`input_tokens`, `cache_read_input_tokens`, `output_tokens`, thinking tokens) | works | works (`include_usage`) | works | E2E capture |
| Engine failure mid-request | works: an SSE `error` event with the engine's message (was an empty successful reply) | works: `response.failed` with the message | works: an error chunk | works | unit |
| Websocket transport | n/a | works (`generate:false` prewarm, `WS /v1/responses`) | n/a | n/a | E2E `cx_ws` |
| Live engine state in the agent UI (Yunshu extra) | works: `yunshu launch claude` installs `yunshu statusline` (prefill %, decode tok/s, last cache hit, ctx %) unless the user has their own status line | not available (Codex has no status-line hook that runs a command) | not available | `x_yunshu` fields, `: yunshu-progress` SSE comments | unit |
| Prefix-cache reuse on agent traffic | works: per-request `x_yunshu.cache` and `X-Yunshu-Cache-*` | works | works | works | APC audit (see PERF_TREND) |

### Found and fixed by the last rerun

| Symptom | Cause | Fix |
|---|---|---|
| Claude Code turn after `Read` of an image: empty reply in 20 ms | The vision path skipped the family message adapter, so Qwen's template raised "System message must be at the beginning" on Claude Code's per-turn system note; the failure was then reported as a normal empty `end_turn` | The vision path runs the adapter; a template / engine error after the stream started is now an `error` event on Messages, chat and Responses |
| `/status`, `/model` capture of Claude Code stopped at the welcome screen | With `CLAUDE_CONFIG_DIR` set, the interactive UI reads its onboarding state from inside that directory | The census harness writes it there; screens are rendered through a terminal emulator |

### Sampled speculative decoding

Sampled requests (temperature > 0, what every coding agent sends) draft through the MTP lane with position-keyed
Gumbel sampling (`keyed_sampling.py`). The first version produced stray multilingual tokens and repetition on the
27B agent scenarios. Root cause: the noise took 24 random bits, whose top bucket is `1 - 2^-25`; float32 rounds it
to 1.0, so `-log(-log(u))` is `+inf`. About 1.5% of positions had a token with infinite noise, which won even
when top-p / top-k had filtered it out (or was NaN against its `-inf` row): a random token from the 248K vocabulary.
Fixed with 23-bit noise and by masking filtered logits after adding the noise. Greedy requests never hit it.

Re-verified on Qwen3.8-27B-oQ4e-mtp: the lane is token-identical to keyed serial draws (the same lane with every
draft rejected) on 16 prompt / sampling / seed combinations (T 0.6 / 0.7 / 1.0, top-p, top-k, min-p), the draws
match softmax(filtered logits / T), none fall outside the filtered support, and `cc_image`, `cx_mcp`, `oc_bash`,
`oc_edit`, `cc_edit`, `cx_edit`, `cc_mcp` all pass with clean output.

### Known limits (not Yunshu defects)

- Claude Code's `/model` still lists its built-in "Fable" row, and the default row carries a `[1m]` label: both come from the
  client's own catalog. The window it works with is the real one (`/context`).
- The non-streaming Responses `web_search` SDK check is model-dependent: a small model sometimes answers without calling
  the tool (same inner request as the streamed one, which searched). The server-side loop is the same code for both.
- Qwen3.5-9B answers opencode's `oc_edit` / `oc_bash` tasks with a markdown code block instead of a tool call (tools offered,
  `tool_choice` auto, no tool-call markup in the response, `tool_markup_failed=0` on the server). The M3 stage records those
  cells as `MODEL-LIMITED` with that evidence (`agent_outcome.py`); the claim is void when the server logged unparsed tool markup.
- The compat lanes run the served model's `web_search` against a local SearXNG stub (`fake_searxng.stub_env`), never the internet.
- Codex `/status` needs a completed turn before it prints token usage; the capture only shows the header and `/model`.

## Server-side tools

Search works without keys: `auto` queries the keyless sources — Wikipedia plus the weather and news feeds,
and DuckDuckGo HTML once you opt in with `YUNSHU_WEB_DDG=1` — and every configured provider
(SearXNG, Brave, Tavily, Exa, Serper, Perplexity, Mojeek, Marginalia) in parallel, each under
`YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT`, with per-provider health backoff, and fuses the ranks (RRF).
Explicit providers stay explicit. `none` disables search; `YUNSHU_WEB_KEYLESS=0` disables the keyless providers.

**Queries leave the machine.** Model-generated query text can contain conversation context.
Wikipedia, the feeds and any configured provider see that query and your IP; origin pages see
fetch URLs. No conversation history or client authentication credentials are forwarded. Provider keys go only to their search APIs. `yunshu config` and
search tool output disclose this. DuckDuckGo HTML is best effort for personal local use, which is why it is
off by default: automated access has uncertain terms, may be blocked and has no SLA. With `YUNSHU_WEB_DDG=1`
admission is at most one DDG request
per second, with a five-minute cooldown after a block and no automatic retries. Prefer a configured
search API or your own SearXNG for dependable service. `GET /v1/models` advertises availability.

`YUNSHU_WEB_RESEARCH=1` opts into origin fetch/extraction and local ranking. It stays off pending
paired quality evaluation. The pipeline shares web_fetch's DNS pinning, redirect SSRF checks and
byte limits, honors robots for automated fetches, caps parallel work (4 global, 2 per origin), and
returns snippets for failed pages or unfinished work after a four-second overall deadline (three
seconds per page, six pages maximum). Cached extracted pages are in memory only (64 MiB LRU,
15-minute TTL (24 hours for a small official documentation host allowlist), conditional ETag/Last-Modified revalidation); no training store is created.
Trafilatura 2.1.0 is Apache-2.0 ([upstream package](https://pypi.org/project/trafilatura/2.1.0/)).
Hidden attributes, inline styles, simple local CSS hide rules and invisible control characters are removed; external CSS is not rendered. Suspected instruction text is retained and counted by `yunshu_web_research_instruction_pages_total`. Excerpts remain untrusted data; these
filters do not guarantee resistance to prompt injection. Citations use verbatim passage spans.

`YUNSHU_WEB_RESEARCH_MODEL` optionally names an **already-loaded** local embedding model;
BM25 ranks first and one RRF batch fuses dense ranks of the best 40 chunks across all ready pages. Up to three query-centered, exact-span excerpts fit within 1,200 characters per result. Automated cross-origin redirects conservatively fall back to snippets rather than bypass origin admission. It never loads a model or
falls back to the generation model. Unavailable dense ranking retains BM25. Use an Apache-2.0
Qwen3-Embedding-0.6B checkpoint; no embedding model is downloaded or bundled. Responses also
supports `open_page` and `find_in_page` actions over the guarded page cache, preserving the
[OpenAI action shapes](https://github.com/openai/openai-python/blob/main/src/openai/types/responses/response_function_web_search.py).
Anthropic retains its [web search blocks and citation fields](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool).

| Setting | Meaning |
|---|---|
| `YUNSHU_SEARXNG_URL` | a self-hosted SearXNG with the JSON format enabled (optional; built-in metasearch needs no SearXNG setup) |
| `YUNSHU_BRAVE_API_KEY`, `YUNSHU_TAVILY_API_KEY`, `YUNSHU_EXA_API_KEY`, `YUNSHU_SERPER_API_KEY`, `YUNSHU_PERPLEXITY_API_KEY` | hosted providers; `YUNSHU_WEB_SEARCH_PROVIDER` picks one (`auto` prefers SearXNG) |
| `YUNSHU_WEB_FETCH`, `YUNSHU_WEB_FETCH_ALLOW_PRIVATE`, `..._MAX_BYTES`, `..._TIMEOUT` | web_fetch needs no provider; private, loopback and link-local addresses are blocked (also after redirects and DNS), 2 MB and 20 s by default | Model input is parsed tolerantly (`uri`/`link`/`href` keys, a bare string, nested `input`, truncated JSON, a scheme-less host) and an unusable call returns an `invalid_tool_input` error that states the expected `{"url": "https://..."}`.
| `YUNSHU_MCP_CONNECTOR`, `YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE`, `..._TIMEOUT` | the MCP connector (streamable HTTP, legacy SSE) |
| `YUNSHU_SERVER_TOOL_MAX_ITERATIONS` | generate / run / continue rounds per request (8) |

See [CONFIGURATION.md](../../CONFIGURATION.md) for the full table.

## Launching an agent

`yunshu launch claude|codex|opencode` reads the model card from `/v1/models` and hands the agent what it
would otherwise guess wrong; `--dry-run` prints it.

| Agent | What is set |
|---|---|
| Claude Code | `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, every model alias -> the served model, `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (the real window; Claude Code compacts below it), `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY`, optional `CLAUDE_CODE_EFFORT_LEVEL` (`--effort`), and a `--settings` status line running `yunshu statusline` (live prefill progress, decode speed, last cache hit, context %; skipped when you have your own `statusLine`, off with `--no-statusline`). Environment and flags only: `~/.claude` is not written. |
| Codex | `-c` overrides on the command line (`model_provider`, `model_providers.yunshu.*`, `model_context_window`, `model_auto_compact_token_limit`, `web_search = "live"` when a provider is configured) and the catalog `~/.yunshu/launch/codex-models.json` (`model_catalog_json`: window, reasoning levels, modalities, a compact `base_instructions`). `~/.codex` is not written. |
| opencode | `OPENCODE_CONFIG_CONTENT` with `provider.yunshu` (`limit.context` / `limit.output`, `reasoning`, `tool_call`, `modalities`) and `--model`. `opencode.json` is not written. |

The batch runner maps Claude `cache_control` markers through conversion and the
actual chat template, including native tool definitions and message text. It
reports actual checkpoint writes and reads rather than estimating tokens from
system text. Repeated cold prefixes can wait on an admitted producer's planned
hybrid checkpoint. Waiters stay outside the generator until publication is
attempted, then use the ordinary APC lookup; cancellation or failure releases
waiters to cold fallback. Media salts stay part of identity and each request
keeps its own mutable KV, sampler and detokenizer.

System-first templates receive one leading instruction block. Anthropic top-level
`system` and system reminders are merged in their input order; OpenAI system and
developer messages are likewise hoisted. Reminders retain instruction priority.
Changing a reminder changes the leading prompt and can reduce prefix reuse. Renaming
a checkpoint does not disable this normalization for an otherwise unknown family.
