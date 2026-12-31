# Historical guide snapshot

Retained from `dca4e7974` during consolidation. This is a preservation record, not current configuration guidance. Read the [maintained guide](../../../frontend/docs/guides/prompt-caching.mdx).

# Prompt-caching APIs — the three vendor paradigms


> Console docs: the maintained, translated version of this page is `/docs/guides/prompt-caching` (source `frontend/docs/guides/prompt-caching.mdx`). This file stays as the repository-side reference read by tooling.
> The console's Docs section carries this guide in English, 繁體中文 and 简体中文 ([`frontend/docs/guides/prompt-caching.mdx`](../../../frontend/docs/guides/prompt-caching.mdx)); this file is its GitHub-facing counterpart.

There are three distinct ways the major API vendors expose prompt caching. Yunshu
implements the first two over the serving path's prefix cache: mlx-vlm APC on the
batch runner, the same APC on text-only models — see [KV_CACHE_MATRIX](../../guides/KV_CACHE_MATRIX.md).

| paradigm | vendor | client surface | who decides what's cached |
|---|---|---|---|
| **Automatic / implicit** | OpenAI | none — just resend the prefix | the server (prefix match) |
| **Explicit hints (breakpoints)** | Anthropic | `cache_control: {type: ephemeral}` | client marks, server caches |
| **Explicit named objects** | Google Gemini | not offered | client creates + references |

Both offered paradigms read the active engine's automatic prefix cache; the hints and
usage accounting are handled by the gateway. VLM APC stores exact hybrid checkpoints;
main adds optional WARM and lower storage tiers without another client API.

---

## 1. OpenAI — automatic implicit caching

No API surface. Resend the same prefix and the server reuses its KV. Reported in
the response:

```json
"usage": { "prompt_tokens": 3273,
           "prompt_tokens_details": { "cached_tokens": 3264 } }
```

- Handler: `routers/chat.py` (`usage.prompt_tokens_details.cached_tokens`),
  streaming via `streaming.py::format_openai_usage_chunk`, Responses API via
  `wire/responses_dialect.py` (`input_tokens_details.cached_tokens`).
- `prompt_cache_key` is accepted on chat completions and Responses and forwarded with the request, but the engine never
  reads it (it is listed as a non-generation field): the prefix match needs no routing key. `prompt_cache_retention` is passed as the TTL of the breakpoint plan on the batch runner (the retention tiers of the
  hosted API, such as 24-hour residency, are not emulated).
- OpenAI text content blocks can carry `prompt_cache_breakpoint: {"mode": "explicit"}`: the same breakpoint
  machinery as Anthropic `cache_control` (below).
- Source: the engine result's `cached_tokens` (the active prefix-cache hit).
- **Verified live:** call 1 `cached=0`, call 2 (same prefix) `cached=3264/3273`.

- `cache_salt` (vLLM's field; Chat Completions, Completions, Responses, Messages) separates the cache: requests with
  different salts share no entry. Without it, any request can reuse a prefix any other request sent. A request
  that continues with `previous_response_id` must send the salt again. The Ollama and Gemini APIs, Realtime and
  `/v1/omni/speech/stream` have no such field; Realtime and omni speech keep prefixes in a cache.

## 2. Anthropic — explicit breakpoint hints

The client marks cache breakpoints with `cache_control` on a system/message block:

```json
"system": [{"type":"text","text":"<long doc>","cache_control":{"type":"ephemeral"}}]
```

Response usage splits the prompt into written-vs-read:

```json
"usage": { "input_tokens": 1,
           "cache_creation_input_tokens": <written this turn>,
           "cache_read_input_tokens": <served from cache> }
```

- Handler: `routers/anthropic.py` calls `yunshu_engine/prompt_caching.py` — `mark_anthropic()` reads the markers (system text blocks, tool
  definitions, message text, text documents and tool-result text; a top-level `cache_control` moves to the last eligible
  block; at most four writes; `ttl` `5m` or `1h`), and `rendered_boundaries()` resolves them against the fully rendered chat
  template into token positions for the engine (text-only models and the batch runner both use APC checkpoint positions).
  `wire/anthropic_dialect.py::anthropic_cache_usage()` builds `cache_creation_input_tokens` /
  `cache_read_input_tokens` from the engine's `cached_tokens`. There is no character-offset path.
- **Verified live:** `cache_read_input_tokens` populated on a repeat with the same
  `cache_control` block.

## 3. Google Gemini — explicit named context cache (removed)

Yunshu no longer offers the `/v1/cachedContents` handle API or the `cached_content` request
field. The automatic prefix cache (section 1) and Anthropic `cache_control` (section 2)
cover the same reuse without a separate write/read protocol.

## Design note — why one cache per serving path, two offered surfaces

The actual reuse uses automatic prefix matching in the active engine's cache. The vendor "paradigms" are just different **control surfaces +
accounting** over it:
- OpenAI = no control surface (resend prefix).
- Anthropic = hint where the durable breakpoints are (so they survive eviction
  preferentially).

So adding a new vendor's caching API is a thin gateway layer, not new engine work.
