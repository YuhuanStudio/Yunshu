# Historical guide snapshot

Retained from `dca4e7974` during consolidation. This is a preservation record, not current configuration guidance. Read the [maintained guide](../../../frontend/docs/api/extensions.mdx).

# API extensions


> Console docs: the maintained, translated version of this page is `/docs/api/extensions` (source `frontend/docs/api/extensions.mdx`). This file stays as the repository-side reference read by tooling.
This page lists what Yunshu adds on top of the OpenAI, Anthropic and Ollama APIs, and why.
Every extension is additive and namespaced, so the official SDKs keep working unchanged.

- JSON: a top-level `x_yunshu` object (responses) or `error.x_yunshu` (errors). The OpenAI SDKs keep
  unknown fields in `model_extra`; the Anthropic and Ollama SDKs ignore them.
- SSE: comment lines (`: yunshu-progress {...}`). Every SSE parser skips comment lines, and the
  chat stream already sends `: keep-alive` comments the same way.
- Headers: `X-Request-Id` and `X-Yunshu-*`.

The Gemini API under `/v1beta` ([GEMINI_OLLAMA.md](../../guides/GEMINI_OLLAMA.md#gemini-api)) has its own error shape and its routes add no `x_yunshu` body field; this page describes the OpenAI, Anthropic and Ollama routes.

The route and field list is in [API_SURFACE.md](../../guides/API_SURFACE.md#yunshu-extensions).
The extensions are tested with a fake engine in `tests/unit/test_api_extensions.py`, and against a real server with the OpenAI, Anthropic and Ollama SDKs in `scripts/realmodel/smoke_api_extensions.py`.

## Discovering extensions

`GET /version` identifies `service: "yunshu"` and returns a `features` object with `schema_version: 1`.
Clients can use its `requests`, `leases` and `event_stream` paths instead of guessing from a model name.
`progress.sse_comments` and `progress.interval_s` follow the current progress setting; `server_tools.web_search`
and `server_tools.code_execution` report whether those tools are enabled in configuration. Model support,
installed dependencies and the caller's permissions still determine whether a particular operation succeeds.
Leases require an admin; requests and events retain their usual permissions and caller visibility.

HTTP responses passing through the gateway extension middleware carry `X-Yunshu-Server: yunshu`, including
compatibility routes such as `/api/version` and model lists. Browser CORS responses expose this header and
`X-Yunshu-Ignored-Fields`. The latter names accepted fields with no effect: for example, a caller without
admin permission can generate with `keep_alive`, but receives `keep_alive` in that header because the
server's own residency policy applies. Tracked generation responses also include it in
`x_yunshu.ignored_fields`, alongside any fields ignored by the protocol adapter. A single-model server,
which never unloads its model on an idle timer, reports `keep_alive` as ignored too.

## What other servers expose, and what Yunshu took

| Server | What it exposes | Taken | Left out, and why |
|---|---|---|---|
| Ollama | Per-response `total_duration`, `load_duration`, `prompt_eval_count/duration`, `eval_count/duration`; `keep_alive` on requests; `/api/ps` with `expires_at` | Same measurements (as `x_yunshu.timings`, in ms rather than ns); `keep_alive` with Ollama's grammar (`"5m"`, `300`, `-1`, `0`) on chat and completions; `expires_in_s` per model in the status endpoint | Nanosecond fields: the Ollama layer (`/api/*`) keeps its own timings. Ollama's default of unloading after 5 minutes: a single-node engine that is slow to load should keep its model unless told otherwise (`YUNSHU_MODEL_TTL_SECONDS`). |
| llama.cpp `llama-server` | `timings` object (`prompt_n`, `prompt_ms`, `prompt_per_second`, `predicted_*`, `cache_n`) in every response; `return_progress` sends `prompt_progress` (total / cache / processed / time_ms) while prefilling; `/props`, `/slots` (per-slot state), `/health` | `timings` with the same key names inside `x_yunshu` (tools that read them find them); prefill progress with total / processed / cached, plus %, tokens/s and ETA; `/v1/requests` is the analogue of `/slots` | Progress as a JSON `data:` chunk (`return_progress`): a strict OpenAI client would parse it as a chat chunk with no `choices`. We send an SSE comment instead. `n_probs` is not exposed here. `/props` now provides minimal loaded-model properties; `/v1/models` and `/api/show` carry the model contract. |
| vLLM | `/metrics` (Prometheus), `/health`, `X-Request-Id` support (`--enable-request-id-headers`), `/tokenize`, `/detokenize`, abort-on-disconnect | Request ids on by default; `/metrics`, `/tokenize` already exist; disconnect aborts already exist | Continuous-batching scheduler stats (waiting / running per step): not a goal of a single-node engine. |
| LM Studio | `stats` block per response (`tokens_per_second`, `time_to_first_token`, `generation_time`, `stop_reason`); `/api/v0/*` REST with model state | The same numbers in `x_yunshu` (`ttft_ms`, `decode_tps`, ...) | Its `stats` block on the standard routes: ours are additive fields that existing clients ignore. the LM Studio namespace itself is served (see API_SURFACE.md). |
| OpenRouter | `GET /generation?id=` (cost, tokens, latency by generation id); provider error metadata (`error.metadata.provider_name`, raw upstream error); `X-Request-Id`-style ids | `GET /v1/requests/{id}` by the id the client chose; `error.x_yunshu` next to the OpenAI error object, with the id and the fix | Cost accounting and a persistent generation log: no billing on a local engine. |

## What was built

### Request ids

Every request gets an id: the client's `X-Request-Id` when it is 1-128 characters of
`[A-Za-z0-9._:-]`, else a generated `req_...`. It is echoed on every response, 4xx / 5xx included,
appears in the server log line, in `error.x_yunshu.request_id` and in `x_yunshu.request_id`. One id
does everything:

```
curl -H 'X-Request-Id: job-7' .../v1/chat/completions ...        # start
curl .../v1/requests/job-7                                        # where is it?
curl -X PATCH .../v1/requests/job-7 -H 'Content-Type: application/json' \
     -d '{"class": "background"}'                                 # it can wait; "interactive": wanted now again
curl -X DELETE .../v1/requests/job-7                              # cancel (POST /v1/cancel {"request_id":"job-7"} works too)
```

A cancel that arrives before the request reached the engine (tokenizing, decoding an image) is
remembered and applied the moment the generation registers.

### Prefill progress (the 131K-token wait)

A long prompt sends nothing for minutes. While a streaming chat / completions request is queued or
prefilling, the server writes an SSE comment every `YUNSHU_PROGRESS_INTERVAL_S` (default 2 s; 0 turns
it off) and stops at the first token. The comment doubles as the proxy keep-alive.

```
: yunshu-progress {"request_id":"smoke-long-1","elapsed_s":8.12,"phase":"prefill","prompt_tokens":93268,"cached_tokens":0,"processed_tokens":92160,"percent":98.8,"tokens_per_second":8125.3,"eta_s":0.1}
: yunshu-progress {"request_id":"job-8","elapsed_s":3.0,"phase":"queued","queue_position":1,"queue_est_wait_ms":41200.0}
```

`percent` counts only tokens that are actually computed: a prefix-cache hit is reported as
`cached_tokens` and is not part of the denominator. Progress comes from the engine's own prefill loop
(one step per 2048 tokens on the batch path, one span per round on the round driver), not from a
timer. Measured: 93K-token prompt on Qwen3.5-0.8B, 32 comments over 8 s; 11.6K tokens on the 27B,
48 comments.

Non-streaming requests cannot be interrupted midway (the status code and headers are already fixed
when the first byte goes out, so padding the body with whitespace would turn a later error into a
200), so they poll `GET /v1/requests/{id}` with the id they sent. Prefer `stream: true` for long
prompts.

### Overload, deadlines and cancel

Nothing interactive waits without bound. A generation request (chat, completions, messages, responses) that
arrives while `YUNSHU_QUEUE_LIMIT` (default 64) requests of its class are in flight gets `429` at once, with
`Retry-After` (the queue's estimated wait, 1-60 s) and `error.x_yunshu` = `{reason: "queue_full",
queue_depth, queue_limit, retry_after_s}`; while MLX memory is above `YUNSHU_MEMORY_PRESSURE_REJECT`
(default 0.95 of the Metal working set) *and other requests are running* it gets `503`
(`memory_pressure`). (That pressure ratio never refuses on an idle server. Admission does: a request the host cannot hold there waits 5 s and gets `503` `memory_busy`.) Image, speech and embedding requests (not generation) that wait 120 s behind running work get `503` `memory_busy` with `Retry-After: 5` and `error.x_yunshu` `{reason: "memory_busy", retry_after_s}`. Each dialect
gets its own error type (`rate_limit_error` / `overloaded_error` on Messages; `rate_limit_error` /
`server_error` with `code` on the OpenAI routes), and the OpenAI / Anthropic SDKs already retry both
statuses and honour `Retry-After`.

`X-Yunshu-Deadline-Ms: N` is the wall time the client will wait, counted from arrival (the queue
included). OpenAI has no such field and a body field would be rejected by strict clients, so it is a
header next to `X-Request-Id`. Past the deadline the generation is cancelled and the client gets
`504` `deadline_exceeded` (Messages: `timeout_error`); once a stream has started, exactly one
terminal error event (`data: {"error": ...}` + `[DONE]`, `event: error`) ends it. The existing
`timeout` field is different: it ends *generation* with a partial answer (`finish_reason: "length"`,
`stop_reason: "max_tokens"`, `status: "incomplete"`).

`X-Yunshu-Class: background` marks a request that runs only while no interactive request is served
([Request classes](../../guides/REQUEST_CLASSES.md)). It can only lower a request; an unknown value is a `400`.
`x_yunshu.class` reports the class.

`X-Yunshu-Cache-Store: off` (any case) is for one-shot callers (summaries, titles, classifiers) whose
prompt is never resent: the request still reuses any cached prefix, but nothing of it is kept once it
has ended: no prefix checkpoint (HOT/WARM/SSD), no stored prompt end, no rendered or tokenized prompt, no
encoded image or audio, no reply, tool call or tool result in memory, no fetched page or search. What earlier
requests left stays as it was, so it cannot evict the prefixes multi-turn
chats reuse. Any other value, or no header, stores as usual. It is a header for the same reason as the
deadline, and it works on `/v1/chat/completions`, `/v1/completions`, `/v1/messages` and
`/v1/responses`, streaming or not. Prefill splits are unchanged, so the answer equals what a storing
request would produce. Two identical prompts in flight together share the opt-out. A reply whose client
disconnects is not held for a retry. A Responses request without `store` in its body is not stored and
answers `store: false`. Not covered: what the request names itself (`store: true`, `background: true`, a
conversation, uploaded files and their extracted text), logs, and compiled output grammars, which hold the
schema. (omlx c4bb311e.)

An answer cut short by `DELETE /v1/requests/{id}`, `POST /v1/cancel` or a deadline carries
`x_yunshu.cancelled: true` (and `X-Yunshu-Cancelled: true` when not streaming); a queued request is
cancelled the same way and never reaches the engine.

### Context policy and token budget

`x_yunshu.context_policy` appears when the prompt was shortened to fit: `policy` (the strategy, or
`truncation_auto` for the Responses API's own option), `tokens_before` / `tokens_after` /
`tokens_removed`, `messages_before` / `messages_after` / `messages_removed`, `removed_roles` (user
turns are counted under `user`), `budget_tokens` and `cannot_fit`. Non-streaming responses also carry
`X-Yunshu-Context-Policy: truncate_oldest; removed=3 messages (2 user turns); tokens=9000->4000`;
streams report it in the usage chunk (the headers are sent before the prompt is shortened). The
latest user turn and the system messages are never removed: when they alone do not fit, the request
is a `400` `context_length_exceeded`, not a silent cut.

`x_yunshu.budget` appears when the prompt fits but leaves less room than `max_tokens` asks for:
the prompt, the thinking and the answer share one window, so `max_tokens` is clamped to what is
left (`max_tokens_requested` vs `max_tokens_granted`) and `thinking_budget` (a part of those tokens)
to what was granted. A prompt that leaves no room at all is a `400`. Only a window the model itself
reports counts; the tokenizer's `model_max_length` never shrinks a request.

### Per-response stats

`x_yunshu` is in the JSON body of non-streaming chat / completions, in the streaming usage chunk
(`stream_options.include_usage`), and, when the client did not ask for usage, in a trailing
`: yunshu-stats {...}` comment before `[DONE]`. On the Anthropic Messages and OpenAI Responses
routes the same object sits inside `usage` (the `message` body and the `message_delta` event;
the Response body and the terminal `response.completed` / `.incomplete` event), where the SDK
models keep unknown fields (`usage.model_extra["x_yunshu"]`); the Ollama layer maps it onto Ollama's
own nanosecond fields (below). Real response, Qwen3.8-27B (MTP):

```json
"x_yunshu": {
  "request_id": "smoke-nonstream-1",
  "queue_wait_ms": 0.4, "ttft_ms": 309.5,
  "prompt_tokens": 58, "cached_tokens": 0, "prefill_ms": 287.5, "prefill_tps": 201.7,
  "completion_tokens": 24, "decode_ms": 541.3, "decode_tps": 42.5, "total_ms": 857.3,
  "speculative": {"mode": "mtp", "drafted": 20, "accepted": 15, "acceptance_rate": 0.75},
  "timings": {"cache_n": 0, "prompt_n": 58, "prompt_ms": 287.5, "prompt_per_second": 201.7,
              "predicted_n": 24, "predicted_ms": 541.3, "predicted_per_second": 42.5}
}
```

| Field | Meaning |
|---|---|
| `queue_wait_ms` | Time between reaching the engine and the start of its prefill. |
| `gateway_ms` | Time before the request reached the engine: checks, chat template, loading the model, a pause. `gateway_ms` + `queue_wait_ms` + `prefill_ms` make up `ttft_ms`. |
| `wait_ms` | Part of `prefill_ms`: other requests had their turn. |
| `restore_ms` | Part of `queue_wait_ms`: taking the cached prefix from memory or the SSD. |
| `paused_ms` | Part of `gateway_ms`: the request waited until a pause of the server ended. |
| `ttft_ms` | Request arrival to first generated token (what the client sees). |
| `prefill_tokens` | Uncached prompt tokens (prompt minus `cached_tokens`) this request prefilled. |
| `prefill_tps` | `prefill_tokens` / prefill time. For a mostly cached turn the prefill time is the cache restore and scheduling, so this per-request number is small and is not a prefill speed; aggregates use `cold_prefill_tps` (below). |
| `decode_tokens` | Tokens decoded by this request, excluding the first (and any replayed after an adopted orphan). |
| `decode_tps` | `decode_tokens` / time between first and last token. |
| `cached_tokens` | Prompt tokens served from the prefix cache. |
| `speculative` | `mode` (the drafter kind: `mtp` / `dflash`, or an n-gram / draft-LM row's own name) when a drafter served the request. `drafted` / `accepted` / `acceptance_rate` count the draft tokens of this request: the round driver counts them per row, the single-row lane (`mtp_lane`, the MTP / DFlash tree rounds, upstream's loops) bumps the drafter's lifetime counters and the runner takes the per-request difference. `null` when nothing was drafted. Also `block_size` (the drafter's block, DFlash) when it has one, `rounds`, and `copy` (`rounds`, `tokens`: verify rounds that checked a prompt-copy draft and the tokens they committed) when copy drafts ran. |
| `reasons.spec` | Why this request did or did not draft: `drafting` (a round drafted tokens), `depth_zero` (eligible and rounds ran, but the depth allocator chose no drafts), `no_rounds` (no verify round ran), `request_ineligible` (the caller turned drafting off, or the request uses a processor, XTC sampling or a guide that cannot draft) or `no_drafter` (no drafter loaded for this model). `reasons.cache` and `reasons.queue` are the same idea for the prefix cache and the queue. |
| `turn_stages_ms` | Wall time in ms of each host stage between admission and the first token, keyed by stage name (`standing`, `vocab`, `add`, `lookup`, `plan`, `boundaries`, `hash`, ...; the set is whatever the engine measured, so read keys generically), plus `wait_first` (end of `add` to the first token: the tail prefill and first sampling), `emit`, `other` and `total`. Nested stages are inside their parent (`lookup`, `plan` inside `add`). The same numbers as the `turn stages:` log line. `null` for requests that never produced a token or run on a path without a record. |
| `itl_ms` | This request's inter-token gaps as the engine hands tokens out: `max` (exact), `p95` (from a fixed histogram: the upper edge of its bucket, at most 25% above the true value, never above `max`) and `n` (gaps counted). Tokens of one speculative verify round arrive together, so the gaps inside a round are about 0 and the p95 describes round-to-round gaps on a drafting row. Counted in constant space per request. `null` for fewer than two tokens. |

Fields are `null` when a path cannot measure them. Text-only mlx-lm models on the round driver fill the same
engine-side clocks as the batch runner (queue wait, prefill progress from `generate_step`'s callback,
TTFT, prefill and decode tokens per second).
Non-streaming responses also carry `X-Yunshu-Queue-Wait-Ms`, `-TTFT-Ms`, `-Prefill-Tps`,
`-Decode-Tps`, `-Cached-Tokens`, `-Total-Ms`, `-Spec`, `-Spec-Acceptance`, for clients that log
headers and never parse bodies.

### Queue visibility

Generation responses carry `X-Yunshu-Queue-Position` (requests that arrived earlier and are still in
flight; 0 = served at once) and `X-Yunshu-Queue-Est-Wait-Ms`. The estimate is a lower bound: the
prefill still owed by the requests ahead, from their measured prefill speed; it does not guess how
long they will decode. `GET /v1/requests` and the `queued` / `prefill` / `decode` counters in the
status endpoint show the same live. `waiting` counts the requests that can wait and stand
still for others now ([Request classes](../../guides/REQUEST_CLASSES.md)): they are part of `active`, not of the three, and have no speed.

### Status endpoint

`GET /v1/yunshu/status` (same access rule as inference: open on a default local server, token when
`YUNSHU_AUTH_TOKEN` is set). `/health`, `/health/live` and `/health/ready` keep their semantics and
stay minimal: they are public, and orchestrators key off their status codes.

`models[].memory_taken` is set when a load or a request took memory while that model was idle, so macOS may have moved a part of it to the SSD and its next first token is slower: `at` (Unix time), `by`, `bytes_at_most`. It stays until a minute after the model was used again; the server log has the same in one line.

`models[].expected_back_s` is set while an agent runs the tools its last reply asked for (tools the server ran itself, such as web search, do not count): the seconds (from 600 down) in which its next turn is expected. Until then this idle model is unloaded after the other idle ones, and a background load waits instead of taking its place, so a batch on another model waits as long as an agent keeps coming back. A request of yours that needs the memory still gets it. An idle time you set yourself (`keep_alive`, `YUNSHU_MODEL_TTL_SECONDS`) counts as before.

`models[].waits_for` says what a load of that model waits for now: memory, a model slot, or another model that is being loaded. The log says it when the wait begins and every 30 s. A load that gives up for lack of memory answers `503` with the reason and `Retry-After`.

```json
{"object":"yunshu.status","version":"0.1.5","state":"running","uptime_s":17.3,
 "models":[{"id":"Qwen3.8-27B-oQ4e-mtp","kind": "vlm","loaded":true,"pinned":true}],
 "memory":{"active_gb":16.2,"active_bytes":17394617344,"cache_gb":0.28,"cache_bytes":300000000,"peak_gb":16.9,"peak_bytes":18100000000,"total_gb":128.0,"total_bytes":137438953472,"pressure":0.127},
 "requests":{"active":1,"queued":0,"prefill":0,"decode":1,"items":[{"request_id":"job-7","phase":"decode","completion_tokens":112}]},
 "throughput":{"window_s":60,"requests":3,"prompt_tokens":11765,"completion_tokens":64,
               "live_decode_tps":41.8,"cold_prefill_tps":502.9,"window_decode_tps":51.7}}
```

`cold_prefill_tps` and `window_decode_tps` are token-weighted over the finished text requests of the last window: the
sum of tokens over the sum of seconds, never a mean of per-request rates. `cold_prefill_tps` counts only requests with
a real prefill (at least 512 uncached tokens, and at least as many uncached as restored from the prefix cache); a turn
that prefilled a few hundred tokens after a restore is excluded, because its prefill time is mostly restore (see
`ttft_ms` for the warm cost). Each model's `activity` rates (`prefill_tps`, `decode_tps`) use the same rule.

With the admin scope the reply also has `optimizations` (how often each faster path ran) and `fallbacks` (how often
a step down to a slower one happened, by kind); a key without it sees both empty.

Each loaded model row carries `paths`: the fast paths installed on *that* model, so an operator can read which kernel
stack a model runs without guessing from its name. `installed` is a list of `{path, what}` — the internal kernel name
(`nax_prefill`, `split_prefill`, `invariant`, …) beside one line of user words — and `block` is the MTP block size when
speculative decoding is on. This is the inventory of what the model *can* run, fixed at load; how often each path
actually ran is the process-wide `optimizations` above, and a step down to a slower one is in `fallbacks` (both admin
only). The inventory is configuration, not machine state, so a key without the admin scope sees it too: the `models`
rows are identical for every key. `paths` is null for a model that installed no kernels of its own.

### What a loaded model says about itself

A loaded model's row in `GET /v1/models` carries `yunshu.stats`: the engine's own numbers for that model, an additive
object whose keys belong to its modality (text engines report scheduler and prefix-cache counters, picture engines their
step count and weight precision). It is the engine's view, not a promise of a stable schema — read a key by name and
treat a missing one as unknown.

For a picture model, `stats.quantize` is **what the weights run at**, read off the modules, not what the request asked
(`YUNSHU_IMAGE_QUANTIZE`, or `quantize` in the checkpoint's own `model_settings.json`): one number when every part is that
width, each part by name otherwise. `stats.quantize_asked` appears beside it only when the request differs, so a request
that reached nothing is visible instead of hidden behind one wrong number:

```json
{"object":"model","id":"Qwen-Image-2.1-Edit","yunshu":{"kind":"image","loaded":true,"size_gb":19.4,
 "stats":{"model":"Qwen-Image-2.1-Edit","family":"qwen-image-2.1",
          "quantize":{"text_encoder":16,"transformer":16,"vae":8},"quantize_asked":8}}}
```

That checkpoint asked for 8 and runs an 8-bit VAE beside a full-precision transformer: mflux keeps what each file carries,
so the request did not reach those parts. `quantize` is `null` before a load, and when there are no leaves to read and the
library reports no level either — nothing is claimed that was not measured. The shape of every case, including the mixed
ones, is the golden in `tests/fixtures/image_quantize_stats_golden.json`. The same numbers are one line in the server log
at load, and a warning there when a part did not get the width it was asked for.

### Whose request a logged row was

`GET /v1/yunshu/requests/history` (metadata-only pages over the opt-in serve log) gives every row an
`internal` boolean. `true` marks a request of the server's own — a warm-up generation at boot, or a probe
that sent `X-Yunshu-Internal: 1` from a direct loopback peer — instead of one a client sent. The row is
listed like any other, so nothing is hidden; a figure computed from these rows (a latency median, a cache
hit rate, a usage total) should leave the `internal` ones out, because a probe is a short row with no
reply for anybody to wait for. A client's own requests, background ones included, are always `false`:
they have their class. The same mark keeps a probe out of `yunshu_requests_finished_total`, the KV hit /
miss counters and the totals behind the console, so `POST /v1/embeddings` during a boot warm-up does not
move them.

### keep_alive and warmup

`keep_alive` on `/v1/chat/completions` and `/v1/completions` (and on the warmup call) follows Ollama:
seconds or a duration string, negative = keep loaded, `0` = free the model once idle. It applies in
multi-model mode (`--models-dir`), where a sweeper (every 5 s, or the memory enforcer when a memory
limit is set) unloads a model idle past its keep-alive, or past `YUNSHU_MODEL_TTL_SECONDS` when the
request set none. A model with active requests is never unloaded. A single-model server never frees
its model, so `keep_alive` is accepted and has nothing to do there. The Ollama layer (`/api/*`)
forwards its `keep_alive` and the request's `X-Request-Id` (generated when absent, echoed on the
response) to the OpenAI route, so cancel-by-id and `GET /v1/requests/{id}` work for Ollama clients.
Its final message carries Ollama's own fields in nanoseconds from the engine stats:
`total_duration`, `load_duration` (0: the model is resident), `prompt_eval_count` /
`prompt_eval_duration` (prefill), `eval_count` / `eval_duration` (decode).

`POST /v1/yunshu/warmup {"model": ..., "prompt": "<your system prompt>", "keep_alive": "30m"}` loads
the model if needed (`load_ms`), runs a one-token generation through the normal path (kernel compile,
allocator warm-up, `warmup_ms`) and leaves `prompt` / `messages` in the prefix cache, so the first
real request is a warm one. The reply includes that generation's `x_yunshu`.

`POST /v1/yunshu/maintenance {"paused": true, "reason": "benchmark", "drain_timeout_s": 120, "retry_after_s": 60}`
pauses serving without stopping the server, for a benchmark or anything else that needs the machine's memory and GPU.
Requests already running finish (forced after `drain_timeout_s`), then every model is unloaded and its memory goes back
to the machine. Until `{"paused": false}`, inference routes answer `503` with `Retry-After` and the error code
`serving_paused` (Anthropic routes: `overloaded_error`) (the header never exceeds 60; `error.x_yunshu.retry_after_s` on OpenAI routes keeps the estimate), model loads are refused the same way, `/health` reports
`"serving": "paused"` and `/health/ready` is `503`; `/v1/models`, `/metrics` and the console keep working. Resuming
reloads the models that were loaded when the pause began. A pause ends by itself after `max_s` seconds (default 4 h,
at most 24 h) and reloads them, so a caller that dies does not leave serving off; post `"paused": true` again to renew
it, and pass a longer `max_s` for a long job. A server started by `yunshu serve` keeps the pause in
`~/.yunshu/maintenance-<port or socket>.json`, so a restart comes back paused until it expires or `"paused": false` is
posted. With `wait_s` (up to 600) a request that arrives is held instead of refused, and answered as soon as the pause ends;
`paused.waiting` in the state counts the held ones, so whoever paused can give the machine back at the first one. `GET /v1/yunshu/maintenance` shows the pause in force. Like
model load and unload, it needs the operator's access (a token, or the console on this machine).
Batches wait out a pause (and any other `503` / `529` with `Retry-After`): no line is started while serving is paused,
the batch stays `in_progress`, and it can still be cancelled or expire. Outside a pause, a line that still gets `503` /
`529` after 15 minutes is recorded as failed. An OpenAI batch whose result
files cannot be stored (file store full, result over the file limit, disk full) stays `finalizing` with the reason in
`errors` and is retried; cancelling it gives the results up.
Batches and their results are kept for ever unless `YUNSHU_FILES_TTL_DAYS` is set: then a finished batch (Message
Batches included, whose results exist nowhere else) is deleted with its results that many days after it ended.

### Errors that say what to do

OpenAI-format errors (including middleware ones: auth, rate limit, body size) get the fix in two
places: appended to `error.message`, the only field many SDKs print, and structured in
`error.x_yunshu`:

```json
{"error":{"message":"body.max_tokens: Input should be greater than or equal to 1 (hint: the request body does not match the API schema; docs/guides/API_SURFACE.md lists every accepted field)",
          "type":"invalid_request_error","param":"max_tokens","code":"validation_error",
          "x_yunshu":{"hint":"the request body does not match the API schema; ...","request_id":"smoke-err-1"}}}
```

Hints exist for: context too long, out of memory, 401 (which key), unknown model (`/v1/models`,
`yunshu pull`), 413, 429 (`Retry-After`, `YUNSHU_RATE_LIMIT_RPM`), 503 loading / shutting down,
validation, and 500 (`yunshu doctor`, the request id). Anthropic-format errors are left exactly as
the Anthropic spec has them.

### Server-side tools

`x_yunshu.server_tools` on a Messages message (`message_delta` when streaming, top level otherwise) and on a
Responses object (`response.completed` / the JSON body) reports what the server-side loop did; the SDKs ignore it.

| Field | Meaning |
|---|---|
| `rounds` | Generate / run tool / continue rounds the request took. |
| `round_usage[]` | Per round: `input_tokens` (prefilled), `cache_read_input_tokens` / `cached_tokens` (served from the prefix cache), `output_tokens`. A continuation reads the shared prefix from the cache and prefills only the new turn. |
| `input_tokens`, `cached_tokens`, `output_tokens` | Responses, Chat and Gemini (which run the same loop): the sums over all rounds. The reply's own usage reports the last round's input (the context now held, which clients such as Codex compact on) and all generated output; an API key is charged for every round. Messages `usage` stays cumulative, as Anthropic defines it. |
| `tools[]` | Per call: `tool`, `kind` (`web_search` / `web_fetch` / `mcp`), `ok`, `error_code`, `ms`, `query`, `provider`, and `hint` when the tool is not configured (for web search: how to set a provider up). |

While such a stream waits (queue, prefill, a running tool) it keeps sending events (`response.in_progress` on
Responses, `ping` on Messages while a tool runs), since some clients ignore SSE comments in their idle timers.

On a later turn the model reads each hosted result exactly as it did the first time, also when the client sends the
call back without it (Responses with `store: false`, matched by item id) or as result blocks (Messages).
The texts are held in memory per API key; after a restart they are rebuilt from what the client sends.

`GET /v1/models` items carry `yunshu.server_tools` (`web_search.available` / `provider` / `setup`, `web_fetch`,
`mcp_connector`) so a client or `yunshu launch` knows what the server can run before it sends a request.

`generate: false` on `POST /v1/responses` (and on the WebSocket's `response.create`) is a prewarm: the prompt is
prefilled into the prefix cache, the response has no output and `x_yunshu.prewarm: true`.

### Extra samplers

`typical_p`, `mirostat`, `dry_*` are top-level request fields on chat, completions, Responses and Messages (the SDKs ignore
them), named as llama.cpp's server names them. Unset or null means off; a request that sends none of them gets the same tokens
as before. The arithmetic is `yunshu_engine/sampler_math.py` (numpy, the reference the tests compare against).

| Field | Meaning |
|---|---|
| `typical_p` (0, 1] | Locally typical sampling: keep the tokens whose surprise is closest to the distribution's entropy, closest first, until the mass kept before a token exceeds `typical_p`; the closest token always stays. Applied after top-k and before top-p / min-p (llama.cpp's chain; the entropy is taken over the top-k set). A pure filter of the row, so it keeps the position-keyed sampler (seeded draws stay path-independent) and a speculating row keeps drafting. |
| `mirostat` 0 \| 2, `mirostat_tau` (5.0), `mirostat_eta` (0.1) | Mirostat v2 (llama.cpp's form): tokens whose surprise `-log2 p` exceeds `mu` are dropped, the rest renormalised, one drawn, then `mu -= eta * (surprise - tau)` with the surprise on the renormalised row. `mu` starts at `2 * tau` and lives on the request's row, so concurrent rows never share it. Replaces top-k / top-p / min-p (the temperature still scales the row); a request with temperature 0 is greedy and ignores it. The draw is seeded on the host, so a seeded request is reproducible, but it is not the position-keyed stream: the row never speculates. v1 is not offered (`mirostat: 1` is a 400 validation error, like every schema violation). |
| `dry_multiplier` (0 = off), `dry_base` (1.75), `dry_allowed_length` (2), `dry_sequence_breakers` (`["\n", ":", "\"", "*"]`) | DRY ("don't repeat yourself"): for each earlier occurrence of the last token, the length of the repeated suffix is the match length of the token that followed it; a token whose match length reaches `dry_allowed_length` loses `multiplier * base ** (length - allowed)` from its logit. The whole context (prompt and reply) is searched. A breaker string contributes its first token; a breaker ends a match, and a breaker as the last token suppresses the penalty. `[]` means no breakers. The penalty is a logits processor: the row decodes one token a step and does not speculate (like a custom processor), and it works with greedy and sampled rows alike. |

Ollama's `options` accept `typical_p`, `mirostat` (0 or 2), `mirostat_tau` and `mirostat_eta`; DRY has no Ollama option.

## Known gaps

Fields the official APIs define that the server accepts and does not act on are listed in
[API_SURFACE.md](../../guides/API_SURFACE.md#known-divergences).

| Item | State |
|---|---|
| Non-streaming keep-alive whitespace | Rejected on purpose, see Prefill progress. |
| `load_duration` on the Ollama layer | Always 0: a model that has to be loaded first is reported by the model-loading status, not per response. |

## Memory units

All engine-returned `*_gb` fields use binary GiB: 1 GiB = 1024^3 bytes.
Each has an exact integer `*_bytes` sibling, including status memory
(`active_bytes`, `cache_bytes`, `peak_bytes`, `total_bytes`) and model `size_bytes`.
A 128 GB Mac reports `total_gb: 128.0`. Earlier decimal values were about 7% higher;
update consumers when upgrading. Prometheus memory metrics remain in bytes.
