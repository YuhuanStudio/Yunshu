# Historical reference snapshot

Retained from the guide at `dca4e7974` during documentation consolidation. Dates and measurements below belong to their original runs; this page is not current configuration guidance.

# Inference features


> Console docs: the maintained, translated version of this page is `/docs/internals/speculative-decoding` (source `frontend/docs/internals/speculative-decoding.mdx`). This file stays as the repository-side reference read by tooling.
This guide covers what the engine does between the API and the GPU, and the settings that control it.
Every `YUNSHU_*` setting below is listed with its default in [Configuration](../../CONFIGURATION.md).
Run `yunshu config` to see the effective values. Measured results are in [Benchmarks](../../BENCHMARKS.md) and
[PERF_TREND](../../reports/PERF_TREND.md); the few figures below say where they were measured.

**What "equal" means here.** A change ships when `yunshu-verify quality` passes. That check compares per-token KLD,
regret and top-1 against an fp32 reference, paired with the base build; see the
[quality gate](../../guides/VERIFICATION.md#quality-gate-yunshu-verify-quality). Bit identity is not required.
Where this page says two runs are "equal" or "token-identical", a unit test on a tiny model checks it (the test is named
there). On real checkpoints, the quality gate is the claim.
Row-invariant kernels, where each row's arithmetic does not depend on the other rows, are kept where they cost nothing.

## Which path serves a model

| Model | Path | Speculation | Prefix cache |
|---|---|---|---|
| Qwen3.5 / 3.6 / 3.8 family (mlx-vlm) | Round driver, packed Qwen3.5 layer | DFlash2, MTP, prompt-copy | exact hybrid checkpoints (APC) |
| Qwen4 (Flash-Next, `qwen4_moe`) | Round driver, packed Flash-Next layer | MTP head, DFlash2, prompt-copy | exact checkpoints (APC), including the QSA indexer keys and block summaries |
| Other mlx-vlm models | round driver, generic layer | opt-in only (`spec_decode`: n-gram, draft LM, Gemma 4 assistant, DeepSeek-V4 DSpark head) | APC where the cache layout allows it (including checkpoint-specific exact-window support; see model support) |
| Text-only mlx-lm models | round driver, dense or generic layer | n-gram, Gemma 4 assistant, external draft (`YUNSHU_DRAFT_MODEL`) | APC (exact hybrid checkpoints) |

`/v1/models` reports what the loaded model supports. What each architecture supports is declared as data in its
package under `python/yunshu_engine/arch/<family>/` (a manifest of features, each supported or refused with a reason;
schema in `arch/manifest.py`), and the optimized kernels and layers are shared blocks (`python/yunshu_engine/blocks/`)
that every family binds by structure; see [Architectures](../../ARCHITECTURES.md).

## Speculative decoding

- **DFlash2** block drafter: used automatically when a drafter matching the model is installed.
  The round driver builds the draft tree for every DFlash row itself; `YUNSHU_SPEC_TREE` (`auto` by default) only decides whether the fast-tree verify kernels are pre-compiled at load.
- **MTP**: the checkpoint's own multi-token-prediction head (`YUNSHU_MTP`, on by default; block size
  `YUNSHU_MTP_BLOCK_SIZE`).
- **Prompt-copy drafting**: proposes the continuation of text that already occurred in the prompt
  (`YUNSHU_SPEC_COPY_ROWS`, default 32 verify rows; `0` disables). One shared block serves every layer kind:
  Qwen3.5-family MTP rows (a window of at most 7 copied tokens) and DFlash rows, Flash-Next MTP and DFlash rows
  (at most 7 tokens, the width its chain verify is certified for), and the n-gram rows of the dense and generic
  layers when speculation is on. A copied run replaces the model's draft for that round; the target's verify
  judges every token.
- **Row-invariant verify kernels** give a verify window the arithmetic of one-token decode. Unit tests on tiny models
  assert greedy speculation on equal to off (`tests/unit/test_round_driver.py`, `test_round_driver_flashnext.py`,
  `test_round_driver_ngram.py`); on checkpoints the judge is the quality gate.
- **Sampled rows** draw with a keyed sampler (seed, generation index): the token at index `g` is a function of the row's
  logits, seed and `g`, so a draft is kept exactly when serial sampling would have drawn it
  (`tests/unit/test_keyed_sampling.py`). Each request carries its own sampler, stop-string holdback and reasoning parser.
- **Lone-row depth** (Flash-Next / Qwen4): a layer may declare a wider window for a single row (3 drafts there); the
  allocator still sets the depth from measured acceptance and step cost ([Round driver](../../guides/ROUND_DRIVER.md#drafting-the-mtp-head-for-every-greedy-or-keyed-sampled-row-cost-aware-depth)).
- Override with `YUNSHU_DRAFT=mtp|dmtp|off|<drafter path>`.
- **`YUNSHU_DRAFT=dmtp`** (Flash-Next; needs the MTP head and a matching DFlash2 drafter) alternates between the two.
  Instead of a plain step between DFlash rounds, it runs an MTP round. Each step uses whichever mode has the higher
  measured tokens per millisecond over recent rounds, and now and then tries the other mode.
  On text where the drafter lands long blocks, DFlash keeps its win. On text where it does not, decoding falls back to the MTP head, not to plain decode.
  The target model's verify step still decides every token.
  This is a training-free combination. The paper "DMTP: A Better First Token for Block Drafting via MTP" (arXiv 2611.37561)
  also trains an adapter and fine-tunes the drafter; Yunshu does neither. `yunshu tune spec` measures it beside the other modes.
- Text models: `YUNSHU_NGRAM_DEFAULT=1` enables n-gram speculation on greedy requests
  (the proposer is the same longest-match lookup the prompt-copy rounds use); a request can also ask for it with `spec_decode`.
  Gemma 4 text models can use an assistant drafter directory via `YUNSHU_GEMMA4_ASSISTANT`.
- Generic-layer models (every other mlx-vlm family, and text models on the generic layer) draft for requests
  with `spec_decode` (or under `YUNSHU_NGRAM_DEFAULT=1` for n-gram), with the same drafters. A verify window is one
  upstream T>1 forward whose projections, attention, hyper-connections and SSM mixers take one-token arithmetic per
  position; teacher-forced, its logits equal one-token decode bit for bit on the models measured (DeepSeek-V4-Flash
  code, Gemma-4 E2B, Qwen2.5-7B, and a tiny Nemotron-H-style model), and other families are not measured (see
  [Round driver](../../guides/ROUND_DRIVER.md#row-invariant-decode-windows-on-the-generic-layer)). DeepSeek-V4 and GLM-5.3 caches
  roll back by transaction (a pooled cache always runs in one), so they draft too. The checkpoint's own heads are
  loaded only on request (`YUNSHU_GENERIC_HEAD`, `off` by default): DeepSeek-V4-Flash's DSpark head and GLM-5.3's MTP head.
- Counters: `GET /v1/yunshu/spec-decode`, Prometheus `yunshu_spec_decode_*`, and per-request
  `x_yunshu.speculative`.

Limit: rows with processors outside the driver's windowable set, XTC sampling, or a non-invariant guide
decode one token a round without drafting (see [Round driver](../../guides/ROUND_DRIVER.md)).

## Prefix cache (APC)

Exact checkpoints of attention KV plus recurrent state, keyed by text tokens and by image-pixel or
audio-feature hashes, in tiers: HOT (RAM), optional WARM (compressed RAM), SSD (survives restarts),
optional extra storage tiers.

```bash
YUNSHU_APC_MEMORY_GB=12 YUNSHU_APC_DISK_GB=64 yunshu serve
yunshu cache status        # what is on disk
yunshu cache gc            # clean it
```

The console Cache page and `GET /v1/yunshu/cache` show entries, tiers, hits and lifecycle events;
`POST /v1/yunshu/cache/clear` drops the resident entries (refused while a request runs). Tier
details: [KV cache matrix](../../guides/KV_CACHE_MATRIX.md). Responses report cached tokens in `usage`.
WARM int8/int4 encodings and KV precision are lossy and off by default.

Which models get a prefix cache is decided by their caches, not by name: a family is admitted when every cache
component snapshots and restores (`apc_manager.prefix_cache_refusal`). Sliding-window, compressed-pooling and composite
caches qualify, so Gemma 4 and DeepSeek-V4-Flash have one; a cache class that does not clone refuses the model at load.
The RAM tier is sized memory-first: unset `YUNSHU_APC_MEMORY_GB` is half of the memory left after weights and an
OS / activation reserve, at most a quarter of the machine and 1 GiB (0 = off when under 1 GiB would be left), with the SSD
tier below it. The setting is one amount for the caches of all loaded models together. A cache may hold what the others
leave. What only background work stored gives way first, then a cache that no conversation of yours has used for 30 minutes
(`YUNSHU_APC_CONVERSATION_IDLE_S`). While you use a model, background work takes none of your checkpoints, with one model
loaded as well. Without an SSD cache a checkpoint that finds no room is not kept, and the earlier one of its conversation stays. A checkpoint is stored in RAM only when the conversation's next turn still fits next to it (the measured
KV and prefill workspace; `YUNSHU_APC_RESERVE_GB` overrides). On GLM-5.3 oQ2e this keeps the cache on a 128 GB machine:
32K follow-up TTFT 80.3 -> 2.9 s ([CHANGELOG](../../../CHANGELOG.md) 0.1.8).

A request whose prompt is exactly a prompt the cache already holds to its end (a client re-sending the same
request, an agent retry) skips the last prefill position too: the cache keeps that prompt end's logits and
recurrent state and hands them out (prompt-end replay; `tests/unit/test_round_driver_apc.py` asserts the replayed
run equals the cold one). Only the packed Qwen3.5 family does this: its prefill gives the same numbers whichever way
a prompt is cut; Qwen4 and Flash-Next compute the last position again. Measured on
Qwen3.8-27B oQ4e-mtp + DFlash2: warm TTFT 1K 0.093 -> 0.011 s, 32K 0.166 -> 0.044 s, 128K 0.570 -> 0.275 s
(at 128K the remaining time is the cache restore). The stored entries are dropped by the idle memory trim.

## Structured output and constrained decoding

`response_format` (`json_object`, strict `json_schema`), `regex`, `choice` and Lark `grammar` are
enforced while decoding, including tool-call arguments. JSON-schema and `json_object` masks come from llguidance by default
(`YUNSHU_JSON_SCHEMA_ENGINE=inhouse` selects the Python state machine; a schema llguidance cannot compile falls back to it
when it supports the schema); regex and choice use the in-house engine and CFG grammars need llguidance. Option: `YUNSHU_JUMP_FORWARD=1` (emit grammar-forced tokens without a
forward pass). Unsupported constructs are an error,
not silently ignored. Responses report `x_yunshu.structured_output` (`requested`, `enforced`, engine).
Limit: enforcement guarantees the grammar, not that a `max_tokens` cut-off output is complete.

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model":"YOUR_MODEL","messages":[{"role":"user","content":"Name a color."}],
  "response_format":{"type":"json_schema","json_schema":{"name":"c","strict":true,
    "schema":{"type":"object","properties":{"color":{"type":"string"}},"required":["color"],"additionalProperties":false}}}}'
```

## Sampling defaults

A request that leaves out `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty` or
`frequency_penalty` takes, per field and in order: the request value; the model's published recommendation for
the mode this request runs in (`thinking` or `non_thinking`, from `python/yunshu_engine/data/sampling_profiles.json`,
copied from the model cards with URL and date, matched by model directory name); the model's
`generation_config.json`; the API's official default (`temperature` 1.0, `top_p` 1.0, `top_k` 0 = off, `min_p` 0,
penalties off). The mode follows the request: Anthropic `thinking`, `enable_thinking`,
`chat_template_kwargs.enable_thinking`, a JSON-schema / grammar constraint (no thinking), else the chat template's
default. Qwen3.8-27B: thinking 1.0 / 0.95 / 20 / presence 0, non-thinking 0.7 / 0.80 / 20 / presence 1.5.
`YUNSHU_SAMPLING_DEFAULTS=api` skips the model sources. `do_sample` is not read: send `temperature: 0` for greedy.
`x_yunshu.sampling` reports the values, `mode`, `mode_from` and each field's source (`request`, `model_card`,
`generation_config`, `api_default`); `GET /v1/models/{id}` lists both modes under `yunshu.sampling_defaults`;
`yunshu doctor -m` and the startup log print them.

## Lossy memory options (off by default)

| Setting | Effect |
|---|---|
| `YUNSHU_KV_PRECISION=int8` | int8 KV for decode rows (packed Qwen3.5 layer, dense text layer; generic layer: memory only); Flash-Next refuses at load; smaller memory and bandwidth, small attention error |
| `YUNSHU_YARN_FACTOR=4` | Qwen3.5-family context extension by YaRN (262144 -> 1048576 window on Qwen3.8-27B): declares `rope_parameters` type `yarn` at load, so every rotary module scales and the fused MRoPE prologue is off (counted as `attn_prologue_scaled_rope`); every request runs the YaRN arithmetic, so short-text quality can drop slightly; a checkpoint that already declares scaling is refused; the APC namespace changes with the factor |
| `YUNSHU_KV_PRECISION=auto\|q2\|q3\|q4` | KV quantization (auto: 8-bit past ~2 GiB; q2-q4: that many bits) for text-only models on the round driver; VLM rows carry bf16 or int8; 2/3/4-bit is refused at load for `qwen2` (a measured KLD / top-1 loss is in the error) |
| `YUNSHU_APC_WARM=int8\|int4` | compressed WARM prefix tier (`lossless` is exact) |
| `YUNSHU_QUANT_MODE` | quantize weights at load (mxfp4, nvfp4, mxfp8, affine) |

A lossy option never becomes a default because of a benchmark.

## Other engine options

- Large mixture-of-experts checkpoints load with quantization bits and group size derived from the
  tensor shapes when a community pack's config disagrees (DeepSeek-V4-Flash packs); custom TurboQuant
  packs are refused with an explicit error. Whether a given large checkpoint fits is shown by
  `GET /v1/yunshu/models/{id}/fit` and the console Models page.
- Memory accounting: `GET /v1/yunshu/memory` lists what holds memory; all `*_gb` fields are binary GiB
  ([units](../../../frontend/docs/api/extensions.mdx#memory-units)).

## Split-invariant prefill and idle keep-warm

On the qualified Qwen3.8-27B / M5 Max / MLX 0.32.3-or-newer path prefill uses one kernel
family for every piece length: NAX GEMM padded to 64 rows, BQ32 attention for any query length,
the GDN recurrence per piece (`YUNSHU_PREFILL_GDN`: `step`, mlx-vlm's per-token kernel, is the default; `chunked` pads to 64 with identity updates). Prompt pieces and APC checkpoints are cut at
absolute 64-token boundaries (the APC arithmetic namespace includes the prefill mode).
On the Qwen3.5 packed layer and on Flash-Next (NAX devices only; stock prefill without NAX) cold, cached and rehearsed
prefixes therefore yield the same tokens; the generic layer does not install it, so its checkpoints sit on the 2048-token
grid and a hit equals a cold run at those cuts. Output changes are judged by the quality gate. Related settings:
`YUNSHU_PREFILL_MATMUL`, `YUNSHU_PREFILL_GDN`, `YUNSHU_PREFILL_ATTENTION`.

**MLX's int8 activation path** (`YUNSHU_MLX_INT8_QMM`, off by default, lossy) reaches only prefill that runs MLX's
quantized matmul, such as Qwen4's. **Qwen3.5 / Qwen3.8 (27B, 9B, 2B, 35B) are not affected**: their prompt
projections run on Yunshu's NAX kernel, and with the setting on a log line says so at load. MLX 0.33.0
leaves the path off by default, and then stock mlx-vlm and Yunshu read a cold prompt of these models at about the same
speed. With it on stock is faster, by the approximation: 7,500 tokens on an M5 Max, 27B 5.8 s with int8 against 6.8 s
without (ours 6.9 s), 9B 1.6 s against 2.0 s (ours 2.0 s). Wiring the setting to
these models was measured and left out: prompts 8 to 12% faster on the 27B, decode at about half the speed
(measured 2026-12-26 with the CPU busy).

Idle keep-warm: after a request a 1 Hz heartbeat (a tiny matmul touching no model array) keeps
Metal keeping the weights resident: for 30 s, and for as long after that as the Mac has room (no memory pressure, no swap
growth, the memory kept for macOS really free). Without it Metal stops keeping the weights
resident after about 2 s and the next request re-pins them (measured 2026-12-16: a follow-up after
1 s+ idle costs 0.40 s TTFT without the raised wired-memory limit, 0.066 s with it). The raised
limit is held by generation — every model generates under it, and it is given back when the Mac lacks room; the
heartbeat never raises it, because a request arriving inside the raise would wait for admission
(100-260 ms measured, 2026-12-16). SSD restore reads checkpoints with MLX's native safetensors
reader.

Deployment sizing: the defaults keep the APC RAM tier and the prefill freed-buffer cache at most 1 GiB each (memory
first; larger checkpoints go to the SSD tier), so no tuning is needed on a 128 GB host. The 27B soak figures here were measured
with the earlier, larger defaults (60 minutes, 766 requests, 0 errors, peak 38.8 GiB, 0 pageouts; setting the APC RAM tier
to 4 GiB and the buffer cache to 1 GiB then took the peak from 37.2 to 31.5 GiB). `YUNSHU_MAX_MEMORY_GB` is only needed for multi-model hosts.

## Next-turn rehearsal

`YUNSHU_NEXT_TURN_PREFILL` controls how a follow-up turn reuses the previous reply.

- `decode` (the default for VLM chats) stores the cache the reply was decoded into when the reply ends.
  A follow-up that repeats the conversation then prefills only its new message.
  The reused cache comes from decode kernels, so the follow-up may differ numerically from a cold re-prefill.
  The follow-up resumes the previous reply's cache in place instead of copying it back, and an exact retry of a turn hits that turn's starting point.
  On Qwen3.8-27B at 32K, follow-up TTFT went from 0.192 s to 0.14 s and a retry from 2.95 s to 0.05 s ([CHANGELOG](../../../CHANGELOG.md)).
- `exact` re-prefills the reply, so a cache hit equals a cold run. Follow-up TTFT is slower.
- `stride` rehearses the reply: when the GPU is idle, it prefills the assistant reply in full
  blocks and stores prefix-cache checkpoints. The next request still computes the remainder and its new suffix.
  Rehearsal starts 0.3 s after a reply and stops at the last 64-aligned position at or before the end of the reply.
  A matching request can adopt work already in progress; a diverging one can wait for the current block.
  It costs idle GPU time and one more cached prefix. A short reply that adds no full block does not replay an older prefix.
- `off` disables it. `boundary` adds splits at the end of the assistant reply and can change multi-turn floating-point rounding; use it only on purpose.

None of these removes the measured [immediate follow-up latency gap](../../BENCHMARKS.md#where-yunshu-stands).

Every request is a round-driver row from admission; on Qwen3.5-family and Flash-Next models concurrent rows
draft together, and no batch has to drain first.

## Orphan adoption (agent retries)

Agent clients (Claude Code, Codex) give up on a long streamed reply after their own timeout and
send the identical request again, often non-streaming. Without help the engine cancels the first
generation at the disconnect and recomputes the same thing from scratch.

`YUNSHU_ORPHAN_GRACE_SECONDS` (default 120; 0 = cancel at disconnect) keeps a generation whose client
vanished running for that long. An identical request in the window (same model, messages, tools,
constraints and sampling parameters, streaming or not) is attached to it: the tokens already
generated replay at once, the rest follow live, and the output is exactly that generation's. Nothing
adopts it: it is cancelled at the window's end. Two live identical requests are never merged (they
are independent samples); an explicit cancel (`/v1/cancel`, a deadline) still stops at once.
`YUNSHU_ORPHAN_MAX` (default 2) bounds how many orphans are kept; each holds its decode row and KV
until adopted or expired, so it is already inside the memory ledger. `GET /v1/yunshu/status` lists
them under `orphans` with adopted / expired counts and the tokens adoption saved. The adopting
request's `x_yunshu` stats start at its own arrival: replayed tokens are not counted as decode speed.
