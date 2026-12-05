# Inference features


> Console docs: the maintained, translated version of this page is `/docs/internals/speculative-decoding` (source `frontend/docs/internals/speculative-decoding.mdx`). This file stays as the repository-side reference read by tooling.
What the engine does between the API and the GPU, and the settings that control it. Every
`YUNSHU_*` setting below is listed with its default in [Configuration](../CONFIGURATION.md); run
`yunshu config` to see the effective values. No performance number is given here: measured results
are in [Benchmarks](../BENCHMARKS.md) and [PERF_TREND](../reports/PERF_TREND.md).

## Which path serves a model

| Model | Path | Speculation | Prefix cache |
|---|---|---|---|
| Qwen3.5 / 3.6 / 3.8 family (mlx-vlm) | Round driver, packed Qwen3.5 layer | DFlash2, MTP, prompt-copy (Flash-Next: MTP and DFlash rows) | exact hybrid checkpoints (APC) |
| Other mlx-vlm models | round driver, generic layer | opt-in only (`spec_decode`: n-gram, draft LM, Gemma 4 assistant, DeepSeek-V4 DSpark head) | APC where the cache layout allows it (including checkpoint-specific exact-window support; see model support) |
| Text-only mlx-lm models | round driver, dense or generic layer | n-gram, Gemma 4 assistant, external draft (`YUNSHU_DRAFT_MODEL`) | APC (exact hybrid checkpoints) |

`/v1/models` reports what the loaded model supports.

## Lossless speculative decoding

- **DFlash2** block drafter: used automatically when a drafter matching the model is installed.
  The round driver builds the draft tree for every DFlash row itself; `YUNSHU_SPEC_TREE` (`auto` by default) only decides whether the fast-tree verify kernels are pre-compiled at load.
- **MTP**: the checkpoint's own multi-token-prediction head (`YUNSHU_MTP`, on by default; block size
  `YUNSHU_MTP_BLOCK_SIZE`).
- **Prompt-copy drafting**: proposes the continuation of text that already occurred in the prompt
  (`YUNSHU_SPEC_COPY_ROWS`, default 32 verify rows; `0` disables). One shared block serves every layer kind:
  Qwen3.5-family MTP rows (a window of at most 7 copied tokens) and DFlash rows, Flash-Next MTP and DFlash rows
  (at most 7 tokens, the width its chain verify is certified for), and the n-gram rows of the dense and generic
  layers when speculation is on. A copied run replaces the model's draft for that round; the target's exact verify
  judges every token, so the output is the plain one.
- **Batch-invariant kernels** make verification arithmetic identical to ordinary decode, so greedy
  output with speculation on is token-identical to speculation off.
- Override with `YUNSHU_DRAFT=mtp|dmtp|off|<drafter path>`.
- **`YUNSHU_DRAFT=dmtp`** (Flash-Next, needs the MTP head and a matching DFlash2 drafter): the DFlash lane's other step is the
  head's MTP round instead of a plain step. Each step runs whichever of the two has the higher measured tokens per millisecond
  (decayed sums over recent rounds, a short burst of the other mode every so often, no tables), so a text where the drafter lands
  long blocks keeps the DFlash win and a text where it does not falls back to the MTP head, not to plain decode. The head's cache
  catches up on the positions the DFlash rounds committed (their next tokens and hyper-connection states are kept until an MTP round
  needs them), the drafter's ring on the MTP rounds' (as for plain steps). Output is token-identical to spec off. This is a
  training-free combination; the paper "DMTP: A Better First Token for Block Drafting via MTP" (arXiv 2611.37561) trains an adapter and
  fine-tunes the drafter on the MTP token, which is not done here. `yunshu tune spec` measures it beside the other modes.
- Text models: `YUNSHU_NGRAM_DEFAULT=1` enables n-gram speculation on greedy requests
  (the proposer is the same longest-match lookup the prompt-copy rounds use); a request can also ask for it with `spec_decode`.
  Gemma 4 text models can use an assistant drafter directory via `YUNSHU_GEMMA4_ASSISTANT`.
- Generic-layer models (every other mlx-vlm family, and text models on the generic layer) draft for requests
  with `spec_decode` (or under `YUNSHU_NGRAM_DEFAULT=1` for n-gram), with the same drafters. A verify window is one
  upstream T>1 forward whose projections, attention, hyper-connections and SSM mixers take one-token arithmetic per
  position; teacher-forced, its logits equal one-token decode bit for bit on the models measured (DeepSeek-V4-Flash
  code, Gemma-4 E2B, Qwen2.5-7B, and a tiny Nemotron-H-style model), and other families are not measured (see
  [Round driver](ROUND_DRIVER.md#row-invariant-decode-windows-on-the-generic-layer)). DeepSeek-V4 and GLM-5.3 caches
  roll back by transaction (a pooled cache always runs in one), so they draft too. The checkpoint's own heads are
  loaded only on request (`YUNSHU_GENERIC_HEAD`, `off` by default): DeepSeek-V4-Flash's DSpark head and GLM-5.3's MTP head.
- Counters: `GET /v1/yunshu/spec-decode`, Prometheus `yunshu_spec_decode_*`, and per-request
  `x_yunshu.speculative`.

Limit: rows with processors outside the driver's windowable set, XTC sampling, or a non-invariant guide
decode one token a round without drafting (see [Round driver](ROUND_DRIVER.md)).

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
details: [KV cache matrix](KV_CACHE_MATRIX.md). Responses report cached tokens in `usage`.
WARM int8/int4 encodings and KV precision are lossy and off by default.

A request whose prompt is exactly a prompt the cache already holds to its end (a client re-sending the same
request, an agent retry) skips the last prefill position too: the cache keeps that prompt end's logits and
recurrent state and hands them out (prompt-end replay). The reply is the same as a cold run's. Measured on
Qwen3.8-27B oQ4e-mtp + DFlash2: warm TTFT 1K 0.093 -> 0.011 s, 32K 0.166 -> 0.044 s, 128K 0.570 -> 0.275 s
(at 128K the remaining time is the cache restore). The stored entries are dropped by the idle memory trim.

## Structured output and constrained decoding

`response_format` (`json_object`, strict `json_schema`), `regex`, `choice` and Lark `grammar` are
enforced while decoding, including tool-call arguments. By default an in-house allowlist sampler is
used, with llguidance for schemas outside its subset. Option: `YUNSHU_JUMP_FORWARD=1` (emit grammar-forced tokens without a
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
| `YUNSHU_KV_PRECISION=auto\|q2\|q3\|q4` | KV quantization (auto: 8-bit past ~2 GiB; q2-q4: that many bits) for text-only models on the round driver; VLM rows carry bf16 or int8 |
| `YUNSHU_APC_WARM=int8\|int4` | compressed WARM prefix tier (`lossless` is exact) |
| `YUNSHU_QUANT_MODE` | quantize weights at load (mxfp4, nvfp4, mxfp8, affine) |

A lossy option never becomes a default because of a benchmark.

## Other engine options

- Large mixture-of-experts checkpoints load with quantization bits and group size derived from the
  tensor shapes when a community pack's config disagrees (DeepSeek-V4-Flash packs); custom TurboQuant
  packs are refused with an explicit error. Whether a given large checkpoint fits is shown by
  `GET /v1/yunshu/models/{id}/fit` and the console Models page.
- Memory accounting: `GET /v1/yunshu/memory` lists what holds memory; all `*_gb` fields are binary GiB
  ([units](API_EXTENSIONS.md#memory-units)).

## Split-invariant prefill and idle keep-warm

On the qualified Qwen3.8-27B / M5 Max / MLX 0.32.3-or-newer path (0.1.6 default) prefill uses one kernel
family for every piece length: NAX GEMM padded to 64 rows, BQ32 attention for any query length,
the GDN recurrence per piece (`YUNSHU_PREFILL_GDN`: `step`, mlx-vlm's per-token kernel, is the default; `chunked` pads to 64 with identity updates). Prompt pieces and APC checkpoints are cut at
absolute 64-token boundaries (a new APC arithmetic namespace, so 0.1.5 checkpoints are not reused).
Cold, cached and rehearsed prefixes therefore yield the same tokens. Cold outputs may differ from
0.1.5 within the accuracy gate (n=240: 132 vs 131 correct). Related settings:
`YUNSHU_PREFILL_MATMUL`, `YUNSHU_PREFILL_GDN`, `YUNSHU_PREFILL_ATTENTION`.

Idle keep-warm: after a request the engine holds the wired-memory limit with a 1 Hz heartbeat
(a tiny matmul touching no model array) for up to 30 s, until the idle trim gives it back. Without
it Metal stops keeping the 27B weights resident after about 2 s and the next request re-pins them
(~200 ms). SSD restore reads checkpoints with MLX's native safetensors reader.

Deployment sizing (27B, 60-minute soak, 766 requests, 0 errors, peak 38.8 GiB, 0 pageouts): keep
the defaults on 128 GB hosts. On tight hosts set `YUNSHU_APC_MEMORY_GB=4` and
`YUNSHU_PREFILL_BUFFER_CACHE_GB=1` (peak 37.2 -> 31.5 GiB). `YUNSHU_MAX_MEMORY_GB` is only needed
for multi-model hosts.

## Next-turn rehearsal

Since 0.1.7, `YUNSHU_NEXT_TURN_PREFILL=decode` is the default for VLM chats: the cache the reply was
decoded into is stored when the reply ends, so a follow-up that repeats the conversation prefills only its
new message. The reused reply KV comes from decode kernels, so a follow-up may differ numerically from a cold
re-prefill; `exact` gives the bit-identical re-prefill (slower follow-up TTFT).
`stride` (the 0.1.5 and 0.1.6 default) is the rehearsal mode: after a reply, idle work prefills full canonical
atoms of the assistant reply and stores APC checkpoints; the next request still computes the remainder and its new suffix.
Stride rehearsal skips boundaries at or before the completed prompt checkpoint: a short
reply that adds no full atom does not trigger a replay of an older prefix.
It costs idle GPU time and another cached prefix. A matching request can adopt work
already in progress (since 0.1.6 rehearsal starts 0.3 s after a reply and stops at the last 64-aligned position at or before the assistant end); a diverging request can wait for the current atom.
`off` disables it. `boundary` adds assistant-end splits and can change multi-turn floating-point rounding;
it is an explicit opt-in. This does not eliminate
the measured [immediate follow-up latency gap](../BENCHMARKS.md#where-yunshu-stands).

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
