# Historical reference snapshot

Retained from the guide at `dca4e7974` during documentation consolidation. Dates and measurements below belong to their original runs; this page is not current configuration guidance.

# Round driver (every mlx-vlm model): packed rows, row invariance, multi-row drafting


> Console docs: the maintained, translated version of this page is `/docs/developers/round-driver` (source `frontend/docs/developers/round-driver.mdx`). This file stays as the repository-side reference read by tooling.
Status: the round driver serves every request of every mlx-vlm model, through four model layers: the packed
Qwen3.5 layer (dense and MoE Qwen3.5-family, `arch/qwen35/`: `forward.py`, `decode_batch.py`), the packed Flash-Next layer (Qwen4, `arch/qwen4/flashnext.py`),
the dense text layer (`dense.py`, text checkpoints), and the generic layer (`generic.py`, the model's own upstream forward, one call per decoding row; no drafter unless opted in, see below) for every other family
and for Apple Paravirtual Metal. Speculation (checkpoint MTP head or DFlash2 drafter) runs on the packed layers; the
generic and dense layers draft only with per-request opt-in drafters (below). With `YUNSHU_DRAFT=off` the driver still
serves every request, without drafting, and that is the reference the speculative rows are compared with (unit tests on
tiny models assert spec on == spec off for greedy rows). DFlash rows share a fair 32-node verify budget
(`allocate.fair_nodes`) and verify through `arch/qwen35/packed_verify.py` (packed windows; every matmul through the lane projections of `blocks/linear.py`);
scheduling uses `serving.work_scheduler.decode_quantum`.

Each family is an architecture package under `python/yunshu_engine/arch/<family>/` that declares its capabilities as a
manifest (`arch/manifest.py`: a `Feature` is supported or refused with a reason, e.g. `SPEC_MTP`, `COPY_DRAFT`, `KV_INT8`,
`SPLIT_INVARIANT_PREFILL`, `ROW_ADAPTERS`, `UPSTREAM_ROWS`) and binds the shared optimized blocks of
`python/yunshu_engine/blocks/` (lane projections, MLP, prompt-copy drafting, attention stages) by structure. The driver
reads those capabilities from the manifest instead of comparing layer names (`tests/unit/test_arch_round_driver_boundary.py`,
`test_round_driver_imports_no_family.py`); see [Architectures](../../ARCHITECTURES.md).

Exactness wording: a change ships when `yunshu-verify quality` passes (per-token KLD, regret and top-1 against an fp32
reference, paired with the base; see the [Quality gate](../../guides/VERIFICATION.md#quality-gate-yunshu-verify-quality)), not on bit identity. Row-invariant
kernels are kept where they cost nothing. A sentence below that says two runs are equal names the unit test that asserts it
(tiny models); a measurement quotes its source. See [current measured comparisons](../../BENCHMARKS.md#where-yunshu-stands).

## Why

Upstream mlx-vlm's `BatchGenerator` runs one `_prompt_batch` at a time, speculative batches that
cannot take joins, and MTP drafter state for one batch. No 27B throughput claim for this section is receipted yet (the earlier MMLU-Pro and 8-concurrent TTFT figures had no receipt and were removed 2026-11-12).

## Shape

Every request is a **row**. A row prefills on its own single-row caches (a `KVCache` per attention
layer, an `ArraysCache` per GatedDeltaNet layer, a `KVCache` for its MTP head); when its prompt is
done it **joins the decode batch**, where all decoding rows share slot buffers (`round_driver/
batch.py`):

- attention K/V: `[S, HKV, CAP, D]` per attention layer, the row owning slot `s`, keys `0 .. n - 1`
  (the join copies the row's prefill keys in; `S` doubles while the buffers are small and grows by one slot once `CAP` passes 4096; `CAP` is a multiple of 512 and grows by a quarter, at least 512 and at most 2048 keys at once);
- GDN state and conv window: per row, one `[1, Hv, Dv, Dk]` state and one `[1, K - 1, C]` conv window per layer, in
  decode order (`DecodeBatch.state` / `conv`); a step records what its commit replays;
- the MTP head's KV: the same slot buffers, its own slot per drafting row.

Each **step** is one forward of one kind:

- **decode step**: every decoding row's window, `1 + d` tokens (the pending token plus `d >= 0`
  drafts), right-padded to the longest window `T`; every weight-bearing op sees `B * T` rows (lane
  matmuls are flat in the row count up to 128 rows), padded positions carry a copy of the row's last
  token and write keys past its length (the GDN layers run on each row's own window);
- **prefill step**: waiting prompts' *atoms* (512-token chunks on the grid from the prompt start,
  cut at the prompt's checkpoints and end): one atom while rows decode, up to 4096 tokens when no
  row decodes. A prompt's consecutive full atoms run as ONE segment (its matmuls see 4096 rows), a
  partial atom (checkpoint cut, tail) as a segment of its own.

While rows decode and prompts wait, prefill and decode steps alternate, and every drafter kind (DFlash, MTP head, none) then runs decode steps for the
service time the prefill episode earned (`decode_quantum`, `YUNSHU_DECODE_TAIL_SHARE`); the prefill
budget sets the trade between the waiting prompt's TTFT and the decoding rows' rate. (Packing the
decode rows *into* the prefill forward measured no better than alternating separate forwards at the
same chunk size on Qwen3.8-27B (2026-09-29) — because prefill is compute
bound and the only shared saving is one weight read; so steps stay single-kind.)

Per decode layer everything is one launch for all rows: norms, projections and MLP over the packed
`B * T` rows; attention writes every row's keys with one scatter and reads them with one
ragged-attention launch (`kernels/ragged_attention.py`, token-tile kernel: per-token bits do not
depend on the window length, `lengths = n + T` so a shorter window's padded tail only reads garbage
it never returns); the GDN layers run row by row on each row's own state through `tree_verify._gdn_layer`
(`arch/qwen35/window_layers.py`, `DecodeBatch._gdn`), with the same fused prework and tree GDN kernel as the DFlash verify.

## APC prefix cache

The driver uses `APCManager` (the only prefix cache), through mlx-vlm's `APCCoordinator`
(checkpoint strategy: hybrid GDN + KV state cannot be sliced, so the reuse unit is a snapshot at a
prefix boundary). A row looks up the longest stored checkpoint of its prompt when it is added and
starts from the restored caches (`row.done` = the restored length); while it prefills it stores
snapshots at the coordinator's checkpoint lengths (every 2048 tokens up to the resident entry budget,
and the prompt minus its last token, so a repeated prompt recomputes one token). Rows that draft
also snapshot the MTP head's KV (appended to the cache list) so a restored row drafts from the first
step; those entries are keyed apart (`extra_hash` salt) from rows without a head, and from the
upstream runner's entries.

Prefill numerics depend on the atom a token is in, so the atom plan is a function of the prompt
alone: `chunk`-token atoms on the grid from position 0, cut at the prompt's own checkpoints and its
end. A row restored at a checkpoint on the grid continues with the atoms a cold prefill runs, and a
repeated prompt has the same plan both times, so hit == miss token for token
(`tests/unit/test_round_driver_apc.py`). A checkpoint from a prompt with a different plan (a prefix
that ends off the grid) is still valid state; the continuation just follows this prompt's own plan. On the Qwen3.5 packed
layer and Flash-Next (NAX devices) split-invariant prefill also cuts checkpoints at 64-aligned positions
([Inference](../../guides/INFERENCE.md#split-invariant-prefill-and-idle-keep-warm)); the generic layer keeps the 2048 grid.
How many full atoms one step runs together (512 while decoding rows wait, 4096 idle) never changes a
token's bits: stock quantized matmul rows do not depend on a multiple-of-512 row count, prefill
attention runs in `chunk`-token query blocks on the absolute grid, and the narrow GDN
`in_proj_a/b` take the lane kernel (their stock kernel follows the row count). Measured on 27B: the
same prompt as 512 / 1024 / 2048 / 4096-token spans gives identical hidden states and caches over all
64 layers (a probe over the retired packed forward; the invariant is now held by `tests/unit/test_round_driver_apc.py` and the split-prefill tests).

### Memory admission, checkpoint flush and restart restore

- Admission measures the cache cost per token and the prefill workspace for each layer kind at load (GLM-5.3 and
  DeepSeek-V4-Flash included: it refuses a request that would not fit, e.g. GLM-5.3-Flash at 64K on a 128 GB Mac, instead
  of swapping; [CHANGELOG](../../../CHANGELOG.md) 0.1.8). The packed
  Qwen3.5 and Flash-Next layers are probed through their own prefill path (`round_driver/probe.py`: two spans, at
  context 2048 and at a 32768-token zero-grown context, so the per-context attention cost shows). The generic layer
  keeps its upstream-forward probe.
- The RAM tier of the prefix cache stores a checkpoint only when the conversation's next turn still fits beside it (the
  measured prefill workspace on the generic layer; `YUNSHU_APC_RESERVE_GB` overrides), and its default is at most 1 GiB
  (memory first; larger checkpoints go to the SSD tier). Models whose caches are windowed, compressed-pooling or composite
  (Gemma 4, DeepSeek-V4-Flash) are admitted to the prefix cache by `apc_manager.prefix_cache_refusal`, which asks each cache
  component to snapshot and restore, not by model name.
- With APC on, the estimate also counts the end-of-prefill checkpoint flush: 1.15 x the prompt's KV bytes (measured
  1.10-1.15x on Qwen3.8-27B at 54K and 113K). Before this, the 27B estimate was 23-40% short of the measured peak at
  8K, 32K and 64K. Qwen3.8-27B `memory_ladder` now passes with zero swap.
- A checkpoint larger than the SSD write queue bound (1 GiB default; a 32K Qwen3.8-27B checkpoint is about 1.2 GiB)
  was written only at shutdown, so a SIGKILL or crash left nothing on the SSD. Such a checkpoint now goes alone into an
  empty queue. Qwen3.8-27B, 32K prompt, SIGKILL: after restart `cached_tokens` 32768, TTFT 0.71 s (before: 0 and 35 s).
- The SSD persistence gain is 8192 tokens: a crash re-prefills fewer than that. Ordinary eviction defers only what the
  model computes in 0.25 s at its measured prefill speed (at most the same 8192 tokens; about 1,100 on Qwen4-35B-A3B and
  230 on Qwen3.8-27B), when a matching shorter checkpoint is on disk or in the writer (including the active write after
  it left the queue). Both hold under the same condition: the older write must succeed and remain within the disk budget. A shared head, retained prompt end or
  branch anchor is written as before. With no shorter SSD/queued prefix, eviction writes even a short conversation.
  A complete `shed_ram` drain bypasses this gain rule; `close()` queues resident checkpoints newest first regardless
  of the gain. Existing memory reserves, handoff limits, shutdown deadlines and I/O failures still apply and may
  prevent persistence; gain deferral does not count those as lost checkpoints. The size-only replay is
  `scripts/research/apc_write_replay.py`; its synthetic arrivals and proportional backlog estimate are not a production
  trace or a measured SSD endurance claim.
  Past the ordinary handoff lane, an uncovered checkpoint can wait up to `max(tier / 2, 2 * checkpoint_bytes)` while
  free memory remains above the reserve. `/metrics` exposes `yunshu_apc_disk_written_bytes_total` (published exact
  files and chunks since this store opened, including complete pieces from failed writes; excludes torn temporary
  files), `yunshu_apc_disk_write_avoided_estimate_bytes_total` (payload estimate per gain deferral, excludes headers
  and assumes the matching prefix chunks are reusable), `yunshu_apc_disk_persist_deferred_total`, and
  `yunshu_apc_dropped_unpersisted_lost_total` (handoff bound/reserve losses). A store followed by an eviction can
  defer the same tip twice; the avoided estimate counts decisions, not unique checkpoints. The format and restore
  path keep their 16K chunks: a 150K checkpoint still reads nine chunks and one exact file, with the same bytes.
- The checkpoint below a request's final one (the last interval multiple) is kept: it is the restore point of a follow-up
  that keeps the document and asks a new question (that request diverges after it, and the final checkpoint includes the
  old question). A trial that skipped it saved 3.4 GiB of peak at 128K (Qwen3.8-27B) but left such a follow-up with no
  hit (cached_tokens 0 on a 2688-token prompt), so it was dropped.
- Concurrency has no request-count cap of its own: the old global max-concurrent setting and `serve` flag
  went with the EngineCore loop, and what bounds concurrent requests now is this memory gate (a request waits in the
  queue while the host has no headroom for its KV and prefill workspace; rows that fit share one decode batch). A
  per-client cap is the API key quota `max_concurrent` (429 `max_concurrent_exceeded`, `docs/guides/AUTH_AND_KEYS.md`);
  the text WebSocket keeps `YUNSHU_WS_MAX_INFLIGHT`.
- Memory admission (`YUNSHU_MEMORY_ADMISSION`, on) is one ledger for every host, not only the LLM / VLM runner: the image,
  speech, ASR, embedding and rerank engines go through it too. A held request's reason is in `x_yunshu.reasons.queue`, the
  console queue and `/metrics`; an idle server follows the same rule: what does not fit releases the idle caches, waits 5 s for memory other programs hold and is refused as `503` `memory_busy` (a prompt over the working set is refused as too long, at once). At load the APC budget shrinks to
  fit weights + reserve + minimum KV, and a load that cannot fit even then is refused with the reason. A non-LLM request that has waited 120 s (`MemoryLedger.HOLD_MAX_S`) for memory still held by running work is refused with `503` `memory_busy` and `Retry-After: 5` (`error.x_yunshu` `{reason, retry_after_s}`; `overloaded_error` on Messages routes) instead of waiting without end. The LLM runner reports the KV its running requests have not yet materialized, so an image / speech / embedding request admitted next to them waits for that room (one direction only: the LLM runner's own admission does not count another host's reserved-but-unallocated workspace). `GET /v1/yunshu/memory` `admission` counts verdicts per request (`admit`, `hold`, `refuse`; a re-check of a held request is not counted again).
- A request held for memory for 10 s is not overtaken: later arrivals wait behind it (a held title-class request blocks nobody). An interactive request still held after 600 s is refused with `503` `memory_busy` and `Retry-After`.
- A held reply cache (the previous turn's decode cache kept for an immediate follow-up) is released when a request needs
  the room and releasing it makes the request fit; the idle timer holds a token, not the caches, so the release frees them.
- The newest planned checkpoint can take the row's own buffers from 1.25 GiB of K/V when its 32,768-token
  next-turn room fits the RAM tier. Older checkpoints follow the existing capture and anchor rules. The large-prompt
  `YUNSHU_APC_REFERENCE_MIN_GB` rule still avoids a flush copy even when room cannot fit; zero disables both rules.
  Admission keeps the copy fallback reserved for a smaller automatic candidate until its actual cache layout is known.
  The store's total byte budget and host headroom checks still apply. The unhealthy-SSD policy can raise an automatic
  tier ceiling; an explicit `YUNSHU_APC_MEMORY_GB` budget stays fixed. An adopted tip retires from the tier before the row
  appends, and an unfinished turn can put that tip back.
  Packed rows pad the prefill buffers after the slot batch copied them: `_finish_join` runs on the step after
  first-token delivery. End-mode rows pad at reply release. Both use the same affordability check.
- After an idle reply store, the one supported reply cache can stand regardless of the restore pool's size limit.
  A cache with room keeps its own buffers; for an exact packed cut-out, the store takes those buffers and the
  already-budgeted copy becomes the standing reply. A newer reply, memory pressure or the idle trim can release it.
  After the store completes, `handover_bytes` and `committed_now` charge no further copy for the allocated standing buffers.
  The standing slot has no separate size ceiling: there is one per manager, replaced by the next reply, reclaimed by
  the memory ledger or a prefill that needs its bytes, and released by idle trim or model unload. A new model load
  reclaims these evictable bytes before loading; actual capacity, including spare rows, is counted in the ledger.
  An older standing reply can coexist with a newer pending reply until replacement; their distinct allocations are
  counted together, with shared array handles counted once.

The smaller-tip cutoff does not cure long `_republish_reference` stalls. An 815,760-token Qwen4 checkpoint already
has about 15.56 GiB of target K/V and passed the existing 4 GiB reference floor. Publication still evaluates moved
buffers and captured head copies; adding capacity can still copy a whole buffer. The join work runs after the first
token, but can delay a later token. No bound on those evaluation or padding stalls follows from avoiding a lookup clone.
- Prefill order: prompts at most `SHORT_FIRST` (512) rows from their end run first, and a prompt up to 3x shorter than the
  longest waiting one (at most 16K rows) jumps it; the jumping step holds only prompts within 3x of its shortest, so a 2K
  prompt does not share a step with an 8K one. Split-invariant prefill keeps every row's bits whatever the order. Qwen3.8-27B
  `soak_mixed` (one run each): late 8K p99 TTFT 56.5 -> 9.0 s with 32K 63.6 -> 67.2 s (commit `Round driver short-first`).
- The idle trim (`idle_memory.IDLE_TRIM_S`, 30 s) returns the allocator pool and replay blocks. Read memory in the
  idle state only after it.

## Row invariance: what holds per row

By design a row's arithmetic does not depend on which rows share the step, how many drafts the others
verify, or whether it drafts at all:

- **Projections** (every target linear and the LM head): a vendored lane matmul kernel (MIT; see
  [THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md); `kernels/tensorfold/lane_qmm.py`) — per-row bits follow the weight shape, not the row
  count, for 1..128 rows; wider calls are cut into 128-row pieces (`LaneLinear` in `blocks/linear.py`;
  tested 1..300 rows, 4/5/8-bit, including the narrow GDN `in_proj_a/b`).
- **Decode / verify attention** (`T <= 8` tokens): the ragged token-tile kernel over the row's slot,
  per-token bits independent of `T` and of the other rows (capacity a multiple of 64 keys).
- **GDN**: each row's window runs on its own state, the arithmetic of the DFlash verify's chain window. The forward
  records what the commit replays: a row that keeps only part of its window advances its state and conv window by the
  accepted path through the tree commit's replay kernels (`DecodeBatch.commit_window`); KV needs only its length set.
- **Prefill**: atoms (see the APC section), each segment with its own matmul calls, so a prompt's bits
  do not depend on what it was packed with. Projections of full-atom segments run MLX's stock
  quantized matmul on the layer's weight untiled from the lane layout (`LaneLinear.prefill`,
  transient: a few layers' copies at a time, ~140 ms per step on 27B), not the 128-row lane pieces
  (~25% slower at prefill sizes). A partial atom of up to 256 tokens (a prompt's tail, the token after
  a checkpoint: a repeated prompt's whole prefill) uses the lane kernel: no untiling, so a repeated
  32K document's first token comes ~100 ms sooner.
- Norms, activations, embedding: per token.

For greedy rows the unit tests assert **spec on == spec off, and a row alone == the same row in any batch or join
order**, with drafts all accepted or all rejected, and with the thinking budget's forced tokens
(`tests/unit/test_round_driver.py` on a random 4-bit Qwen3.5, `test_round_driver_mtp_wrong_drafts.py`;
`scripts/research/sweep_round_driver.py` runs the same comparison on a real checkpoint). On checkpoints the ship decision
is the quality gate, which judges prefill, decode, concurrent rows, spec verify windows, chunked prefill, APC restore and
long context against the fp32 reference. Sampled rows draw with `keyed_sampling.KeyedSampler` (seed, generation index): the token at index `g` is a pure
function of the row's logits, seed and `g`, so a draft is kept exactly when serial sampling would have drawn it
and a sampled row's stream is the same alone, batched, drafting or not. XTC rows never draft. Other processors
draft when they are windowable (pure token masks, at most one frequency / presence penalty, repetition penalty),
and logprobs and response-format guides draft too; each window row is processed on its own (`driver.windowable`,
`_processors_draft`).

## Drafting: the MTP head for every greedy or keyed-sampled row, cost-aware depth

Each draftable row keeps its MTP head's KV current every step: the head absorbs every committed
position with the *target's* hidden state (prompt chunks as they prefill, then each step's kept
window), so the head's cache is the same whether or not the row drafted, and any row can start
drafting at any step. Chain entries from drafting are temporary and trimmed before the next absorb.

Draft depth per row comes from a cost-aware allocation rule (`round_driver/allocate.py`, derived code, MIT; see
[THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md)): the
`j`-th draft lands with probability `prod(per-depth acceptance EMA)`, rows get drafts greedily by
marginal expected tokens, and the step keeps the allocation that maximizes expected committed
tokens per `(forward ms at that many packed rows + chain ms x deepest chain)`, both measured online.
Alone, a row drafts as deep as it pays; at 8 rows, drafts stop where a wider forward costs more than
it lands — no row-count thresholds.

A layer may declare a wider window for a lone row (`Drafters.solo_draft`; Flash-Next and Qwen4 declare 3 drafts, the
default window is 1): the packed window of several rows grows with the row count while one row's chain is the cheap case
(Flash-Next oQ2.5e, one row, code / math 91.9 / 94.5 -> 104.7 / 109.0 tok/s, prose unchanged; four rows unchanged).
The allocator still picks the depth from measured rates. A lone row prices steps on its own cost curve and the rest on a
shared one, because a lone row's four-position window and four rows' one-position windows pack four rows alike but cost
differently, so the lone row's cheap wide steps stay out of the estimate for several rows (four identical rows, aggregate: 144 / 144 / 139 against 138-144 tok/s without the rule).
A step's price is the packed sum — every window position is one packed row, the coordinate the curve observes. A fresh
shared curve holds no price, and its 1-ms-per-row prior would price every drafted depth out, so while it holds no window
total one uniform depth-1 round runs every `probe_every` rounds (all rows ready, the first draft landing at least
`probe_min_rate`, depth within every row's room) and the measured round seeds the curve; once totals are held, the
stalest one is re-probed every `reprobe_every` rounds — a total priced during a prefill overlap would otherwise keep
every row drafting shallow forever.

## Step pipeline

A decode step is one host read: the window's tokens are built on the device from the previous step's
(still lazy) drafts; the MTP head runs over every window position inside the verify graph (early
absorb: its greedy readout is the next first draft whichever position the row keeps, only `used`
decides which); the host then walks acceptance and queues the next chain with `async_eval` before
building the next step's graph, so the chain runs on the GPU while the host builds. Cost samples
subtract the queued chain (measured every 16th chain synchronously). A lone drafting row reads out
through the lane's reduced draft vocabulary (`draft_vocab.py`); with several rows the full head reads
out.

Plain rows (greedy, one token per row and step, no drafter, guide, processor, budget, penalty, logprobs or
sampling on any row) pipeline across steps in the same `_decode_step`, on every layer and for any row count:
the step commits the forward it just read from, queues the next forward on the still-lazy tokens and reads
the first tokens while the GPU runs it (`_queue_ahead`; the stock loop's `async_eval` of step N+1 before
reading N). The queued forward stays open in the decode set until the next step commits it, a second row
arrives (`_settle_ahead`) or rows leave (`_drop_ahead`; when none stays, `DecodeSet.drop_open` undoes it where
the set can). Drafting rows (MTP head, DFlash) still run serially: their next window depends on how many
drafts the host accepts.

`_pipeline_blockers` names what blocked a step; the names are the keys of `PIPELINE_BLOCKERS` in `driver.py`:

- `dflash`: the driver runs a DFlash batch, whose step depends on the accepted count
- `head`: the driver runs a draft head (MTP), whose next window depends on the accepted drafts
- `batch`: a row is not yet in the decode batch, so the queued forward would miss it
- `ngram`: the n-gram proposer reads the emitted text
- `force`: a forced token (thinking budget) is chosen on the host
- `guide`: the grammar mask comes from the host-side guide state after each token
- `processors`: a logits processor that is not a static token mask reads the emitted context on the host
- `budget`: the thinking budget counts tokens on the host
- `sampling`: the sampler's per-token key and state advance on the host
- `logprobs`: logprob reports are read back per token
- `penalty`: the penalty's counts are updated on the host after each token

A lone row that is blocked logs its blockers once (`round driver: row not pipelined: ...`).

## A step that fails

A step whose GPU work fails (memory ran out, a timeout, a hang) ends no running answer (`round_driver/recovery.py`):

1. **Nothing on the device is trusted.** After a failed evaluation an array looks evaluated whatever it holds, a K/V append is
   written into the buffer of the good rows, and recurrent state has no position to compare. The rows that took part drop
   their caches. What is certain is on the host: the tokens handed out, the draw index, the seeds, the grammar and processor
   states behind the last token.
2. **Memory is given back:** the held reply, encoded image features, freed buffers; the prefix cache only when the retry ran
   out of memory too, because the rows start again from it.
3. **The rows go on.** Each prefills its prompt again, from its stored checkpoint if there is one. Its reply tokens then run
   through the decode forward again without being sent (`_Row.replay`), several a round where the layer's window rows are
   certified equal to plain decode, else one. The next token is drawn from the state it would have had. Until it is out,
   nothing is queued behind a step.
4. **One request pays when memory is short.** It is paused: background work first, also that of the background driver, then
   the newest. For every request that ends one paused request goes on, the next when that one has sent a token. If nobody
   ends, it tries again after 2 s, then 8 s and 32 s, when it is alone or the host has the memory it was admitted with;
   background work waits until no other request is served. After 10 minutes it is told to come back (`503`). Its status says
   `queue_reason: memory` meanwhile. A running answer that reads its prompt again and does not fit is paused as well.

A failure in the recovery itself is the next failed step. A failed GPU command in a copy for the prefix cache or the reply
cache counts as one too; a refused allocation there does not, it touched nothing.
The background driver's rows start again as well after a failed command, for their work waits in the same queue. If the next
step cannot be queued twice in one reply, nothing is queued behind that row any more. An answer brought back more than
three times for a failed copy reads its prompt without the prefix cache and stores nothing.

It ends: a row that fails alone twice without a new token gets the error, and every other failure without a new token pauses
one row. A failure of another kind (a bug) ends the step as before. Not brought back: a speech row whose Talker has read its
prompt rows, and a row with a logits processor that keeps its own count and cannot go back (`restart`).
Counters: `failed_step_recovered`, `row_paused`; fallback `decode_step_failed`. The cost is the reply so far, run once more.
A paused answer that had to give its memory back goes on with the same quality; on Qwen4 (and on layouts without the
split-invariant prefill kernels) not necessarily with the same bits: its prompt's tail is computed in other pieces than
the first time, so where two tokens were nearly equally likely the other one may follow.

## Bounded prompt-span window (every family)

A prompt span evaluated once at the end of the model call submits every layer's graph together, and all layers' intermediates are
alive at once. `kernels/prefill_window.py` swaps each decoder layer so that, for a call of 256 or more token rows, the layer's hidden
output is submitted with `mx.async_eval` and the previous layer's is waited on: at most two layers in flight. Qwen4's fused
hyper-connection prefill uses the same `Window`. Decode steps and verify windows pass straight through.

Two outputs are never forced, because a span that asks for no logits never computes them in the stock path and forcing them turns dead
work into live work: the last covered layer (its output feeds only the logits; 1 of 64 layers on Qwen3.8-27B, about 1.6% of TTFT),
and the KV-shared layers of Gemma-4 / Gemma-3n (`LoadHooks.prefill_window_layers`: the window covers the layers before them; forcing
them cost +75-90% TTFT on gemma-4-e4b). The window only moves evaluation boundaries; it does not change the arithmetic.

## Flash-Next (Qwen4) rows

Text requests of Qwen3.8-Flash-Next (HC + QSA + GDN + MoE + PLE) are driver rows too, alone or with others, every row
drafting with the checkpoint's native MTP head (`arch/qwen4/flashnext.py`). The driver keeps span planning, APC, sampling,
cancel and events; the model side differs:

- every row keeps its own caches (`QSAKVCache` with the QSA indexer keys and block summaries, `ArraysCache` with the GDN state,
  the conv window and the PLE token history), so per-row state is isolated by construction;
- a decode step packs the rows' windows (the pending token and the row's drafts: one by default, up to three for a lone row, `Drafters.solo_draft`) into one forward (`flashnext.chain_forward` picks the plan: the fused-kernel loop, each row on the upstream verifier when it captures features or carries media, or the shared-projection loop of `arch/qwen4/native_chain.py`): the fused HC and router /
  expert kernels run once over the pack (at most 16 positions, then the next pack), PLE / GDN / QSA run per row on the row's cache,
  and each row commits through upstream's speculative cache transactions. The unit tests assert that rows beside each other
  equal their solo runs and that spec on equals spec off (`tests/unit/test_round_driver_flashnext.py`); the MTP head's HC and MoE steps run the same fused kernels over all rows at once;
- prefill is the model's own forward per span; spans are the absolute 2048 grid plus the row's checkpoints, so an APC hit runs the spans a
  cold prompt did. On NAX devices the split-invariant prefill is installed (stock quantized matmul with the step GDN kernel, 64-aligned
  checkpoints, the last checkpoint captured inside the final span); without NAX the spans keep the stock prefill.
  The KV of a full-attention layer is a `QSAKVCache` of two segments (a frozen prefix and a 1024-row tail), so a decode step does not
  copy the whole history. A repeated prompt computes its tail again: this prefill is not split-invariant, so a kept prompt end would
  hold the numbers of whichever path came first (cold or restored);
- DFlash2 rows (the default when a matching drafter is on disk) keep the Qwen3.5 batch's per-row context rings and batched drafter forward, draft a chain of the drafter's best candidates per round (fair share of a 16-position pack) and verify it through the same packed step with the five-layer feature capture;
- image prompts ride as prompt embeddings + mRoPE positions with a per-row decode offset; explicit cache plans (cache seams) steer the
  row's own APC coordinator (every family); a finished MTP-head row stores its head KV beside the target's for the next turn;
- sampled requests with logprobs draft on MTP head rows too: every window row's log-softmax is reduced on its own (`row_logprobs`), so a window reports the bits of the plain steps;
- the QSA sparse attention of every full-attention layer runs two replaced upstream functions (`arch/qwen4/kernels/qsa_fused_select.py`,
  `arch/qwen4/kernels/qsa_decode_strided.py`; both tracked in `vendor.json` with the upstream source hash, install raises if upstream changed):
  the indexer's block selection after the score matmul is one radix-select kernel (relu / head sum / divide / mask / top-k, ties at
  the cut to the higher block index as the GPU `argpartition` does, picks written sorted), and the sparse kernel reads K / V through
  the cache slice's strides instead of copying the whole history per layer per round. Same picks as before; 128K decode
  33.0 -> 48.0 tok/s, 32K +10 %, 8K flat (`fnfuse-5-speed`), 18 identity cells with 0 mismatches at the time (`fnfuse-5-ident`). Since then block
  selection for up to 8 query rows with at least 4096 blocks splits each row over 32 threadgroups, and a dense-phase verify window runs one
  causal SDPA ([CHANGELOG](../../../CHANGELOG.md) 0.1.8);
- int8 KV is refused at load (Flash-Next keeps a bf16 KV).

## Qwen3.5-MoE (`qwen3_5_moe`) rows

The sparse variant of the Qwen3.5 layer set takes the same packed layer, MTP and DFlash drafting included. Attention, GDN, the
lane projections and the drafters are the dense model's; the feed-forward is the upstream verifier's `_feed_forward`, which for a
sparse block runs the router, the routed experts (one `gather_qmm` call per token and expert, so a token's rows do not depend on
the other tokens of the call) and the shared expert. Prefill spans use the model's own block call. The packed `forward._mlp`
(research / tests) runs a sparse block once per segment. `tests/unit/test_round_driver_moe.py` covers the layer's admission and per-segment routing on tiny models; a solo == concurrent or
spec on == off check on a real MoE checkpoint has no receipt in this file, so that path is not claimed here beyond the quality gate's verdict for the
model in question.

## Generic layer (every other mlx-vlm family)

A model that has no packed layer (Gemma, the Qwen-VL / Omni families, DeepSeek-V4, GLM-5.3, ...) is served by the same driver through
`round_driver/generic.py`, on the model's own upstream forward and the stock arithmetic: prefill runs per row on the row's own cache;
every decoding row makes the same upstream call a lone request makes, on its own cache, one call per row per round
(`GenericBatch._forward_rows`) or, where the model's blocks are row-exact, in lockstep (below). A Qwen3.5-family checkpoint whose attention computes in a dtype other than bf16 (an fp32 model, for
example) takes this layer too: the packed layer's attention kernels (`tree_verify` tile, ragged) only compile for bf16, and an
fp32 checkpoint failed with a Metal compile error. `Qwen35Hooks.wants_round_driver` logs "packed layer needs bf16 attention (<dtype>)"
and records the `packed_layer_dtype` fallback (`GET /debug/kernel-fallbacks`, needs `YUNSHU_DEBUG_ROUTES=1`; no speculative
decode on that model because the generic layer has no drafter). Batched stock kernels (projections at M=rows, attention over left padding) are not row-invariant, so batching
them changed a row's output beside other rows; per-row calls keep solo == concurrent, greedy and seeded
(`tests/unit/test_round_driver_generic.py`).

- row lockstep: each row runs as its own coroutine over its own cache; when every live row has reached the same eligible dense projection,
  one multi-row GEMV reads the weight once for all of them (`kernels/row_lockstep.py`, repeating the one-row GEMV accumulation order per row, so a
  row's bits equal its one-row call; a row alone takes the stock path, and quantized, biased or multi-position projections stay stock). Sparse MoE
  blocks park the same way and run their own call once on the stacked rows (`kernels/moe_rows.py`), with a float32 router gate run per row. mRoPE
  models (Qwen3-Omni, Qwen3-VL family, GLM-OCR) swap each row's rope state in around its step. Earlier per-row-only decode measured
  below the old batched path on small families (Gemma-4 E2B 4-bit burst4 about 196 vs 268 tok/s, E4B bf16 about 50 vs 98) before the lockstep;
  current concurrent numbers are in [Benchmarks](../../BENCHMARKS.md).
- prefill is the stock single-row recipe: chunks with `n_to_process`, then the last prompt token alone with `logits_to_keep=1`; the
  inputs are the runner's prompt features (`get_input_embeddings` of the prompt, or `prepare_media`'s), sequence-aligned kwargs cut
  with the span, so images, audio and video ride as they do upstream (mRoPE models keep their per-row state: `_rope_deltas`, `_position_ids`);
- spans are the absolute 2048 grid plus the row's checkpoints and `apc_prefill_stride` is the grid (a hit runs the spans a cold prompt did);
- rows keep their own caches (no batch cache, no `extract`);
- no drafter by default (the opt-in drafters are described below); a drafted row verifies its window with the row-invariant kernels in [Row-invariant decode windows](#row-invariant-decode-windows-on-the-generic-layer), and a row without a drafter decodes one token a round through its own processors, guide and sampler; APC, cancel,
  memory admission, telemetry and the next-turn store are the driver's and the runner's;
- KV is bf16 by default; `YUNSHU_KV_PRECISION=int8` stores int8 codes per row but hands the model's own attention bf16 (memory only), and the
  prompt-tail replay is not kept (`REPLAY_SLOTS` is refused in the manifest);
- hosts whose lane arithmetic self-test fails (older chips) and the paravirtual-Metal VM also run this layer (plain decode).

## DFlash rows and tool-call guides

DFlash2 rows capture target layer taps during prefill, retain the drafter's trailing window, and keep each row's target KV / GDN caches as lane transactions. Every decode step reserves each row's root and fairly splits a shared 32-node budget (`allocate.fair_nodes`); the remainder rotates between rows. DFlash proposals share one batched drafter forward, while rings, RoPE positions and convolution sequences stay independent, and prompt-copy chains reuse the same budget. Target projections, MLP and the output head run over packed nodes; attention and GDN keep per-sequence state. Each row accepts using argmax or position-keyed Gumbel, then commits its own path through the tree replay. DFlash target APC checkpoints share the driver's target-only layout; proposal rings are rebuilt from the available suffix after a cache hit.

Invariant tool-call guides draft in free text, cut a round at grammar entry, and use masked one-token steps in a constrained body. Logprob reporting uses float32 readout. Other processors, media and int8 KV keep the driver's existing handling for them. Flash-Next DFlash rows are described in the Flash-Next section (`arch/qwen4/flashnext_dflash.py`).

Verification: `scripts/research/phaseb_conc.py` runs an identity mode (4K/32K matched solo, burst2/4, stagger, greedy/seeded, spec on/off) and a speed mode (three interleaved quiet repetitions, also agent defaults), one gpuq job per cell ([probe table](../../guides/VERIFICATION.md#probe-scripts-that-run-directly)); the ship decision for a change is the quality gate.

`YUNSHU_JUMP_FORWARD=1` batches a guide's singleton token continuation into one
target window on packed Qwen3.5, Flash-Next and generic rows. Planning restores
the guide before emission; only emitted tokens advance it. Runs stop at grammar
entry, stop-token and length boundaries. The default remains off: generic upstream
T>1 forwards may round differently from repeated T=1 forwards; their reply
checkpoints use a separate namespace from the default. Thinking-budget
rows and processors without a window contract retain single-token decoding.

`scripts/research/probe_jump_forward.py` ([probe table](../../guides/VERIFICATION.md#probe-scripts-that-run-directly)) measures the existing
JSON-schema family workload with three interleaved option-off/option-on pairs,
requiring output digest/token-count equality and schema validation. A second
long-literal schema requires forced-window engagement; the ordinary schema may
have no singleton runs. It reports client decode tok/s and is separate from the unconstrained
speculation checks.

## Text-only models (the default text path)

A checkpoint model_manager classifies as a text model (no vision or audio part; DeepSeek-V4 and other families only mlx-vlm implements keep their vision-engine loading) loads through mlx-vlm's text model classes, the same loader as every
checkpoint (`LoadMixin._load_vision_model`); the engine then marks it text-only (`Engine._text_only`) and adds its
per-request LoRA bank, the family's model patches, the per-model settings and the embedder (`_setup_text_only`). There is no
processor. Only this text load builds the LoRA bank: a VLM load has no adapter manager, so a request with `lora_adapter` is refused with `lora_adapter is not supported for model ... (no adapters registered)` (`engine.py` `_check_request_supported`). Dense attention + SwiGLU families with quantized or bf16 projections (Qwen2.5, Llama; a bf16 projection the multi-row GEMV does not repeat runs one stock call per row:
`dense.supports`, `dense.rows_exact`) run on `DenseLayer`, where all decoding rows share ONE forward on ragged slot KV with
row-exact projections; every other text family runs on the generic layer, one upstream call per row per round. Either way
concurrent text requests interleave instead of serializing and solo == concurrent holds. The caches are mlx-vlm's classes
(the ones the prefix cache restores). The tokenizer,
chat template, stop / reasoning / logprobs / constrained / tool paths are the runner's; on load the model patches and
`YUNSHU_QUANT_MODE` apply, and a request's `max_tokens` is clamped to the context window.

Measured against the former single-request path, which is removed (Qwen2.5-3B/7B, `yv` dense-speed10): single-row decode
-1..-3 %, cold TTFT and cached TTFT -35..-61 % (APC), and concurrent rows scale. The single-row residual is tracked for shared
optimizations.

Every text-only checkpoint mlx-vlm has a model class for runs on the driver; a model type only mlx-lm implements
(bailing_moe_v3, gear, gptj, nanbeige, olmo_hybrid, plamo3, talkie) is refused at load with a message saying so (one loading
path, no second loader). Families whose mlx-vlm text class differs from mlx-lm's in the 11-28 sweep (gpt2, gpt_bigcode,
granite, granitemoe, internlm3, minicpm) load through mlx-vlm and are not verified. Custom `logits_processors` (a Python-API-only argument; HTTP carries none and answers 400) are accepted on every layer: a row that carries them runs one token a step through its own processors and never drafts (`round_driver/driver.py`). The packed Qwen3.5 and Flash-Next layers reject per-request LoRA by declaration, not logits processors.

## n-gram speculation on the generic layer

A request with `spec_decode: true` (or `YUNSHU_NGRAM_DEFAULT=1`) on a generic-layer model drafts from
its own context: after each emit the row's prompt plus emitted tokens propose the continuation of the
longest earlier match (`CopyProposer`: the `CopyDrafter` lookup, two tokens to match, the same one the prompt-copy
rounds of head and DFlash rows use), the driver feeds `[pending, *drafts]` as one upstream window and keeps the prefix whose
top-1 equals the draft (`round_driver/ngram.py`). Rejected positions are cut by `cache.trim` or a cache
transaction (below); a row that keeps missing backs off for up to 8 steps.

Guarantee (the old text path's): every kept token is the model's own top-1 over that T>1 window. On stock kernels a T>1 window is not
bitwise equal to one-token decode; the row-invariant window kernels below close that for the families measured, and the drafter stays a
documented opt-in whose reply checkpoints use their own APC namespace. Scope: greedy rows without guide, thinking budget,
logprobs or prompt logprobs; windowable processors only. A rejected tail is cut by `cache.trim` for plain
KV, and by an mlx-vlm `start_speculative_cache` transaction for caches `trim` cannot cut: a sliding window
that has wrapped (the kept positions are replayed on the unwrapped snapshot), pooled / compressed KV and
recurrent state (`generic.rolls_back`), so DeepSeek-V4 and GLM-5.3 caches roll back too. The model-free
n-gram drafter still drafts one decoding row at a time; a drafter with per-row state (`lone_only` False,
the DSpark head below) drafts on every row of a round. Packed Qwen3.5 and Flash-Next rows never take this
drafter: their windows are row-invariant verifies (MTP, DFlash copy drafts), where the unit tests assert spec on equals spec off,
so a `spec_decode` request changes nothing there.

`scripts/research/probe_ngram.py --src CAND --model <generic model> --expect engaged` ([probe table](../../guides/VERIFICATION.md#probe-scripts-that-run-directly)) runs spec off against on on the
candidate tree (repetitive 1.5K and 32K-token prompts, one prose prompt), requiring engagement on the
repetitive cases and reporting decode tok/s and whether the text was exactly equal.

## Draft LM and Gemma-4 assistant on the generic layer

Two model drafters plug in where the n-gram drafter does (`round_driver/draftlm.py`; same window, same
verify, same lone-row / rollback-capable cache / row scope, same APC namespace and back-off):

- `YUNSHU_DRAFT_MODEL=<mlx-lm checkpoint>`: a separate draft LM (same vocabulary as the target) drafts up to
  5 tokens greedily from its own per-row KV cache.
- `YUNSHU_GEMMA4_ASSISTANT=<assistant dir>` on a Gemma-4 target: the assistant drafts from the target's normed
  hidden state at the last kept position and the target's own shared K/V (the generic layer returns that
  hidden state for a lone row that asks for it).

Both are used for requests with `spec_decode: true`; the assistant wins over a draft LM when both are set,
and either wins over n-gram. Gemma-4's sliding-window cache rotates; a rotating cache rolls back by a cache transaction (`generic.rolls_back`,
see the n-gram section), so a row keeps drafting once its context passes the window (512).
Sampled (temperature > 0) rows draft too: the keyed sampler keeps a drafted token only when the row's own draw picks it, so the
stream equals plain sampled decode for the same seed (XTC and mirostat rows decode plain).

## Checkpoint draft head on the generic layer (DeepSeek-V4-Flash DSpark)

DeepSeek-V4-Flash-0731 checkpoints ship a DSpark head in their `mtp.*` tensors: three MoE stages that draft a
block in one forward from the target's layers 40-42 (`dspark_target_layer_ids`), through a low-rank Markov
head. The stock loader drops it. With `YUNSHU_GENERIC_HEAD=request` (or `default` for every greedy row) the
generic layer loads it (`arch/deepseek/dspark.py`, in the checkpoint's own quantization) and a row drafts from
it: the layer captures those layers' hidden states for every committed position (`GenericBatch.taps`; the
prompt's last 128 positions at the end of prefill), the row's drafter keeps them in its own sliding ring
(rejected draft positions never enter it, so it has nothing to roll back), and each round proposes up to 4
tokens after the pending token. Same window, verify, row scope and APC namespace as the n-gram drafter;
rows draft side by side. The setting is `stable` and off by default (restart-required). The head is memory-blocked on 128 GB machines: the load refuses when the head does not fit under the memory reserve (`arch/deepseek/dspark.py`), and a head that fails to load raises `RuntimeError` naming `YUNSHU_GENERIC_HEAD` (`draftlm.py`) instead of running without it.

## Row-invariant decode windows on the generic layer

A drafted row verifies its window (the pending token plus the drafts) in one upstream call on its own cache. Stock MLX picks different kernels for one row and for several rows (`quantized_matmul` qmv against qmm, dense GEMV against GEMM, and SDPA with one query against T), and upstream mlx-vlm's fused hyper-connection kernels round differently for a window of 2..8 positions. `GenericBatch._forward_rows` runs every window of more than one position inside `window_rows.window()`, where the marked layers take the one-token arithmetic per position:

- `kernels/hc_rows.py`: the DeepSeek-V4 and GLM-5.3 hyper-connections (owned by the loaded model's own modules, not a patch of the upstream class). Collapse, norm and expand run per position through the decode path's own calls; the branch (attention, experts, router) stays one batched call.
- `kernels/window_rows.py`: projections, the tied head and attention on every generic family. A quantized projection takes `row_exact_qmv` (each row equals the one-row `quantized_matmul`; a layout it cannot take runs one counted one-row call per row); an unquantized one runs one one-row call per row; SDPA runs one call per query position.
- `kernels/window_ssm.py`: Mamba2-style mixers (found by structure, as in Nemotron-H) run the conv and the SSM update per position through the one-token kernel, carry the state from position to position, and record the conv window and per-position states with the cache, so a window transaction can commit any accepted length. Routing gates run per row.

The kernels are installed when the generic layer starts (`GenericBatch.__init__`) and have no setting. Decode of one position and prefill keep the stock calls.

Measured, teacher-forced, window logits against one-token decode logits, bitwise equal positions at k=2 and k=4:

- on M3: Gemma-4 E2B 0/48 to 48/48, Qwen2.5-7B 0/48 to 48/48, and a tiny random-weight Nemotron-H-style model 0/48 to 48/48 (the real Nemotron checkpoint is pending);
- DeepSeek-V4-Flash, code prompts: 0/96 to 96/96 with `hc_rows`.

These are teacher-forced logit comparisons, not a quality-gate verdict. No speed change is claimed for these kernels, and other generic families are not measured here. The unit tests (`test_window_rows.py`, `test_hc_rows.py`, `test_window_ssm.py`) assert the same equality on tiny models.

## Checkpoint MTP head on the generic layer (GLM-5.3)

GLM-5.3 checkpoints with `num_nextn_predict_layers=1` ship one MTP layer (`mtp.0.*`), which the stock loader drops. With `YUNSHU_GENERIC_HEAD=request` (or `default` for every greedy row) the generic layer loads that head (`round_driver/mtp_head.py`) into the upstream mlx-vlm drafter the family declares (`Traits.mtp_head` in `arch/generic/__init__.py`: the `glm5_next_mtp` package and its tensor renames; the engine itself names no family). A checkpoint that has `mtp.*` tensors and no declared drafter raises; it never runs without the head.

Per row the drafter keeps its own cache over the target's last normed hidden (the `LAST_HIDDEN` tap, captured with `return_hidden`). It catches up on committed positions and drafts by chaining one-token steps. `YUNSHU_MTP_BLOCK_SIZE` sets the window length including the pending token; the default is 2 drafts, at most 4. The chained positions are rolled back after the proposal (by `trim`, or by a cache transaction for a sub-cache that cannot trim). The target verifies every draft, so a draft changes how many tokens a window can commit; the target's verify decides which tokens are kept.

The head's resident bytes must fit under the memory reserve; if they do not, the load raises and names `YUNSHU_GENERIC_HEAD=off`, which is why the head is memory-blocked on 128 GB machines. The setting is off by default, and this guide records no quality or speed measurement for the GLM head.
