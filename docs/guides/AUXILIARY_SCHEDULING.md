# I8: auxiliary requests yield to interactive agent turns


> Console docs: the maintained, translated version of this page is `/docs/developers/auxiliary-scheduling` (source `frontend/docs/developers/auxiliary-scheduling.mdx`). This file stays as the repository-side reference read by tooling.
Evidence is the saved traffic, not a client-name / small-model heuristic. Run
`scripts/research/agentic/characterize_auxiliary.py MAIN/docs/research/runs --out inventory.json`
to inventory physical captured bodies. The inventory snapshot
(2026-10-02) is kept privately; later concurrently captured files may change counts.

| Client | Captured request classification | Client model | Output limit | Tools |
| --- | --- | --- | --- | --- |
| opencode | 11 title captures; 68 agent captures | `Qwen3.8-27B-oQ4e-mtp` | `max_tokens=32000` | titles 0; agent 9 |
| Claude Code | 134 agent captures; no captured auxiliary request | `Qwen3.8-27B-oQ4e-mtp` | `max_tokens=32768` | 18 |
| Codex | 43 Responses agent captures; no captured auxiliary request | `Qwen3.8-27B-oQ4e-mtp` | both limits absent | 8 |

These are physical saved bodies (including repeated/copied captures), not independent
sessions. Error-only bodies are excluded. Fingerprints include Anthropic system blocks,
Chat Completions system/developer messages, and Responses instructions/developer
inputs; each source component has its own hash (structured values use sorted-key JSON). No summary / topic-detection / quota-check /
auto-title fingerprint was captured for Claude Code or Codex. Such requests remain
interactive until captured evidence supports a separate exact classifier.

The complete embedded request-log snapshot (`request_logs.json` in the run directory)
has 67 opencode no-tools requests (621–805 prompt tokens, all with 3 messages,
model `Qwen3.8-27B-oQ4e-mtp`, max_tokens 32000), 465 opencode tool requests,
265 Claude requests with 18 tools, and 64 Codex requests with 8 tools. One historical
Claude log lacks model / sampling metadata; the other 264 use the model / limit above.
Unstored no-tools bodies are not assumed to match the title fingerprint.

Coverage is the benchmark traffic: `agents.py` forces Claude's small/haiku model
names to the target and sets `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` (also disables
terminal titles). Codex is captured in CLI exec mode. These captures cannot establish
which side requests the regular Claude UI / Codex app sends. No unobserved fingerprint
is invented or deprioritized.

The opencode title system message is 2,096 characters, starts with
`You are a title generator. You output ONLY a thread title. Nothing else.`, and has
SHA-256 `e7a6848eba328f28c7e870874cf0591e4edbaf90d7602ad8fdfe90601c6e656f`.
There are exactly three plain-text messages, roles `system,user,user`; no tools or
legacy functions. The fixture preserves a real captured body. The known client model
and output limit also have to match. No short-token-budget assumption is made:
the captured title limit is as large as the agent limit. I4/I5's recorded ~650-token
prompt / ~3 s replay TTFT is a prompt measurement, not a requested output limit.

## Scheduling and correctness

`python/yunshu_gateway/admission.py` (`auxiliary_kind`, `classify_request`) classifies the validated gateway Chat Completions body. It attaches
priority -1 to the request record; `RequestTracker` transfers that to the cancellation
event carried across executor threads. Unknown requests retain priority 0. This
metadata never enters the prompt or sampling parameters. In multi-model serving, backend
qualification resolves the requested model alias to its registered entry; the exact
captured-body fingerprint remains unchanged.

A recognized auxiliary request waits 500 ms at the gateway to let the companion agent
turn arrive (the existing captured replay sends it after 300 ms), then waits for
interactive HTTP requests to drain, or its 10-second aging threshold, before entering the engine. This also prevents
auxiliary work entering the text round driver while a primary is present.
The grace costs auxiliary latency and does not add a wait to ordinary requests.

The batch runner (`batch_runner.py`, `_drive_slice_body`) holds pending auxiliary rows while primary work exists (including calls still preparing before their row arrives; the rule is `serving/work_scheduler.POLICY.may_start`) until a row has waited 10 seconds since its last service. Auxiliary rows run on their own round driver (`_aux_driver`) with the same model,
chunking and sampling path as the primary one; gateway queue positions
follow the same priority ordering (`POLICY.is_ahead`). The runner never cancels, drops, restarts or truncates
the auxiliary output. Cancelled pending rows are still cleaned up at the next slice.

Auxiliary requests have APC disabled (lookup and store); they cannot supersede / evict
primary RAM or disk checkpoints. Text-only models on the round driver follow the same rule. Auxiliary prompts do not update the APC
prefill cost model either. Normal requests keep the existing APC policy.

GPU kernels already submitted are non-preemptible. A primary arriving *after* auxiliary
prefill started can wait for that in-flight operation / slice, never for the whole
auxiliary generation. The measured claims below are from the earlier 27B batch runner. Aging admits an auxiliary row after 10 seconds of waiting (`POLICY.may_start`, at the gateway and in the runner's slice filter),
but this is a service opportunity rather than a completion deadline: in-flight atoms,
other older work, client cancellation and existing deadlines still apply. The round driver orders its own prefill
(shortest remainder first, see ROUND_DRIVER.md) and has no other auxiliary work-ordering policy. Existing queue limits, errors and deadlines remain in force.

`YUNSHU_AUXILIARY_SCHEDULING` is a stable deployment override. The default is enabled only for loaded backends with qualified batch-invariant kernels; other backends retain ordinary admission / APC behavior. Explicit 0 opts out, and explicit 1 opts an unqualified backend in. See the current decision below.

## Validation

> The sections from here to the end record measurements and fixes made on the batch runner that existed before every request became a round-driver row. That runner's work ordering (the uncached-work ordering setting, the decode-debt rule, the final-window dispatch and the 100 ms primary handoff) and its speculative lanes were removed; `serving/work_scheduler.py` keeps the constants (`AGING_S`, `DECODE_QUANTUM_S`, `decode_quantum`) and `POLICY`, and the `Work` ordering key is no longer called. The numbers are history, not a description of the current scheduler.

Regression tests failed on an isolated original HEAD: 16 failures, 1 passing cancellation check, rc=1
(`../research/runs/2026-10-02-i8/unit-before.log`). The final regressions additionally check
pending cancellation, gateway grace, APC cost-model isolation and Responses inventory sources. Tests cover fingerprint near misses, opt-out,
worker propagation, pending and active priority inversion, state-preserving resume,
separate speculative / round-driver lanes, and APC exclusion.

GPU jobs `1002-184051-00-i8-before` and `1002-184051-00-i8-after` were submitted at
priority -1, timeout 20 minutes, stall 5 minutes. Each mode runs three fresh servers
on the same 27B checkpoint, replaying all six captured opencode main turns 0002–0007,
with captured title 0001 sent once, 300 ms before the first main turn. The main
loop never waits for the independent title future between turns. Bodies are unchanged except
streaming transport and seed 42. Original tools, prompts, max_tokens and client model
are preserved; each server uses a new empty APC disk root on P5Plus, keeping the
SSD tier enabled while preventing cross-run persistence; there is no artificial completion cap. All servers use ports
18990–18999, this worktree's Python sources, and cleanup only their own process group.

`scripts/research/agentic/i8_summarize.py` rejects incomplete runs, reports main-turn
TTFT p50/p90 pooled and per run, and compares complete content / reasoning / tool-call /
finish-reason SHA-256 digests for both primary and auxiliary responses. The result
must pass all 18 primary and all 3 title comparisons before a lossless default is enabled.

## Historical uncached-work ordering: CPU simulation (setting removed)

> The uncached-work setting and the stock runner's work ordering were removed with the stock runner: every request is a round-driver row, which orders its own prefill (shortest remainder first). The simulation below is kept as history.

`scripts/research/agentic/i8_admission_sim.py` replays three captured opencode
sessions (prompt sizes from the request bodies, 4.15 chars/token, 236 ms +
1.21 ms/token prefill in 512-token atoms, 25 ms batched decode step, 150 decode
tokens and 2 s tool time per turn, sessions starting 0/1.5/3 s apart) through
three policies. Main-turn TTFT, seconds (n = 30 main turns):

| policy | p50 | p90 | max | title TTFT p50 |
|---|---|---|---|---|
| upstream FIFO | 1.86 | 10.93 | 29.0 | 10.5 |
| auxiliary yields | 1.86 | 10.72 | 28.5 | 21.7 |
| auxiliary + uncached HRRN + 250 ms decode quanta | 1.47 | 16.91 | 32.5 | 21.9 |

Shortest-uncached-first lowers the median but lengthens the tail (long cold
first turns wait behind many short suffix turns), and decode quanta lengthen
cold prefills; a 25 ms quantum gives p50 2.12 / p90 13.76. In this trace the
auxiliary deferral alone moves main p90 only about 2%. The ordering is therefore
kept disabled (default off) and is not recommended on this evidence; the model
is crude (no real contention between decode and prefill kernels), so a GPU
A/B would be required before any default change.

## 27B replay, both options on (round 1 of the A/B, job i8c-ab-r1-0103)

Captured opencode fix-cart-discount session (six agent turns plus the title),
seed 42, arm 0 = stock, arm 1 = `YUNSHU_AUXILIARY_SCHEDULING=1` and
the uncached-work ordering setting (then). Main-turn TTFT (s), turns 1-6:

| arm | turn 1 | 2 | 3 | 4 | 5 | 6 | title |
|---|---|---|---|---|---|---|---|
| 0 | 8.66 | 0.50 | 0.86 | 1.74 | 0.62 | 0.30 | 3.04 |
| 1 | 7.78 | 0.27 | 0.87 | 2.60 | 20.43 | 20.41 | 26.0 |

Main outputs are token-identical in both arms. Arm 1 regresses turns 5-6 to 20 s
(prefill_ms 20305): the main prefill is starved while the title row decodes, and
the title output hash differs from arm 0. Both options stay off. The initial hypothesis was upstream speculative decode returning before
prefill. Single-feature arms were still queued when this was written. The
completed bisect and resumed investigation below identify paused-lane decode
debt, rather than a prefill sharing the same speculative generator, as the
actual cause.


## Resumed fixes (2026-10-03)

The single-feature bisect (`1003-032144-00-i8c-bisect-r1-0103`, rc 0)
completed both arms: auxiliary-only main turns 5/6 were 0.702/0.358 s,
uncached-only 0.611/0.298 s. The ~20 s stalls require their combination.
The original upstream-speculation explanation above was too broad: speculative
lanes contain one request each. A paused auxiliary speculative lane was counted
as available decode work, so it blocked primary prefill via decode debt without
being allowed to repay that debt. Restrict debt gating to eligible decode lanes;
primary canonical atoms now progress while auxiliary speculation is paused.

A suspended atom must also remain in the prefill waiting set. Otherwise a
decode-only slice marks its prefill complete and corrupts the remaining-work
estimate. Regression tests cover both failures.

Auxiliary output differences came from disabling APC numerical checkpoints,
including the system-turn boundary, along with cache storage. The auxiliary
coordinator now snapshots only planning metadata and runs the same canonical
checkpoint arithmetic; lookup, storage, reservation, cost-model updates and
primary cache metadata remain excluded. The first repaired replay
(`1003-101854-00-i8-fix-ab-r1-p0-1020`, rc 0) matches all six primary outputs
and the complete title output. Its runner source predates the final resumed
merge integration, so it is preliminary evidence, excluded from the final
three-run summary.

Interactive prefills gain persistent FIFO protection after one overtaking
atom; subsequent short arrivals cannot repeatedly skip a long cold request.
Decode debt is reduced from 250 to 100 ms. This prevents starvation without
changing canonical token spans. It does not promise that every TTFT improves.

The CPU simulator now defaults to the runner's actual 2048-token atoms; use
`--atom 512` to reproduce the earlier approximation. With the same 30-turn
trace and offsets 0/1.5/3 s:

| policy / atom size | main p50 (s) | main p90 (s) | max (s) |
|---|---:|---:|---:|
| FIFO / 2048 | 1.868 | 10.675 | 28.146 |
| old full policy / 2048 | 1.769 | 14.107 | 30.221 |
| repaired full policy / 2048 | 1.802 | 12.624 | 29.046 |
| FIFO / historical 512 | 1.855 | 10.932 | 29.021 |
| repaired full policy / historical 512 | 1.832 | 10.147 | 32.171 |

These are CPU estimates, not measured GPU latencies. In particular, the actual
2048-token approximation still regresses p90 against FIFO. Both settings remain
default off; a single-session GPU replay does not settle mixed long-prefill
policy. The source/engaged-mode receipts and `i8_summarize.py --first-run 5`
reject incomplete sessions, different code versions and output differences.


## Final three-round 27B replay (runs 5/6/7)

`i8_three_runs.sh` consolidates three interleaved fresh-server pairs in one quiet
job (`1003-112620-00-i8-fix-three-ab-1127`), arm order 1/0/1. Same 27B checkpoint,
seed 42, unchanged seven captured bodies, six empty APC roots and six source /
MTP receipts. Results are in `../research/runs/2026-10-03-i8e`; summarize with
`i8_summarize.py ROOT --first-run 5`. All 18 primary and all 3 title response
content/reasoning/tool-call/finish digests match. Auxiliary cached tokens are
0 in all three enabled sessions.

| API main-turn latency | stock ordering | both options on |
|---|---:|---:|
| pooled main TTFT p50 | 0.745 s | 0.797 s |
| pooled main TTFT p90 | 8.666 s | 7.760 s |
| mean main TTFT | 2.122 s | 2.071 s |
| warm main TTFT p50 | 0.628 s | 0.696 s |
| warm main TTFT p90 | 1.755 s | 2.423 s |
| mean sum of six main completion times per session | 40.829 s | 32.366 s |
| mean title TTFT | 3.040 s | 28.778 s |
| mean title completion time | 17.807 s | 37.268 s |

Cold first-turn TTFT per run is 8.671/8.664/8.670 s versus 7.780/7.787/7.752 s.
The repaired turns 5/6 are 0.696/0.384, 0.692/0.389, 0.709/0.390 s; no ~20 s
stall remains. Mean main TTFT improves 2.36%, in the same direction in all
three pairs (2.1208→2.0735, 2.1218→2.0718, 2.1222→2.0690 s), a small measured
win retained in the opt-in path. Pooled p90 improves 10.45%, but median worsens
6.98% and warm p90 worsens 38.1%. Main completion time improves 20.73%, helped
by retaining MTP for the primary while the title waits. These are one captured
session's scheduling tradeoffs, not a general model-speed improvement. Both
options remain default off given the warm-tail and mixed-prefill evidence.

Independent non-quiet correctness job `1003-110707-00-i8-token-parity-1107`
(rc 0, final complete) observes actual runner-emitted token IDs via
`i8_token_receipt.py`, without changing serving code or sampling. All seven
captured prompt token digests match on/off. In both arms, the repeated first
main prompt has 7336 prompt tokens, cold cached=0 versus hit cached=7335,
and the same 63 emitted tokens (SHA-256
`526abd8e8275f19c001e5753d7030987996ce3be962a929d665ebaeb5fe071c3`).
The probe changes request order by adding that repeat, so its timings are not
used in the table above.

The predecessor 0.8B smoke (`1003-102420-00-i8-tiny-smoke-1027`) stalled with
rc -2 while waiting for arm 1's title; only arm 0 completed. It had the captured
32000-token title output limit and no final complete record. It is not a parity
pass and establishes no timing claim for 0.8B. Its servers were cleaned up.


## Final-window dispatch and bounded turn handoff (2026-10-03)

Both options remain **default off**. The final quiet three-pair replay matches all
21 raw prompt pairs and six cold/full-hit pairs; the long mix matches all 18
complete response digests. Captured p50 is still slightly worse, so the requested
all-metric default gate has not passed.

The selected interactive request finishes its remaining 2048-token window and
emits its first token before repaying decode debt. An executed atom latches the
remaining window immediately. Actual lookup/progress revalidates the estimate;
an evicted warm checkpoint cannot turn a long cold miss into an unbounded
continuation. Canonical checkpoint cuts, sampling and grammar state are unchanged.
Long waiters retain FIFO protection after one overtaking atom, while the already
selected request may finish its bounded window. New arrivals cannot repeat that
bypass. An aged auxiliary yields once to the highest-ranked primary final window
and regains its service opportunity afterwards.

Qualified runners reserve a 100 ms primary completion handoff, including auxiliary
admission. Young auxiliary work may renew it at each completion; the oldest aged
auxiliary gets that grace once per actual-service episode, preventing indefinite
extension. Empty handoff slices yield via a CPU-only timer (at most 2 ms). A ready
primary cancels the timer and dispatches immediately; stale callbacks cannot
submit duplicate slices. All MLX operations stay on the original executor.

With one eligible foreground, ordinary stepping keeps the prompt batch live.
A peer causes that exact batch to be parked before work selection. Cancellation
clears live and parked states and discards unpublished checkpoints. Competing
candidates share one metadata estimate per slice, using the admitted APC namespace.
The decode quantum is 75 ms, independent of the 100 ms handoff reservation.

Latest evidence: `1003-182813-00-i8-next8-admit-all-1830`, rc 0, quiet clean,
zero pauses; identical runtime/kernel/dependency/model-config hashes before and
after. Captured runs 29/30/31 preserve all seven original bodies, seed 42 and their
original output limits. Post-timing first-prompt repeats are excluded from timing.

| Captured main metric | stock | policy on |
| --- | ---: | ---: |
| TTFT p50 | 0.7515 s | 0.7570 s |
| TTFT p90 | 8.5990 s | 7.6239 s |
| warm TTFT p90 | 1.7496 s | 1.7268 s |
| mean six-turn completion sum | 40.226 s | 33.504 s |

The synthetic long mix has an 11068-token prime, a 26468-token cold request and
suffix prompts of 11120/11600/13392 tokens. Actual cache hits are 11067/52/10240:
the middle suffix is effectively near-cold. It uses 48-token main output limits;
these are separate from the uncapped captured replay.

| Long-mix main metric | stock | policy on |
| --- | ---: | ---: |
| TTFT p50 | 23.0980 s | 8.6795 s |
| TTFT p90 | 31.3856 s | 30.4925 s |
| suffix p90 (including near-cold) | 31.4140 s | 12.9238 s |
| mean main wall time | 58.6095 s | 52.7925 s |

Captured median regresses 0.73%, despite lower p90, warm tail and completion.
The enabled completion sums are 30.426/30.773/39.312 s; the slower third session
is retained. These are measured scheduling tradeoffs, not a universal speed or
quality claim. Results: `summary.json` of run 2026-10-03-i8-next8 (private research runs, not in the repository) and
external `i8-phase8-metrics.json` / `i8-final-harvest.json` on P5Plus.

The 0.8B probe's original silent stall was continued generation, observed through
19949 tokens before its diagnostic deadline. Both merged-version title streams
complete, but their digests differ. Small-model probes establish transport and
liveness only; they are not lossless/default evidence for that model.


## Qualified default decision (2026-10-03, codex-i8e)

The policy now defaults on only when the loaded backend actually engages qualified
batch-invariant kernels (`prefix_invariant`), including the tuned 27B Qwen3.5 family.
Unqualified backends, including the bf16 0.8B probe, retain FIFO and ordinary APC
admission by default. Explicit `YUNSHU_AUXILIARY_SCHEDULING=1` opts it in and 0 disables it
(the uncached-work ordering setting no longer exists).
These are stable overrides; neither was still experimental in the inherited registry,
so no settled experimental entry remains to remove. FIFO remains required for
unqualified backends and explicit opt-out.

The lead accepted captured p50 +0.73% (5.5 ms) as run-to-run noise: phase5 had the
opposite sign (-0.87%). The existing three-pair digest-identical 27B evidence shows
p90 -11%, warm p90 -1.3%, six-turn completion -17%, and long-mix TTFT p50
23.1 -> 8.7 s. This decision supersedes the historical default-off gate above;
those entries record earlier decisions, not the current deployment default.


## Warm context guard (2026-10-04, codex-i8f)

Qualified VLM backends also reuse successful exact text token counts in the gateway
context/prefill guard. Each engine owns a tokenizer-identity-scoped LRU, limited to
4096 strings and 32 MiB of text (`TokenCountCache` in `tokens.py`). Engine stop
clears it; a tokenizer replacement invalidates it. Failed encodes keep the existing
heuristic fallback and are never cached. Clear/replacement epochs prevent an older
in-flight encode from publishing into the new cache.

Only text counts are reused. Role/tool overhead and processor-derived image/video
costs are still counted for each request, and context limits and token budgets use
the same counts. Unqualified backends keep the original counting path. This reduces
repeated host tokenization; it does not eliminate APC restore or GPU prefill time.
The merged-tree M5 confirmation used actual DFlash: captured raw 7/7,
cold/full-hit 2/2 and long-mix 6/6 digests matched default policy versus explicit
FIFO (`1003-233802-00-i8-f-merged-confirm-2340`). The 0.8B smoke retained FIFO.

The delivered-code M5 three-pair check (`1004-074925-00-i8-f-count-final-27b-0750`)
matched all 12 raw output pairs and cold/full-hit digests. On this 8K-text,
16-output-token singleton workload, warm guard counting averaged 5.558 -> 0.013 ms.
Warm HTTP TTFT median was 78 -> 72 ms, but mean was 81.889 -> 82.333 ms;
completion mean was 383.889 -> 402.222 ms, including a 560 ms first-warm candidate.
The host counting reduction is measured; a general end-to-end latency gain is not
established by this set. An earlier production run overlapped the MLX unit suite;
its timings are excluded even though gpuq's CPU monitor marked it clean.
