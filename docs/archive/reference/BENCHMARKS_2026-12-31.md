# Historical benchmark reference

Raw benchmark text retained during consolidation; versions and run dates qualify all figures below. The current entry point is the frontend Benchmarks guide.

# Benchmarks


> Console docs: the maintained, translated version of this page is `/docs/guides/benchmarks` (source `frontend/docs/guides/benchmarks.mdx`). This file stays as the repository-side reference read by tooling.
## 0.1.8: Qwen4-35B-A3B oQ4e on Apple M5 Max

Checkpoint `Qwen4-35B-A3B-oQ4e-mtp` for Yunshu and oMLX. Yunshu is `e42118d65` (`0.1.8` adds typing fixes only); oMLX is main `3cd3ec7c` (v0.8.6rc1 plus one commit); Splash is 1.7.7, run with its defaults, which include its DFlash2 drafter (it has no switch to turn speculation off), on the same weights with the official `tokenizer.json` and chat template (token ids identical to the checkpoint's own tokenizer on 42 test texts). Plain rows: Yunshu `YUNSHU_DRAFT=off`, oMLX speculation off. MTP rows: each engine's MTP. Median of 3 reps, mean of 2 rounds (Yunshu plain and MTP: 1 round, the other round ran beside a CPU-heavy process and was discarded), one server per job, one job at a time. The gap columns are positive where Yunshu is better (higher tok/s, lower TTFT or memory).

| cell | ours | oMLX | Splash | ours vs oMLX | ours vs Splash |
|---|---|---|---|---|---|
| prose1k tok/s, plain (Splash: spec on) | 124.4 | 129.2 | 170.7 | -3.8% | -27.1% |
| code1k tok/s, plain (Splash: spec on) | 124.5 | 130.4 | 304.5 | -4.5% | -59.1% |
| code_c4 tok/s, plain (Splash: spec on) | 316.0 | 326.4 | 716.7 | -3.2% | -55.9% |
| code_c8 tok/s, plain (Splash: spec on) | 411.8 | 447.6 | 983.9 | -8.0% | -58.1% |
| prose1k tok/s, MTP (Splash: spec on) | 145.1 | 150.8 | 170.7 | -3.8% | -15.0% |
| code1k tok/s, MTP (Splash: spec on) | 186.3 | 190.0 | 304.5 | -2.0% | -38.8% |
| code_c4 tok/s, MTP (Splash: spec on) | 314.0 | 320.9 | 716.7 | -2.1% | -56.2% |
| cold TTFT 1k s | 0.26 | 0.25 | 0.24 | -3.3% | -7.7% |
| cold TTFT 8k s | 1.77 | 1.67 | 1.65 | -6.2% | -7.4% |
| cold TTFT 32k s | 7.07 | 6.59 | 7.03 | -7.3% | -0.6% |
| cold TTFT 128k s | 36.31 | 29.93 | 31.17 | -21.3% | -16.5% |
| warm TTFT 8k s | 0.079 | 0.249 | 0.037 | +68.1% | -114.3% |
| warm TTFT 32k s | 0.174 | 0.602 | 0.034 | +71.1% | -412.0% |
| decode tok/s after 8k (ours/oMLX plain; Splash spec) | 104.3 | 118.5 | 173.0 | -12.0% | -39.7% |
| decode tok/s after 32k (ours/oMLX plain; Splash spec) | 101.5 | 111.1 | 157.7 | -8.7% | -35.7% |
| decode tok/s after 128k (ours/oMLX plain; Splash spec) | 95.3 | 93.8 | 150.4 | +1.5% | -36.7% |
| peak memory at 1K (GiB) | 38.2 | 34.9 | 24.1 | -9.6% | -58.6% |
| peak memory at 32K (GiB) | 40.4 | 36.8 | 24.8 | -9.9% | -63.2% |

Outside single-digit percent of oMLX (not yet there): decode after an 8K prompt (-12.0 %) and cold TTFT at 128K (-21.3 %). Behind oMLX by 2 to 10 %: plain and MTP decode, concurrent rows, decode after 32K, cold TTFT up to 32K, and peak memory (9.6 % higher at 1K, 9.9 % higher at 32K). Ahead of oMLX: warm TTFT (about 3x) and decode after 128K. Against Splash, which decodes with DFlash2 speculation on in every row, Yunshu is behind on decode in all cells, and Splash's warm TTFT and peak memory are lower too. These gaps go to the next version. The tables below are the earlier Qwen3.8-27B comparison and stay as history.

## Qwen3.8-27B comparison, 2026-11 (history)

Apple M5 Max, 128 GB unified memory, Qwen3.8-27B 4-bit. Yunshu 0.1.7.dev0 (main, round driver)
and its Phase B build (`yunshu-pb2`). Full comparison run 2026-11-04 to 2026-11-08. Every number
below comes from the audited study `gaps_full_1109` (2026-11-09; private research notes, not in this
repository), which was generated from the raw rows. Competitors: TensorFold 1.1.8 and 1.2.1, Splash 1.5.0,
llama.cpp b12061, oMLX 0.7.3 and 0.7.3rc1, mlx-lm-server 0.32.2, mlx-vlm-server 0.7.11 and mlx-serve 26.11.1.
Kapitsa 0.2.26 and LM Studio are excluded (see below).

The 2026-10-19 27B snapshot is superseded by this run and is not repeated here; it stays as a dated
report, [RELEASE_016 snapshot 2026-10-19](archive/benchmarks/RELEASE_016_BENCHMARKS_2026-10-19.md). The
[0.1.5 snapshot](archive/benchmarks/RELEASE_015_BENCHMARKS.md) remains unchanged as history.

## How to read these numbers

- Each value is a median over 2 or 3 repetitions. A third repetition was run unplanned in many Yunshu cells.
- The study has two views. STRICT counts a row only when both sides pass every audit check; that leaves
  18 comparable rows, all from batch B1. REF also ignores two bookkeeping failures: a mix of harness commits
  in B2, and an unplanned extra repetition file. Every number below is a REF number. Under REF, the Yunshu
  side used for each number carries only checks that REF waives, except the restart row (see Other cells).
- Excluded: every Kapitsa cell (the launched binary hash does not match the pinned one, so its RAW wins
  are not used); tool-chat decode tok/s (27-token replies make the timing window too short; tool-chat TTFT
  is kept); the 128K mixed per-row median (the roles differ; the aggregate is used); restart decode tok/s
  (not comparable across engines); LM Studio (never run).
- Percentages follow the study. Positive means Yunshu is better. A percentage uses the better of Yunshu
  main and Yunshu pb2, while the Yunshu value shown is the main column (the same values as the README).
  Where pb2 is faster, the displayed ratio can differ from the percentage.
- Scope: code and prose prompts at 32K, 64K and 128K, plus the concurrency, mixed and restart cells listed
  below. The study does not establish general quality or a general ranking.

## Where Yunshu stands

Across the full matrix, REF has 114 comparable rows. Yunshu wins 17 and loses 97: losses are to Splash (37),
TensorFold 1.1.8 (36), TensorFold 1.2.1 (22), llama.cpp (1) and mlx-serve (1). Forty of the losses are at 32K or above.

TensorFold leads 27B decode at every depth for code, and at 32K and 64K for prose; Splash leads prose decode
at 128K. Cold TTFT is behind Splash at 32K and 64K and ahead at 128K. Warm TTFT is ahead at 32K and behind at
64K and 128K. Follow-up (turn-2) TTFT loses at every depth, and the largest loss is at 64K (-61.5% code).

### Code prompt

| Metric | 32K | 64K | 128K |
|---|---|---|---|
| Decode tok/s, cold | 191.2 vs 238.7 (TensorFold 1.1.8): -19.6% | 107.5 vs 122.7 (TensorFold 1.1.8): -12.4% | 80.9 vs 96.5 (TensorFold 1.1.8): -15.9% |
| Decode tok/s, warm | 198.6 vs 238.1 (TensorFold 1.1.8): -16.6% | 111.1 vs 122.8 (TensorFold 1.1.8): -9.5% | 84.9 vs 96.5 (TensorFold 1.1.8): -11.1% |
| Cold TTFT s | 32.846 vs 30.570 (Splash): -6.9% | 74.667 vs 73.051 (Splash): -2.2% | 186.818 vs 197.221 (Splash): +5.6% |
| Warm TTFT s | 0.044 vs 0.086 (Splash): +94.4% | 0.140 vs 0.108 (Splash): -22.5% | 0.273 vs 0.148 (Splash): -45.0% |
| Follow-up TTFT s | 1.022 vs 0.433 (llama.cpp b12061): -57.7% | 0.473 vs 0.182 (TensorFold 1.1.8): -61.5% | 0.583 vs 0.318 (TensorFold 1.1.8): -35.0% |

### Prose prompt

| Metric | 32K | 64K | 128K |
|---|---|---|---|
| Decode tok/s, cold | 66.1 vs 78.0 (TensorFold 1.1.8): -15.3% | 50.8 vs 60.8 (TensorFold 1.2.1): -16.4% | 42.0 vs 49.9 (Splash): -15.3% |
| Decode tok/s, warm | 67.2 vs 78.5 (TensorFold 1.2.1): -14.3% | 51.0 vs 61.5 (TensorFold 1.2.1): -17.0% | 43.4 vs 52.0 (Splash): -15.0% |
| Decode tok/s, follow-up | 67.3 vs 99.9 (TensorFold 1.2.1): -30.3% | 51.6 vs 58.5 (TensorFold 1.2.1): -11.8% | 44.1 vs 47.9 (Splash): -7.9% |
| Cold TTFT s | 32.825 vs 30.572 (Splash): -6.9% | 74.666 vs 73.076 (Splash): -2.1% | 187.030 vs 197.168 (Splash): +5.4% |
| Warm TTFT s | 0.040 vs 0.082 (llama.cpp b12061): +105.0% | 0.127 vs 0.107 (Splash): -15.4% | 0.266 vs 0.150 (Splash): -41.4% |
| Follow-up TTFT s | 0.325 vs 0.126 (TensorFold 1.1.8): -47.5% | 0.467 vs 0.181 (TensorFold 1.1.8): -51.3% | 0.567 vs 0.324 (TensorFold 1.2.1): -31.5% |

### Other cells

- Distinct 8K prompts, aggregate decode tok/s, code. Yunshu main (pb2) at 2, 4 and 8 concurrent requests:
  27.3 (36.8), 33.0 (38.5) and 37.1 (39.1). Best competitor (REF): TensorFold 1.2.1 42.3, TensorFold 1.2.1 45.1,
  TensorFold 1.1.8 45.2. Yunshu vs best: -13.1%, -14.7% and -13.5%. Kapitsa is excluded.
- Mixed 128K, code, 8 concurrent (one 128K long request and 7 short ones). Aggregate tok/s: 16.1 (pb2 18.1)
  against Splash 17.7, +2.0%. Long-request TTFT: 222.256 s (pb2 212.084 s) against Splash 224.558 s, +5.9%.
  The per-row median is not like-for-like and is not reported.
- Turn-2 at near-equal cache (the study's idle5 cell, code, 32K): TTFT 0.983 s with 32704 cached tokens,
  against TensorFold 1.1.8 at 0.070 s with 33283 cached tokens, -92.9%. Turn-2 at 64K and 128K loses by
  31 to 61 percent across code and prose.
- Code turn-2 decode at 32K: 342.2 tok/s (pb2 347.0) against Splash 127.2, +168.9%. The study does not
  explain this result, so it is not treated as a general claim.
- Restart, code, 32K: restart TTFT 32.868 s against mlx-serve 26.11.1 at 0.313 s, -99.0%. Both Yunshu
  engines show 0 cached tokens after the restart (audit `cold_cache` fails), so disk-tier restore is not
  demonstrated. The restart item is reopened.
- Structured output (json-schema, 8K, cold decode): 74.3 tok/s (pb2 24.0, which fails engaged mode)
  against TensorFold 1.1.8 at 163.8, -54.6%.
- Flash-Next (Qwen4) is not part of this comparison.

### Open items from the study

- Kapitsa must be re-pinned (its binary hash has changed) before its cells can count.
- The 50 cells with an unplanned r2 file need a decision, and then a re-audit.
- Pin one harness commit for the whole batch (B2 mixes two).
- Re-run the B1 pb2 round-time outliers at 32K and 64K turn-2.
- Run LM Studio or remove it from the manifest.
- Measure tool-chat decode over the real decode window (27-token replies make the current tok/s meaningless).

## History

- 2026-10-19 27B snapshot (TensorFold 1.1.0, llama.cpp b11721): [RELEASE_016 snapshot](archive/benchmarks/RELEASE_016_BENCHMARKS_2026-10-19.md). Superseded by the 2026-11-04 to 2026-11-08 comparison above.
- 0.1.5 snapshot: [RELEASE_015 benchmarks](archive/benchmarks/RELEASE_015_BENCHMARKS.md).
