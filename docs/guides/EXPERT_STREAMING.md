# MoE expert streaming (`YUNSHU_ESTREAM_RESIDENT`)

Expert streaming keeps only part of a mixture-of-experts model's routed experts in memory and reads the
rest from the checkpoint's safetensors files when the router picks them. It trades decode and prefill
speed for resident memory, and it is lossless. It is **automatic by default**: a model whose weights plus the
KV cache for `YUNSHU_ESTREAM_CONTEXT_TOKENS` (32768) fit the memory budget loads fully resident and streams nothing;
a model that does not fit streams the largest share of experts that does. The load log says which
("Expert streaming (automatic): ...").

```
yunshu serve -m <MoE checkpoint>                              # automatic
YUNSHU_ESTREAM_RESIDENT=0.5 yunshu serve -m <MoE checkpoint>  # always stream, half resident
YUNSHU_ESTREAM_RESIDENT=0 yunshu serve -m <MoE checkpoint>    # never stream
```

## Which families and checkpoints

Any family whose routed experts are a stacked `switch_mlp` can stream (the setting's registry entry names Flash-Next,
Qwen3.5 MoE, DeepSeek-V4 and GLM). The path matrix (`expert_stream`) records it engaged on the packed / Flash-Next
layer (real run: Flash-Next oQ2.5e, resident and streamed) and on the generic layer (real run: GLM-5.3). The
Qwen3-Omni Thinker's experts stream and its Talker's stay resident. The checkpoints that need it on a 128 GB Mac are
the big ones: DeepSeek-V4-Flash and GLM-5.3-Flash (oQ2e) and Flash-Next at higher precision. The family x feature
matrix is in [model support](../../frontend/docs/guides/model-support.mdx#serving-path).

About 40 tok/s on DeepSeek-V4-Flash and GLM-5.3 without swap is the comfort reference this feature is tuned toward.
It is a reference for how the machine should feel, not a pass/fail gate, and no number on this page is a promise for those two models: measure on your machine with
`yunshu doctor -m <model>` and the load log.

## What it does

- **Per-layer slot arena.** Each MoE layer's stacked expert tensors (`switch_mlp.gate_proj / up_proj /
  down_proj`, weight, scales, biases) are replaced by an arena of `S` slots with the same layout. The
  arena holds the resident share of that layer's experts; an expert -> slot table and an LRU order decide
  what stays.
- **Misses are read on demand.** Before a layer runs, the routed expert ids are read back to the host (one
  sync per layer). Experts not in the arena are loaded from the checkpoint's own files straight into free
  or evicted slots with Metal fast resource loading (`MTLIOCommandQueue`, high priority, one batch of loads per
  miss, no host buffer and no copy). The unchanged `SwitchGLU` then runs on the slot ids. A layer that routes
  to more distinct experts than the arena holds runs in groups and merges the per-pair outputs.
- **One reader.** Metal IO is the only reader, there is no fallback: when the machine cannot use it the load
  fails with a clear error. On GLM-5.3 (identical replies) it decoded 47% faster than the earlier host-buffer
  `pread` reader on a Thunderbolt SSD and 30% faster on the internal SSD. The earlier pack step (a second
  contiguous copy of the experts) is gone: it only existed to cut the number of `pread` calls.

## The setting

`YUNSHU_ESTREAM_RESIDENT` is a fraction of each layer's experts kept resident.

| Value | Meaning |
|---|---|
| `-1` (default) | Automatic. No streaming when the weights plus a prompt of `YUNSHU_ESTREAM_CONTEXT_TOKENS` fit; otherwise the share `memory_admission.plan_resident` computes (never below 0.10 of the experts, at most 0.95; if even the minimum does not fit the load is refused with the numbers). With `YUNSHU_MEMORY_ADMISSION` off, 0. |
| `0` | Never stream. All experts are loaded. |
| `0 < x < 1` | Streaming with `round(x * E)` slots per layer (E = experts in the layer), always. Misses are read from disk. |
| `1.0` (or more, clamped) | Streaming path with a full arena. Every expert is read once at load, and calls then need no host sync. |

Defaults read from the settings registry (a test keeps this table equal to it):

<!-- BEGIN model-table:settings-estream -->
| setting | default | choices | stability |
|---|---|---|---|
| `YUNSHU_ESTREAM_RESIDENT` | `-1.0` |  | stable |
| `YUNSHU_ESTREAM_CONTEXT_TOKENS` | `32768` |  | stable |
| `YUNSHU_ESTREAM_PRUNE_COVERAGE` | `0.0` |  | stable |
| `YUNSHU_ESTREAM_PRUNE_MODE` | `mask` | `mask`, `alias`, `skip` | stable |
| `YUNSHU_ESTREAM_PRUNE_CRITERION` | `frequency` | `frequency`, `reap`, `contribution` | stable |
<!-- END model-table:settings-estream -->

The checkpoint must store stacked experts (`switch_mlp` tensors); otherwise the load fails. Any family with
that layout can use it (the setting's registry entry names Flash-Next, Qwen3.5 MoE, DeepSeek-V4 and GLM).
`yunshu config` shows the effective value and its source.

**Admission.** The memory gate counts only the bytes that stay resident. For a fraction below 1, the
experts left on disk are subtracted from the bytes it expects to load, so a model that would not fit fully
loaded can be admitted at a lower fraction.

## Losslessness and its scope

Each (token, expert) output depends only on that expert's bytes and on the row, not on the arena size or on
the other rows. The streamed and resident runs therefore compute the same numbers.

- **Measured:** token ids and logprobs equal the fully resident run on the `mlx_vlm` path, for the
  configurations measured on Qwen3.8-Flash-Next oQ2.5e.
- **Round driver:** a `yunshu-verify ab` run (base: main with the setting unset, candidate: 75% resident) on
  Flash-Next oQ2.5e shows 10 items with 0 mismatches, and speculative decode on equals off. Streamed layers call the
  same fused router + experts kernels as the resident ones, reading the arena by slot; rows are processed in chunks
  whose experts fit the arena (every kernel is row-independent). A step on the unfused `SwitchGLU` whose experts do
  not fit the arena (a large prefill chunk) builds that layer's stacked expert tensors for the call and runs the
  unchanged resident call, then frees them.
- **Cost of that last case:** prefill reads every expert it routes to once per chunk and holds one layer's expert
  stack at a time (about 0.9 GB for Flash-Next), which is the main part of the TTFT cost.

## Measured numbers

Qwen3.8-Flash-Next oQ2.5e on an M5, 1K prompt, page cache off, checkpoint on the P5Plus external SSD, with the
share set explicitly (a historical measurement, before the automatic default; not the current release speed).

| Configuration | Decode tok/s | Peak memory |
|---|---|---|
| Resident (setting 0) | 48 | 77.6 GiB |
| 75% resident | 21.5 | 67.7 GiB |
| 50% resident | 13.2 | 57.3 GiB |
| 100% preloaded (`1.0`) | 48.9 | not measured |

Prefill TTFT: 3-4 s resident, 16-28 s with streaming. Prefill reads every expert the prompt routes to, so its
cost depends on disk bandwidth, not on the decode hit rate. Reading speed depends on the disk: the P5Plus measured 1.4-3 GB/s. Numbers from other disks, other prompts or other checkpoints
are not implied.

## Limitations

- **Time to first token.** A prompt that routes to most experts of every layer reads most of the expert
  bytes before its first token, so TTFT rises from seconds to tens of seconds at partial residency.
- **Per-layer host sync.** Every streamed layer reads its routed ids back to the host, which stalls the
  GPU pipeline. Decode speed falls with the miss rate.
- **Disk bandwidth.** Decode speed is set by how many misses a token causes times the disk's read rate.
  An internal SSD or a slower external disk will be slower than the numbers above.
- **Working set.** The arena keeps only the experts the workload recently used (LRU); a workload that spreads its
  routing across many experts will miss more.

## Cold-expert pruning (`YUNSHU_ESTREAM_PRUNE_COVERAGE`, lossy, default off)

`YUNSHU_ESTREAM_PRUNE_COVERAGE=0.97` keeps, per layer, the most used experts that together carry 97% of that layer's
profiled routing traffic (at least the router's top-k) and drops the rest. The dropped experts get a router score
bias of -1e9, so the router picks its top-k among the kept ones and renormalizes their weights; they are never
loaded, so the weights shrink and more of the model is fully resident (a full arena never syncs with the host).
With the automatic resident share the kept experts load as full arenas; `YUNSHU_ESTREAM_RESIDENT` then means a share
of the kept experts, and `0` (never stream) disables the pruning.

- **Not lossless.** The output differs from the checkpoint's; measure the KL divergence first
  (`scripts/research/bigmoe_kld.py`). Off (`0`) changes nothing.
- **Needs a routing profile** for the checkpoint (shipped beside it, or learned by serving it streamed once);
  without one the load fails. Hash-routed layers (DeepSeek-V4's first three) have no score bias and stay whole.
  A pruned session does not update the learned profile. The APC disk namespace includes the coverage and mode, so a pruned
  cache is never restored into an unpruned run.
- **Lower-bit cold experts are not offered:** the oQ2e checkpoints already store routed experts at MLX's 2-bit
  floor, so there is nothing lower to requantize to.
- **The value is a coverage on the calibration profile, not an error rate.** `0.97` means the kept experts carry 97% of the
  picks counted in the profile. The shipped profile is a few thousand decode tokens, so real prompts (prefill especially)
  pick dropped experts several times more often than `1 - value` suggests: on DeepSeek-V4-Flash `0.99` drops 26% of
  the experts and misses about 5% of prefill picks per layer. Read the table in the BIGMOE handoff, not the number.
- **`YUNSHU_ESTREAM_PRUNE_MODE`** says what a pick of a dropped expert does: `mask` (the router takes the next best kept
  expert), `alias` (the nearest kept expert by router row runs at the dropped expert's weight), `skip` (the pick adds nothing).
- **`YUNSHU_ESTREAM_PRUNE_CRITERION`** says which experts survive at the traffic-sized count: `frequency` (default),
  `reap` (mean router weight x expert output norm per pick, Cerebras REAP) or `contribution` (that mean x picks).
  `reap` / `contribution` need a profile with calibrated saliency: run `scripts/research/bigmoe_calibrate.py` (about a
  million tokens of mixed agent / code / prose / Chinese / QA text routed through the lossless model, resumable) and
  `scripts/research/bigmoe_make_profile.py --calib`; the load fails without it.
