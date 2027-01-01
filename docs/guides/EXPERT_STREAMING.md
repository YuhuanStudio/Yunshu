# Run a large MoE model with expert streaming (`YUNSHU_ESTREAM_RESIDENT`)

A mixture-of-experts (MoE) model uses only a few of its experts for each token. Expert streaming keeps part of the experts in memory and reads the others from the checkpoint files when the router picks them. A model that would not fit in memory can then run. It is slower, and the output is exactly the same.

It is **automatic**. A model whose weights plus the KV cache for `YUNSHU_ESTREAM_CONTEXT_TOKENS` (32768) fit the memory budget loads fully and streams nothing. A model that does not fit streams the largest share of experts that does. The load log says which (`Expert streaming (automatic): ...`).

```bash
yunshu serve -m <MoE checkpoint>                              # automatic
YUNSHU_ESTREAM_RESIDENT=0.5 yunshu serve -m <MoE checkpoint>  # always stream, half resident
YUNSHU_ESTREAM_RESIDENT=0 yunshu serve -m <MoE checkpoint>    # never stream
```

## What the setting means

The value is the fraction of each layer's experts kept in memory.

| Value | Meaning |
|---|---|
| `-1` (default) | Automatic. No streaming when the weights plus a prompt of `YUNSHU_ESTREAM_CONTEXT_TOKENS` fit. Otherwise `memory_admission.plan_resident` picks a share between 0.10 and 0.95, and refuses the load with the numbers if even the minimum does not fit. With `YUNSHU_MEMORY_ADMISSION` off it is 0. |
| `0` | Never stream. All experts are loaded. |
| `0 < x < 1` | Stream with `round(x * E)` slots per layer (E = experts in the layer), always. |
| `1.0` or more | Streaming path with a full arena. Every expert is read once at load, and later calls need no host sync. |

`yunshu config` shows the effective value and where it came from. The defaults:

<!-- BEGIN model-table:settings-estream -->
| setting | default | choices | stability |
|---|---|---|---|
| `YUNSHU_ESTREAM_RESIDENT` | `-1.0` |  | stable |
| `YUNSHU_ESTREAM_CONTEXT_TOKENS` | `32768` |  | stable |
| `YUNSHU_ESTREAM_PRUNE_COVERAGE` | `0.0` |  | stable |
| `YUNSHU_ESTREAM_PRUNE_MODE` | `mask` | `mask`, `alias`, `skip` | stable |
| `YUNSHU_ESTREAM_PRUNE_CRITERION` | `frequency` | `frequency`, `reap`, `contribution` | stable |
<!-- END model-table:settings-estream -->

The memory check counts only the bytes that stay resident, so a model that would not fit fully loaded can be admitted at a lower fraction.

## Which models can stream

Any model whose routed experts are stacked `switch_mlp` tensors, among them Flash-Next, Qwen3.5 MoE, DeepSeek-V4 and GLM. Other layouts fail the load. Streaming runs on the packed and Flash-Next layers and on the generic layer. In Qwen3-Omni the Thinker's experts stream and the Talker's stay resident. The [model support page](../../frontend/docs/guides/model-support.mdx#serving-path) has the family table.

On a 128 GB Mac the models that need it are the big ones, such as DeepSeek-V4-Flash, GLM-5.3-Flash and Flash-Next at higher precision. This page promises no speed for any of them. Measure on your machine with `yunshu doctor -m <model>` and the load log.

## How it works

- Each MoE layer's expert tensors are replaced by an arena of slots with the same layout. A table maps experts to slots, and the least recently used expert leaves first.
- Before a layer runs, the routed expert ids are read back to the host (one sync per layer). Missing experts are read from the checkpoint files straight into slots with Metal fast resource loading (`MTLIOCommandQueue`), with no host buffer and no copy.
- Metal IO is the only reader. A machine that cannot use it refuses the load with an error.
- A layer that routes to more experts than the arena holds runs in groups and merges the outputs.

## Why the output is the same

Each (token, expert) output depends only on that expert's bytes and on the row, not on the arena size or on the other rows. Streamed and resident runs compute the same numbers. On Qwen3.8-Flash-Next oQ2.5e, token ids and logprobs equalled the fully resident run, and speculative decoding on equalled off.

A large prefill chunk whose experts do not fit the arena, on the unfused path, builds that layer's expert tensors for the call and frees them afterwards. Prefill reads every expert it routes to once per chunk and holds one layer's expert stack at a time (about 0.9 GB for Flash-Next), which is most of the time-to-first-token cost.

## What it costs

- **Time to first token** rises from seconds to tens of seconds at partial residency, because a prompt that routes widely reads most expert bytes first.
- **Decode speed** falls with the miss rate: each streamed layer stalls the GPU once, and every miss is a disk read.
- **Disk speed** sets the limit. An internal SSD and an external disk differ.
- **A workload that spreads its routing** across many experts misses more.

An earlier measurement, for scale only: Qwen3.8-Flash-Next oQ2.5e, 1K prompt on an M5, page cache off, checkpoint on a Thunderbolt SSD that reads 1.4 to 3 GB/s.

| Configuration | Decode tok/s | Peak memory |
|---|---|---|
| Resident (`0`) | 48 | 77.6 GiB |
| 75 % resident | 21.5 | 67.7 GiB |
| 50 % resident | 13.2 | 57.3 GiB |
| 100 % preloaded (`1.0`) | 48.9 | not measured |

Prefill TTFT was 3 to 4 s resident and 16 to 28 s streaming.

## Drop rarely used experts (lossy, off by default)

`YUNSHU_ESTREAM_PRUNE_COVERAGE=0.97` keeps, in each layer, the most used experts that together carry 97 % of the profiled routing traffic (at least the router's top-k) and never loads the others. Less memory is needed, so more of the model is resident.

**The output is not the checkpoint's.** Measure the KL divergence first with `scripts/research/bigmoe_kld.py`.

- The coverage is measured on a calibration profile of a few thousand decode tokens. It is not an error rate. Real prompts pick dropped experts several times more often than `1 - value` suggests: on DeepSeek-V4-Flash, `0.99` drops 26 % of the experts and misses about 5 % of prefill picks per layer.
- It needs a routing profile for the checkpoint, shipped beside it or learned by serving it streamed once. Without one the load fails. Hash-routed layers (the first three of DeepSeek-V4) stay whole.
- With the automatic share the kept experts load as full arenas. `YUNSHU_ESTREAM_RESIDENT` then means a share of the kept experts, and `0` disables pruning.
- A pruned session does not update the learned profile, and its prefix-cache files are kept apart from unpruned ones.
- Lower-bit cold experts are not offered: oQ2e checkpoints already store routed experts at MLX's 2-bit floor.

`YUNSHU_ESTREAM_PRUNE_MODE` says what a pick of a dropped expert does:

| Mode | Behaviour |
|---|---|
| `mask` (default) | the router picks the next best kept expert and renormalizes |
| `alias` | the most similar kept expert (by router row) runs at the dropped expert's weight |
| `skip` | the pick adds nothing and its weight is lost |

`YUNSHU_ESTREAM_PRUNE_CRITERION` says which experts survive: `frequency` (default, most picked), `reap` (highest mean router weight times output norm per pick) or `contribution` (that mean times picks). `reap` and `contribution` need a profile with calibrated saliency: run `scripts/research/bigmoe_calibrate.py` (about a million tokens, resumable), then `scripts/research/bigmoe_make_profile.py --calib`. Without it the load fails.
