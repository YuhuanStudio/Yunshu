# MoE expert streaming (`YUNSHU_ESTREAM_RESIDENT`, experimental)

Expert streaming keeps only part of a mixture-of-experts model's routed experts in memory and reads the
rest from the checkpoint's safetensors files when the router picks them. It trades decode and prefill
speed for resident memory. It is off by default.

```
YUNSHU_ESTREAM_RESIDENT=0.5 yunshu serve -m <MoE checkpoint>
```

## What it does

- **Per-layer slot arena.** Each MoE layer's stacked expert tensors (`switch_mlp.gate_proj / up_proj /
  down_proj`, weight, scales, biases) are replaced by an arena of `S` slots with the same layout. The
  arena holds the resident share of that layer's experts; an expert -> slot table and an LRU order decide
  what stays.
- **Misses are read on demand.** Before a layer runs, the routed expert ids are read back to the host (one
  sync per layer). Experts not in the arena are read with `pread` from the checkpoint's own files into free
  or evicted slots (`F_NOCACHE`, so the pages are not kept in the buffer cache). The unchanged `SwitchGLU`
  then runs on the slot ids. A layer that routes to more distinct experts than the arena holds runs in
  groups and merges the per-pair outputs.
- **Optional pack step.** `yunshu_engine.expert_stream.pack(model_dir)` rewrites each layer's experts into
  `<model>/estream-pack/layer_N.bin` with one contiguous record per expert, plus `manifest.json`. A miss is
  then one read per expert instead of one read per tensor. It is offline and lossless, and it is a second copy
  of the expert bytes on disk (the original safetensors stay). With a manifest present, the loader checks file
  sizes and tensor names against the checkpoint and raises if they differ (re-run the pack); without one, the
  per-tensor reads are used.

## The setting

`YUNSHU_ESTREAM_RESIDENT` is a fraction of each layer's experts kept resident.

| Value | Meaning |
|---|---|
| `0` (default) | Off. All experts are loaded as before. |
| `0 < x < 1` | Streaming with `round(x * E)` slots per layer (E = experts in the layer). Misses are read from disk. |
| `1.0` (or more, clamped) | Streaming path with a full arena. Every expert is read once at load, and calls then need no host sync. |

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

Qwen3.8-Flash-Next oQ2.5e on an M5, 1K prompt, page cache off, checkpoint on the P5Plus external SSD.

| Configuration | Decode tok/s | Peak memory |
|---|---|---|
| Resident (setting 0) | 48 | 77.6 GiB |
| 75% resident | 21.5 | 67.7 GiB |
| 50% resident | 13.2 | 57.3 GiB |
| 100% preloaded (`1.0`) | 48.9 | not measured |

Prefill TTFT: 3-4 s resident, 16-28 s with streaming. Prefill reads every expert the prompt routes to, so its
cost depends on disk bandwidth, not on the decode hit rate. Reading speed depends on the disk: the P5Plus measured 1.4-3 GB/s; packed records halve
the read time compared with per-tensor reads. Numbers from other disks, other prompts or other checkpoints
are not implied.

## Limitations

- **Time to first token.** A prompt that routes to most experts of every layer reads most of the expert
  bytes before its first token, so TTFT rises from seconds to tens of seconds at partial residency.
- **Per-layer host sync.** Every streamed layer reads its routed ids back to the host, which stalls the
  GPU pipeline. Decode speed falls with the miss rate.
- **Disk bandwidth.** Decode speed is set by how many misses a token causes times the disk's read rate.
  An internal SSD or a slower external disk will be slower than the numbers above.
- **Experimental.** The default stays 0 until the decision criteria in the settings registry are met.
  The arena keeps only the experts the workload recently used (LRU); a workload that spreads its routing
  across many experts will miss more.
