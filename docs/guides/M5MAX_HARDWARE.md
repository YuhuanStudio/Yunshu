# M5 Max hardware map

What each hardware unit of an M5 Max (40-core GPU, 128 GB) delivers when measured, what Yunshu uses of it, and which ideas survive a roofline check. A roofline is the speed limit set by memory bandwidth or compute.

These are probes of one machine and one software state (macOS 27, MLX 0.32.2), as medians. They are not statements about current dependencies or release speed. For release numbers see [Benchmarks](../../frontend/docs/guides/benchmarks.mdx). The probe scripts are in `scripts/research/hw/`, each writes JSONL, and all GPU, ANE and heavy-CPU runs were under the shared GPU lock, because the units share one memory system.

## Capability table

| Unit | Measured peak | Used by Yunshu | Gap |
|---|---|---|---|
| Memory bandwidth (spec 614 GB/s) | GPU read 560 GB/s, copy 530, write 450; 1 to 64 MB buffers re-read at 500 to 850 GB/s; CPU read 37 GB/s, copy 140 GB/s | a decode step streams 15.7 GB of weights | stock decode reads 507 GB/s: the floor is 28 ms and the step took 31 ms |
| GPU tensor units (NAX) | 65 TFLOPS half / bf16, 119 TOPS int8 (raw); MLX dense bf16 62 TFLOPS, 4-bit quantized matmul 58 TFLOPS from M=512 | NAX quantized matmul for prefill, NAX-packed 4-bit kernel for decode and verify | prefill at about 750 tok/s is 40 TFLOPS, 65 % of the matmul peak; the int8 tensor path is unused |
| GPU launch and sync | eval round trip 105 to 150 us; dependent kernels inside one eval 2 to 4 us each; encode 1 us per op | a decode step has about 2,500 graph nodes | launch cost is not the limit |
| Neural Engine (ANE) | a 39-op 27B block at hidden 5120: 6.4 ms (64 tokens), 118 ms fp16 or 31 ms 4-bit (512), 63 ms 4-bit (1,024) | embedding and rerank (`YUNSHU_AUX_PLACEMENT`) and an optional FFN split of prefill (`YUNSHU_ANE_FFN_SPLIT`), both off by default | see [ANE beside the GPU](#ane-beside-the-gpu) |
| CPU (6 super and 12 performance cores) | Accelerate sgemm 2.5 to 2.7 TFLOPS fp32 (M >= 128), 28 GB/s at M=2 to 8, 265 GB/s at M=1 | detokenizing, grammar, sampling glue | nothing in decode is CPU-bound |
| Wired memory | default wired limit 124.5 GB | the limit is raised to the recommended working set while generating | no gain measured |
| Power | AC power, no thermal or performance warning | none | nothing to gain |

## Memory

Read bandwidth saturates above about 1 GB (533 GB/s at 1 GB, 560 at 8 GB). A 27B decode step reads about 15.7 GB, so the read alone needs 28 ms; stock mlx-vlm took 31.05 ms (507 GB/s). The packed 4-bit kernel reached 415 to 466 GB/s on the large MLP shapes, 130 to 140 GB/s on the 5120 x 1024 K/V projections (2.9 MB each, dominated by launch and tail) and 270 GB/s at 6144 x 5120. The small GDN input projections take 11 to 16 us each for 0.1 MB.

Buffers up to about 64 MB are re-read from the system cache at 500 GB/s or more. A one or two layer microbenchmark therefore looks faster than a whole step: cycle through all layers' weights when timing.

Decode speed is at most bandwidth divided by bytes per token: 560 / 15.7 = 35.7 tok/s. Only fewer bytes (more accepted tokens per read, fewer bits) or rows sharing a read change that.

## GPU compute

Dense matmul on the NAX path reaches 62 TFLOPS in bf16 / fp16 at 4096 squared (fp32 30 to 37, without NAX 15.6). A 4-bit quantized matmul reaches 58 TFLOPS from M=512. Up to M=4 it is limited by reading weights (550 GB/s); at M=8 the stock kernel drops to 180 to 260 GB/s (a kernel switch); at M=16 to 32 the NAX kernel is at 300 to 400 GB/s; past about M=64 it is compute-bound.

The crossover for 4-bit weights is about 58 rows. Verification at 2 to 8 rows is far below it, so one weight read serves up to about 50 rows for free. That is why speculative and multi-row decoding pay. An int8-activation path (W4A8 or W8A8) could double compute-bound prefill at a quantization-quality cost.

## Launch and sync

`MLX_MAX_OPS_PER_BUFFER` (4 to 400), `MLX_MAX_MB_PER_BUFFER` and `MLX_METAL_FAST_SYNCH` changed neither microbenchmarks nor a 64-layer decode proxy (22.3 ms in every setting). A real 27B decode step built about 2,480 graph nodes (497 quantized matmuls, 80 custom kernels) in 1.7 ms of CPU time, which pipelines behind the previous step's GPU work.

Replacing every quantized matmul with a stub took a step from 31.1 to 6.8 ms, stubbing the GDN kernel saved 1.0 ms and attention 0.6 ms at 512 tokens of context. `mx.compile` on a Qwen3.5 layer saved about 2 % on the GDN layer and nothing on attention or MLP. MLX has no indirect command buffers or graph replay. About 3 ms above the 28 ms floor could go to fewer dispatches, at most 10 %.

## CPU

Sampling over a 248,320-token vocabulary: argmax 76 us, top-50 1.4 ms, softmax 0.33 ms, full sort 2.8 ms per row (16 rows: 1.2, 19, 5 and 44 ms). A thread hand-off is 7 us. CPU memory traffic slows the GPU: a gemv loop on one core cost GPU decode 22 %, on four cores 23 %, two SME matmul threads 7 %. So sampling on the CPU is cheap for one row, too slow for sort or top-k over 16 rows, and the CPU cannot draft usefully (a drafter block reads 300 MB or more).

## Wired memory and power

The wired limit does not change step time or page faults on a 128 GB machine: median 31.24 against 31.25 ms with and without the maximum, and zero major faults. Setting the cache limit to 0 made decode slower. It matters only where a model approaches the working set.

Eight-second decode loops held 22.3 ms (p95 22.5 ms) with no visible throttling. If a long session drifts, High Power mode in System Settings is the user's choice; `scripts/research/hw/decode_proxy_step.py` measures before and after.

## Prefill beside decoding

Two GPU command queues do not overlap prefill and decode. With them (`gpu_stream_overlap.py`), decode ran at 34 % of its solo rate against a 128-token prefill chunk, 21 % against 512 and 8 % against 2,048. Alternating on one queue keeps decode steps normal (22.8 ms), but each token then waits for a whole chunk (decode rate 0.77, 0.35 and 0.12 for those sizes). Both fill every core and share the tensor units.

On the 27B round driver with one row decoding at 129 tok/s and an 8K prompt arriving:

| Prefill chunk | Decode during prefill | Prompt TTFT alone | Beside decode | Worst decode gap |
|---|---|---|---|---|
| 512 | 6.4 tok/s | 10.9 s | 12.1 s | 780 ms |
| 128 | 24.2 tok/s | 11.0 s | 15.5 s | 255 ms |

Smaller chunks gave 3.8 times the decode rate for a 28 % longer TTFT of the arriving prompt. The prompt's tokens were identical in all cases. The setting that controlled this chunk was later removed with that driver.

## ANE beside the GPU

The ANE ran the whole 27B-shaped block for fp16, int8 and 4-bit palettized weights (int4 linear-quantized fell back to the GPU; built with coremltools in an isolated venv, not the serving path).

| Workload (hidden 5120) | Tokens | fp16 | int8 | 4-bit palettized |
|---|---|---|---|---|
| 5120 x 17408 linear | 1 to 16 | 1.3 to 1.4 ms | 1.3 to 1.4 | 0.77 to 1.1 |
| drafter-sized block | 8 | 4.2 | 3.2 | 2.2 |
| 5 such blocks | 8 | 27.6 (CPU fallback) | 15.6 | 11.0 |
| 27B-shaped block | 256 | 61 | 31 | 15.9 |
| 27B-shaped block | 512 | 119 | | 31 |
| 27B-shaped block | 1,024 | 235 | 121 | 64 |

It is not free bandwidth. The ANE keeps about 98 % of its rate while the GPU decodes, but it takes 11 to 23 % of the GPU's decode rate because every call streams its weights (170 to 1,500 MB) from memory. At prefill sizes, a 4-bit block cost GPU decode 8 to 11 % and ran at about 16K tok/s per layer, which is about 250 tok/s for a 64-layer model, a third of the idle GPU's 750. The one case where it helps is a long prompt arriving while another request streams.

## Ideas checked

| Idea | Outcome |
|---|---|
| Smaller prefill chunks while a request streams | measured as above; the setting was removed with its driver |
| Keep decode kernels at the bandwidth line | small projections are 5 to 10 % of bytes but about 25 % of projection time; fusing them is worth about 3 to 8 % of decode |
| Wider verify and multi-row decode | one read serves up to about 58 rows; the ceiling is acceptance (MTP block 6: 88 tok/s against 32 plain) |
| Int8-activation prefill | up to about 25 % TTFT, lossy, only as a user option |
| Batched sequence mixers for multi-row | about 5 % of an 8-row step |
| ANE prefill beside decode | narrow, lossy, very high effort |
| Sampling on the CPU | no action: argmax is hidden, top-k and sort stay on the GPU |

Dropped, with the reason:

- **Drafter on the ANE overlapped with GPU verify.** A round's drafts depend on the previous round's tokens, and the ANE call takes decode bandwidth.
- **`mx.compile` on decode layers.** At most 2 %, because the graph is already fused where it matters.
- **CPU drafting or sampling overlap.** Too slow to read weights, and its traffic slows the GPU.
- **Wired-memory tuning, op-per-buffer limits, fast synch, High Power mode.** No effect measured.
- **A second command queue for prefill.** The two queues time-share the GPU with no priority.
