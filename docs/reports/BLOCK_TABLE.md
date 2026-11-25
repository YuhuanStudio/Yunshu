# Per-model block contract numbers (measured 2026-11-25, tree 6a8b8655, M5, ctx 1024)

Source: `yunshu-verify contracts --tree HEAD` captures (`verify-results/contracts/6a8b8655/`), all four rows "holds" against `BLOCK_CONTRACTS.json`.
One row is one decode round (spec modes: one verify round) or one 1024-token prefill.

| model:mode | phase | dispatches | MB | GPU ms | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| qwen2.5-7b-instruct-4bit plain | decode | 599 | 4515 | 8.8 | 9.3 | 105.6 |
| qwen2.5-7b-instruct-4bit plain | prefill | 608 | 14324 | 251.8 | 26.6 | 10.6 |
| qwen3.8-27b-oq4e-mtp dflash | decode | 1455 | 21703 | 51.9 | 41.8 | 80.6 |
| qwen3.8-27b-oq4e-mtp dflash | prefill | 1729 | 55465 | 947.2 | 103.3 | 10.9 |
| qwen3.8-27b-oq4e-mtp mtp | decode | 1983 | 18024 | 44.6 | 37.2 | 83.5 |
| qwen3.8-27b-oq4e-mtp mtp | prefill | 1719 | 55003 | 950.2 | 102.5 | 10.8 |
| qwen3.8-flash-next-oq2.5e-mtp mtp | decode | 1008 | 52169 | 16.6 | 97.9 | 589.7 |
| qwen3.8-flash-next-oq2.5e-mtp mtp | prefill | 6327 | 153604 | 795.1 | 291.9 | 36.7 |

Notes: the roofline share is predicted/GPU time. Flash-Next's 590 % is the MoE byte count: the model counts all expert bytes while a decode round reads
only the routed experts, so the predicted time is an upper bound there (not a measurement problem). 27B prefill is ~11 % of roofline (the NAX prefill
tile is 34 % of GPU time, rms_looped 13 %, add 11 %). Per-block (per layer-kind) splits are not in the capture; only the top-5 GPU kernels per phase are.
