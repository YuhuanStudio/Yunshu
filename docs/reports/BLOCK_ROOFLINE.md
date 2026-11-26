# Per-block performance contracts

Generated from `python/yunshu_verify/block_contracts.json` by `yunshu-verify blocks --write` (do not edit by hand). One row is one decode round
(`mtp` = the 2-row verify window of an MTP round, `off` = 1-row decode without drafting) or one prefill span (a 2048-token chunk; at 16K / 32K the 4th / 8th chunk,
which attends a non-empty KV). Times are one op per command buffer: attribution time, not the served round time. `roofline %` = predicted / measured, where
predicted prices every dispatch at max(bound bytes / 540 GB/s, 3 us launch floor): 100 = at the byte roofline; a low value is time the bytes do not explain
(compute, latency, serialisation). Bound bytes count an allocated KV buffer whole and, for MoE decode, only the routed experts. Prefill is compute-bound, so
its byte roofline is a floor, not a target. One op per command buffer adds a fixed launch / drain cost (~20 us) to every dispatch, so blocks of many tiny dispatches (norm_residual, sampler, embed) read far from the roofline here while the served round fuses them into few command buffers: read their gap as a dispatch-count cost. roofline % above 100 means the bound-byte range overstates what the kernel touches (an allocated KV or weight range counts whole). Contract tolerance: dispatches and layer counts exact, GPU time +10 % (+30 us), bytes +5 %.

## qwen2.5-7b-instruct-4bit:off:1024 decode (8.8 ms, layers {'attention': 28, 'gdn': 0}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 5 | 0.01 | 0.1 | 307 | 0.57 | 6526.4 |
| attention | 280 | 1.36 | 15.5 | 680 | 1.55 | 114.2 |
| mlp | 112 | 4.03 | 46.0 | 3217 | 6.04 | 149.9 |
| norm_residual | 197 | 3.05 | 34.9 | 3 | 0.59 | 19.3 |
| head | 1 | 0.26 | 3.0 | 307 | 0.57 | 219.1 |
| sampler | 4 | 0.04 | 0.5 | 2 | 0.01 | 28.0 |

## qwen2.5-7b-instruct-4bit:off:1024 prefill (251.7 ms, layers {'attention': 28, 'gdn': 0}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 4 | 0.03 | 0.0 | 319 | 0.59 | 1903.2 |
| attention | 414 | 53.72 | 21.3 | 3609 | 6.77 | 12.6 |
| mlp | 135 | 196.71 | 78.2 | 9564 | 17.71 | 9.0 |
| norm_residual | 55 | 1.24 | 0.5 | 833 | 1.54 | 123.9 |

## qwen2.5-7b-instruct-4bit:off:16384 decode (10.8 ms, layers {'attention': 28, 'gdn': 0}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 5 | 0.01 | 0.1 | 307 | 0.57 | 6850.6 |
| attention | 280 | 3.07 | 28.5 | 2276 | 4.44 | 144.7 |
| mlp | 112 | 4.23 | 39.3 | 3217 | 6.04 | 142.5 |
| norm_residual | 197 | 3.15 | 29.3 | 3 | 0.59 | 18.7 |
| head | 1 | 0.26 | 2.5 | 307 | 0.57 | 215.1 |
| sampler | 4 | 0.04 | 0.4 | 2 | 0.01 | 27.9 |

## qwen2.5-7b-instruct-4bit:off:16384 prefill (778.6 ms, layers {'attention': 28, 'gdn': 0}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| attention | 358 | 188.36 | 24.2 | 7947 | 14.72 | 7.8 |
| mlp | 135 | 585.84 | 75.2 | 15552 | 28.80 | 4.9 |
| norm_residual | 55 | 4.43 | 0.6 | 1660 | 3.07 | 69.4 |

## qwen3.8-27b-oq4e-mtp:mtp:1024 decode (46.0 ms, layers {'attention': 17, 'gdn': 48}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 4 | 0.01 | 0.0 | 715 | 1.33 | 13881.1 |
| attention | 382 | 5.98 | 13.0 | 2812 | 5.94 | 99.2 |
| gdn | 864 | 14.02 | 30.5 | 4133 | 9.22 | 65.8 |
| mlp | 452 | 22.38 | 48.7 | 10105 | 19.46 | 87.0 |
| norm_residual | 264 | 3.05 | 6.6 | 7 | 0.79 | 26.0 |
| head | 4 | 0.45 | 1.0 | 252 | 0.47 | 103.8 |
| sampler | 13 | 0.07 | 0.2 | 1 | 0.04 | 54.9 |

## qwen3.8-27b-oq4e-mtp:mtp:1024 prefill (948.9 ms, layers {'attention': 16, 'gdn': 48}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 4 | 0.04 | 0.0 | 732 | 1.35 | 3661.4 |
| attention | 409 | 181.47 | 19.1 | 12485 | 23.40 | 12.9 |
| gdn | 880 | 447.65 | 47.2 | 28140 | 52.46 | 11.7 |
| mlp | 219 | 195.58 | 20.6 | 10143 | 18.78 | 9.6 |
| norm_residual | 207 | 124.14 | 13.1 | 3504 | 6.49 | 5.2 |

## qwen3.8-27b-oq4e-mtp:mtp:32768 decode (51.2 ms, layers {'attention': 17, 'gdn': 48}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 4 | 0.01 | 0.0 | 715 | 1.33 | 13055.8 |
| attention | 382 | 11.05 | 21.6 | 7283 | 14.17 | 128.3 |
| gdn | 864 | 14.25 | 27.8 | 4231 | 9.32 | 65.4 |
| mlp | 452 | 23.16 | 45.2 | 10105 | 19.46 | 84.0 |
| norm_residual | 264 | 2.30 | 4.5 | 7 | 0.79 | 34.5 |
| head | 4 | 0.37 | 0.7 | 252 | 0.47 | 127.3 |
| sampler | 13 | 0.08 | 0.2 | 1 | 0.04 | 46.3 |

## qwen3.8-27b-oq4e-mtp:mtp:32768 prefill (2382.6 ms, layers {'attention': 16, 'gdn': 48}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 4 | 0.07 | 0.0 | 748 | 1.39 | 2081.6 |
| attention | 443 | 962.16 | 40.4 | 26195 | 48.74 | 5.1 |
| gdn | 784 | 875.40 | 36.7 | 50493 | 93.72 | 10.7 |
| mlp | 219 | 348.95 | 14.6 | 16925 | 31.34 | 9.0 |
| norm_residual | 207 | 196.03 | 8.2 | 7006 | 12.97 | 6.6 |

## qwen3.8-27b-oq4e-mtp:off:1024 decode (42.3 ms, layers {'attention': 16, 'gdn': 48}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 4 | 0.01 | 0.0 | 715 | 1.33 | 16549.8 |
| attention | 450 | 4.42 | 10.5 | 1504 | 3.46 | 78.3 |
| gdn | 682 | 13.10 | 31.0 | 5178 | 10.69 | 81.6 |
| mlp | 256 | 20.48 | 48.5 | 10092 | 18.98 | 92.7 |
| norm_residual | 130 | 2.85 | 6.7 | 7 | 0.39 | 13.7 |
| head | 3 | 1.34 | 3.2 | 716 | 1.33 | 99.7 |
| sampler | 8 | 0.06 | 0.1 | 3 | 0.02 | 40.8 |

## qwen3.8-27b-oq4e-mtp:off:1024 prefill (948.8 ms, layers {'attention': 16, 'gdn': 48}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 4 | 0.03 | 0.0 | 732 | 1.35 | 3929.1 |
| attention | 409 | 181.55 | 19.1 | 12485 | 23.40 | 12.9 |
| gdn | 880 | 448.06 | 47.2 | 28142 | 52.46 | 11.7 |
| mlp | 219 | 195.07 | 20.6 | 10143 | 18.78 | 9.6 |
| norm_residual | 207 | 124.12 | 13.1 | 3504 | 6.49 | 5.2 |

## qwen3.8-27b-oq4e-mtp:off:32768 decode (60.7 ms, layers {'attention': 16, 'gdn': 48}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 4 | 0.01 | 0.0 | 715 | 1.33 | 15969.4 |
| attention | 450 | 22.97 | 37.8 | 12475 | 23.73 | 103.3 |
| gdn | 682 | 13.26 | 21.8 | 5177 | 10.69 | 80.6 |
| mlp | 256 | 20.17 | 33.2 | 10098 | 18.99 | 94.2 |
| norm_residual | 130 | 2.87 | 4.7 | 7 | 0.39 | 13.6 |
| head | 3 | 1.40 | 2.3 | 716 | 1.33 | 95.1 |
| sampler | 8 | 0.06 | 0.1 | 3 | 0.02 | 40.4 |

## qwen3.8-27b-oq4e-mtp:off:32768 prefill (2380.7 ms, layers {'attention': 16, 'gdn': 48}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 4 | 0.06 | 0.0 | 748 | 1.39 | 2372.8 |
| attention | 441 | 960.95 | 40.4 | 25924 | 48.23 | 5.0 |
| gdn | 784 | 874.39 | 36.7 | 50494 | 93.72 | 10.7 |
| mlp | 219 | 349.56 | 14.7 | 16925 | 31.34 | 9.0 |
| norm_residual | 207 | 195.78 | 8.2 | 7006 | 12.97 | 6.6 |

## qwen3.8-flash-next-oq2.5e-mtp:mtp:1024 decode (16.4 ms, layers {'attention': 13, 'gdn': 36}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 42 | 0.06 | 0.3 | 681 | 1.37 | 2460.9 |
| attention | 275 | 3.83 | 23.4 | 2255 | 4.63 | 120.8 |
| gdn | 211 | 5.29 | 32.3 | 2767 | 5.21 | 98.5 |
| moe | 301 | 4.94 | 30.2 | 2418 | 4.65 | 94.0 |
| norm_residual | 106 | 0.77 | 4.7 | 10 | 0.32 | 41.1 |
| head | 16 | 1.32 | 8.1 | 706 | 1.31 | 98.9 |
| sampler | 57 | 0.16 | 1.0 | 10 | 0.17 | 107.0 |

## qwen3.8-flash-next-oq2.5e-mtp:mtp:1024 prefill (798.0 ms, layers {'attention': 6, 'gdn': 13}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 101 | 5.81 | 0.7 | 1587 | 3.14 | 54.0 |
| attention | 1510 | 183.75 | 23.0 | 35377 | 67.30 | 36.6 |
| gdn | 1538 | 213.18 | 26.7 | 39899 | 75.56 | 35.4 |
| moe | 3050 | 392.96 | 49.2 | 76285 | 144.74 | 36.8 |
| norm_residual | 128 | 2.29 | 0.3 | 455 | 1.11 | 48.6 |

## qwen3.8-flash-next-oq2.5e-mtp:mtp:32768 decode (21.1 ms, layers {'attention': 13, 'gdn': 36}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 42 | 0.06 | 0.3 | 681 | 1.37 | 2422.7 |
| attention | 496 | 6.55 | 31.0 | 3648 | 7.74 | 118.1 |
| gdn | 211 | 5.40 | 25.5 | 2767 | 5.21 | 96.5 |
| moe | 301 | 5.09 | 24.1 | 2415 | 4.64 | 91.1 |
| norm_residual | 106 | 0.80 | 3.8 | 11 | 0.32 | 39.8 |
| head | 3 | 1.31 | 6.2 | 683 | 1.27 | 96.6 |
| sampler | 57 | 1.93 | 9.1 | 228 | 0.54 | 27.8 |

## qwen3.8-flash-next-oq2.5e-mtp:mtp:32768 prefill (1379.7 ms, layers {'attention': 6, 'gdn': 13}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 98 | 8.67 | 0.6 | 2417 | 4.66 | 53.8 |
| attention | 1596 | 333.53 | 24.2 | 61208 | 115.19 | 34.5 |
| gdn | 1526 | 369.12 | 26.8 | 67643 | 126.97 | 34.4 |
| moe | 3123 | 663.98 | 48.1 | 128293 | 241.15 | 36.3 |
| norm_residual | 129 | 4.44 | 0.3 | 911 | 1.96 | 44.1 |

## qwen3.8-flash-next-oq2.5e-mtp:off:1024 decode (14.3 ms, layers {'attention': 12, 'gdn': 36}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 103 | 0.19 | 1.4 | 710 | 1.55 | 800.7 |
| attention | 218 | 2.19 | 15.3 | 815 | 1.84 | 84.4 |
| gdn | 211 | 5.18 | 36.2 | 2767 | 5.21 | 100.6 |
| moe | 296 | 4.72 | 33.0 | 1497 | 2.94 | 62.3 |
| norm_residual | 102 | 0.75 | 5.2 | 10 | 0.31 | 41.0 |
| head | 10 | 0.61 | 4.3 | 679 | 1.28 | 209.8 |
| sampler | 9 | 0.67 | 4.7 | 3 | 0.03 | 4.0 |

## qwen3.8-flash-next-oq2.5e-mtp:off:1024 prefill (792.7 ms, layers {'attention': 6, 'gdn': 13}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 101 | 5.86 | 0.7 | 1588 | 3.14 | 53.6 |
| attention | 1510 | 183.16 | 23.1 | 35374 | 67.30 | 36.7 |
| gdn | 1538 | 211.74 | 26.7 | 39896 | 75.56 | 35.7 |
| moe | 3050 | 389.69 | 49.2 | 76280 | 144.74 | 37.1 |
| norm_residual | 128 | 2.23 | 0.3 | 455 | 1.11 | 49.9 |

## qwen3.8-flash-next-oq2.5e-mtp:off:32768 decode (17.7 ms, layers {'attention': 12, 'gdn': 36}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 91 | 0.52 | 3.0 | 889 | 1.85 | 353.0 |
| attention | 422 | 4.72 | 26.7 | 2101 | 4.72 | 100.1 |
| gdn | 211 | 5.39 | 30.5 | 2767 | 5.21 | 96.6 |
| moe | 296 | 4.92 | 27.8 | 1497 | 2.94 | 59.7 |
| norm_residual | 102 | 0.77 | 4.3 | 11 | 0.31 | 39.8 |
| head | 10 | 0.66 | 3.7 | 679 | 1.28 | 194.1 |
| sampler | 9 | 0.72 | 4.1 | 3 | 0.03 | 3.8 |

## qwen3.8-flash-next-oq2.5e-mtp:off:32768 prefill (1377.4 ms, layers {'attention': 6, 'gdn': 13}, commit 380f15da)

| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |
|---|---|---|---|---|---|---|
| embed | 98 | 8.38 | 0.6 | 2416 | 4.66 | 55.7 |
| attention | 1596 | 329.22 | 23.9 | 61204 | 115.19 | 35.0 |
| gdn | 1526 | 363.71 | 26.4 | 67639 | 126.97 | 34.9 |
| moe | 3123 | 671.63 | 48.8 | 128286 | 241.15 | 35.9 |
| norm_residual | 129 | 4.47 | 0.3 | 911 | 1.96 | 43.8 |

## Decode blocks furthest from the roofline (time the byte model does not explain, largest first)

| row | block | GPU ms | predicted ms | gap ms | roofline % |
|---|---|---|---|---|---|
| qwen3.8-27b-oq4e-mtp:mtp:32768 | gdn | 14.25 | 9.32 | 4.92 | 65.4 |
| qwen3.8-27b-oq4e-mtp:mtp:1024 | gdn | 14.02 | 9.22 | 4.80 | 65.8 |
| qwen3.8-27b-oq4e-mtp:mtp:32768 | mlp | 23.16 | 19.46 | 3.71 | 84.0 |
| qwen3.8-27b-oq4e-mtp:mtp:1024 | mlp | 22.38 | 19.46 | 2.92 | 87.0 |
| qwen3.8-27b-oq4e-mtp:off:32768 | gdn | 13.26 | 10.69 | 2.57 | 80.6 |
| qwen2.5-7b-instruct-4bit:off:16384 | norm_residual | 3.15 | 0.59 | 2.56 | 18.7 |
| qwen3.8-27b-oq4e-mtp:off:32768 | norm_residual | 2.87 | 0.39 | 2.48 | 13.6 |
| qwen2.5-7b-instruct-4bit:off:1024 | norm_residual | 3.05 | 0.59 | 2.46 | 19.3 |
| qwen3.8-27b-oq4e-mtp:off:1024 | norm_residual | 2.85 | 0.39 | 2.46 | 13.7 |
| qwen3.8-27b-oq4e-mtp:off:1024 | gdn | 13.10 | 10.69 | 2.41 | 81.6 |
| qwen3.8-27b-oq4e-mtp:mtp:1024 | norm_residual | 3.05 | 0.79 | 2.26 | 26.0 |
| qwen3.8-flash-next-oq2.5e-mtp:off:32768 | moe | 4.92 | 2.94 | 1.98 | 59.7 |
| qwen3.8-flash-next-oq2.5e-mtp:off:1024 | moe | 4.72 | 2.94 | 1.78 | 62.3 |
| qwen3.8-27b-oq4e-mtp:mtp:32768 | norm_residual | 2.30 | 0.79 | 1.51 | 34.5 |
| qwen3.8-27b-oq4e-mtp:off:1024 | mlp | 20.48 | 18.98 | 1.49 | 92.7 |
