# Neural Engine FFN split (`YUNSHU_ANE_FFN_SPLIT=splash`)

An optional speed-up for reading long prompts (prefill) on dense Qwen3.5-family models such as the 27B. It is **lossy**: output differs slightly. It is off by default.

```bash
YUNSHU_ANE_FFN_SPLIT=splash yunshu serve -m <27B checkpoint>
```

Each prompt step's feed-forward block (FFN) is split by channel. The GPU does about three quarters, the Apple Neural Engine (ANE) the rest, at the same time. The GPU adds the ANE's partial result to its own. It is a port of the scheme in [Splash](https://github.com/incoai/splash) 1.4.0 (Apache-2.0; see `THIRD_PARTY_NOTICES.md`).

## What it costs

| | |
|---|---|
| Accuracy | The ANE's part differs from the GPU's by about 2 to 3 % RMS (2.6 to 3.0 % on random rows, 1.8 to 2.6 % on real prompt rows of layers 0 to 63; 0.3 to 1.1 % of the whole FFN output). Outputs and logprobs differ slightly from `off`, and a prefix-cache hit can differ slightly from a cold prefill of the same prompt, because steps below the calibrated floor run on the GPU. The first 32 greedy tokens were identical in every measured run. |
| Memory | about 0.7 GiB more resident memory |
| Start | the Neural Engine program compiles once per macOS build (about 30 s); later starts load it in a few seconds |

## How it works

- The ANE runs a **W8A8** program: int8 weights and int8 activations, both rotated by a block Hadamard transform, with one scale per row or token. The program is compiled through the private `AppleNeuralEngine` client, one function per 128-row step from 512 to 2048 rows. Private selectors are checked at load; if anything is missing the GPU runs alone.
- GPU and ANE share IOSurface memory without a copy. A Metal shared event inside the GPU command stream tells the ANE its inputs are ready, and the GPU waits on the same event for the result.
- The share and the smallest step that takes the split are calibrated on this Mac at first start, and remembered in `YUNSHU_ANE_FFN_CACHE`. A split that later loses to the GPU alone, or any ANE failure, stops the split for the life of the process. The step is restored from a cache snapshot and rerun on the GPU.
- Only single-row prompt steps with enough rows take the split. Decode, speculative verify and short tails run as without it. Prefix-cache states computed with the split are kept apart from GPU-only states.

## Settings

All need a restart.

| Setting | Meaning |
|---|---|
| `YUNSHU_ANE_FFN_SPLIT` | `off` (default) or `splash` |
| `YUNSHU_ANE_FFN_SHARE` | fixed fraction of channels for the ANE; skips calibration |
| `YUNSHU_ANE_FFN_MIN_ROWS` | with a fixed share, the smallest step that splits (512 to 2048, default 512) |
| `YUNSHU_ANE_FFN_CACHE` | where programs and calibration are kept (default `~/.yunshu/ane_cache/ffn`) |
| `YUNSHU_ANE_FFN_TRACE` | log ANE and gap time per step |

## What you gain

Measured on Qwen3.8-27B oQ4e, M5 Max, cold prompt, quiet runs. Medians of 3 interleaved runs (128K: 2).

| Prompt | GPU only | Split, calibrated | Split, share 0.24 from 512 rows |
|---:|---:|---:|---:|
| 1K | 1.012 s | 0.917 s (-9.4 %) | 0.907 s (-10.4 %) |
| 8K | 7.475 s | 6.904 s (-7.6 %) | 6.804 s (-9.0 %) |
| 32K | 32.853 s | 31.013 s (-5.6 %) | 30.476 s (-7.2 %) |
| 128K (earlier run, fixed share) | 190.0 s | | 183.3 s (-3.5 %) |

The gain is a fixed saving per FFN layer, so it shrinks as attention grows with the context. Splash 1.4.0 on the same machine gains 11.4 % at 1K and 10.7 % at 32K from its own split; at 32K both engines reach about the same time.

When a 21K-token request joins one that is decoding, its time to first token drops from 25.07 to 23.42 s (-6.6 %). The running request's decode speed is unchanged.

The scripts `scripts/research/anenative_calibrate.sh`, `anenative_gate1.sh --arm off|splash`, `anenative_conc.sh`, `anenative_real_acts.sh` and `anenative_splash_ref.sh` reproduce these numbers, all through `gpuq`.

## Why there is no lossless version

A Neural Engine share in fp16 with exact weights would keep the arithmetic close to the GPU's, but the ANE runs fp16 matmuls about 3 times slower per channel than the W8A8 program. It could take only about 8 % of the channels, which saves at most 1.6 ms of a 19 ms layer before 2 to 3 ms of hand-off. fp16 on the ANE also has an error floor at the small activations of early layers.

## Calibration rules (for contributors)

The smallest step follows Splash's walk (`minimum_rows`) over each program function's measured split layer against the GPU alone, with two changes. Rows below a function's own rows run padded up to it and may lose up to 10 % (`PADDED_LOSS`). A function that fails the 2 % noise bound is timed again up to three times and the least is kept. Calibration on the measured machine picks a share of 0.21 and a smallest step of 528 to 541 rows; a hand-set share of 0.24 from 512 rows is 1 to 2 points better.

The fixed delay of about 3 ms per layer is not explained. `YUNSHU_ANE_FFN_TRACE` shows the ANE part at 13.1 ms per 2048-row layer at share 0.24, but the trace evaluates each phase and so cannot separate hardware time from hand-off. The runtime uses `evaluateWithModel` with shared events. The real-time, direct and chaining paths of the private client are untried.

The runtime under this feature is described in [native Neural Engine runtime](ANE_NATIVE.md).
