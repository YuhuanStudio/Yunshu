# Cross-engine gap table

`scripts/research/gaptable.py` measures Yunshu against other engines, to find where it is behind. It needs an installation manifest that gives, for each engine, the exact release version, commit id, artifact SHA256, binary path and launch recipe.

Prepare and inspect a plan without starting a server:

```bash
python scripts/research/gaptable.py plan --manifest /path/manifest.json \
  --src /path/to/final-main --out /path/to/results/final
```

The maintainer starts the full run only after the final merges:

```bash
ROOT=/path/to/final-main OUT=/path/to/results/final \
  MANIFEST=/path/manifest.json scripts/research/gaptable_full.sh
```

The shell driver submits one timing job per cell (`--quiet`, priority 1), checks it every 60 seconds and stops on a failure. The plan records the main commit, and the run refuses a changed HEAD. Do not edit the source tree while it measures.

## What it measures

- Code and prose at 1K, 32K and 128K: cold decode and TTFT.
- At 32K: warm and follow-up TTFT.
- Eight concurrent independent 1K prompts: aggregate tokens per second, per-request decode speed and TTFT.
- A separate Splash `--disable-ane` arm.

Repetition order rotates between engines. Decode asks for 512 output tokens and concurrency for 256 per request. Idle memory is sampled without waiting, so the table says nothing about memory after an idle interval. An early stop is an error. Aggregate throughput includes prefill and queueing; per-request decode speed starts at the request's own first token.

## Rules for a fair table

- Every server runs inside `gpuq`, on ports 18990 to 18996, with its own throwaway home. The driver removes homes, caches and logs after each cell and keeps a log tail for a failure.
- Keep the old installations.
- A public comparison uses current main, the latest competitor releases, at least three interleaved repetitions, and shows checkpoint and quantization on every row. A different quantization is a different sample. One repetition proves only that the engine and parser run.
- A recipe may need a `startup_ready_regex`: Kapitsa must finish compiling its Neural Engine programs before measured requests, even though HTTP answers earlier.
- TensorFold needs `--parallel 1` for single-request cells. Its automatic eight streams at a large context can reserve all prefix-cache memory and produce `cached_tokens=0`.
- Each cell's context window is the prompt length plus 4096, which llama.cpp reserves per slot.
- Cache counts come from `usage.prompt_tokens_details.cached_tokens`. A missing count stays unknown and an invalid one fails. Warm or follow-up cells at 32K that miss the cache are rejected, not reported as warm.
