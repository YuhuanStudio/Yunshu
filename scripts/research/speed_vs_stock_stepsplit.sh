#!/bin/sh
# Per-step decode split of a dense Qwen3.5-family target, engine stack vs the model as mlx-vlm ships it, under the metalrt interposer.
# Usage: speed_vs_stock_stepsplit.sh MODEL OUT_DIR   (PYTHON in the environment; run from the repo root through gpuq)
model="$1"; out="$2/stepsplit"; rc=0
eval "$(python3 python/yunshu_verify/paths.py --sh)"   # machine paths: one source
dylib="$YVP_BUILD_ROOT/metalrt/libmetalrt_trace2.dylib"
for arm in engine stock; do
  flag=""; [ "$arm" = stock ] && flag="--stock"
  rm -f "${out}_${arm}.jsonl"
  env DYLD_INSERT_LIBRARIES="$dylib" PYTHONPATH=python "${PYTHON:-python3}" scripts/research/metalrt_step_profile.py dense \
    --model "$model" --rows 1 6 --ctx 1024 --replay $flag --out "${out}_${arm}.jsonl" || { echo "ARM FAILED: $arm"; rc=1; }
done
exit $rc
