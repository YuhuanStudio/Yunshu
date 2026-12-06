#!/bin/sh
# usage: omlx_width_job.sh SNAPSHOT_DIR TAG  (one gpuq job; oMLX venv)
eval "$(PYTHONPATH=python python3 -m yunshu_verify.paths --sh)"
S=$1; OUT=$YVP_BUILD_ROOT/line-qwen4-mtp-out/$2.json
MODEL=$YVP_MODELS_PRIMARY/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
cd "$S" || exit 2
$YVP_BUILD_ROOT/venvs/omlx-dev/bin/python "$S/scripts/research/omlx_width_cost.py" --omlx-src $YVP_BUILD_ROOT/tmp/omlx-study/omlx --model "$MODEL" --out "$OUT" > "$OUT.log" 2>&1
RC=$?
tail -5 "$OUT.log"
exit $RC
