#!/bin/sh
# usage: mtp_width_job.sh SNAPSHOT_DIR OUT_JSON  (one gpuq job)
eval "$(PYTHONPATH=python python3 -m yunshu_verify.paths --sh)"
S=$1; OUT=$YVP_BUILD_ROOT/line-qwen4-mtp-out/$2.json
MODEL=$YVP_MODELS_PRIMARY/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
cd "$S" || exit 2
PYTHONPATH="$S/python" $YVP_PYTHON "$S/scripts/research/mtp_width_cost.py" "$MODEL" "$OUT" "${3:-0}" > "$OUT.log" 2>&1
RC=$?
tail -5 "$OUT.log"
exit $RC
