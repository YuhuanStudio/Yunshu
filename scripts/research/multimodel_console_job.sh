#!/bin/bash
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
# gpuq job: a multi-model engine (LLM + VLM + embedding + ASR + TTS + image loaded at once) under mixed load on every
# modality while every console page is captured. One phase per tree, so the same load and screenshots can be taken on
# the parent (before) and on the change (after) in one queue slot.
# multimodel_console_job.sh DRIVER_TREE MODELS_DIR OUTDIR PHASE:TREE [PHASE:TREE ...]     (engine port 18990, console 18997)
set -uo pipefail
DRIVER=$1; MODELS=$2; OUT=$3; shift 3
MAIN=$(dirname "$(git -C "$DRIVER" rev-parse --path-format=absolute --git-common-dir)")  # the main checkout owns .venv
PY=${YV_PYTHON:-$MAIN/.venv/bin/python}
[ -x "$PY" ] || { echo "FAIL no python at $PY"; exit 2; }
export PLAYWRIGHT_BROWSERS_PATH=${PLAYWRIGHT_BROWSERS_PATH:-$HOME/Library/Caches/ms-playwright}  # before HOME is redirected
PORT=18990
fail=0
for spec in "$@"; do
  PHASE=${spec%%:*}; TREE=${spec#*:}
  D=$OUT/$PHASE; mkdir -p "$D"
  H=$OUT/home-$PHASE; mkdir -p "$H"
  export HOME=$H YUNSHU_HOME=$H/.yunshu YUNSHU_APC_DISK=0 YUNSHU_DEBUG_ROUTES=1 YUNSHU_AUTH_DISABLED=true \
    YUNSHU_ALLOW_AUTO_LOAD=1 YUNSHU_CONSOLE=0 PYTHONPATH=$TREE/python
  "$PY" -m yunshu_verify.hermetic --keep YUNSHU_ALLOW_AUTO_LOAD --keep YUNSHU_APC_DISK --keep YUNSHU_AUTH_DISABLED --keep YUNSHU_CONSOLE --keep YUNSHU_DEBUG_ROUTES --keep YUNSHU_HOME --keep HOME -- "$PY" -m yunshu_cli serve --models-dir "$MODELS" --port $PORT > "$D/server.log" 2>&1 &
  SRV=$!
  "$PY" "$DRIVER/scripts/research/multimodel_load.py" --engine http://127.0.0.1:$PORT --seconds 1500 --summary "$D/load-progress.json" \
    --llm Qwen3.5-0.8B-MLX-bf16 --vlm gemma-4-e2b-it-4bit --embed Qwen3-Embedding-0.6B \
    --asr whisper-small-mlx --tts Kokoro-82M-bf16 --image Z-Image-Turbo-MLX-4bit > "$D/load.json" 2>&1 &
  LOAD=$!
  echo "[$PHASE] engine $SRV load $LOAD"
  # Streamed to the queue log (one line a minute while waiting, one per page): gpuq kills a job silent for 10 min.
  "$PY" "$DRIVER/scripts/research/multimodel_shots_when_up.py" --tree "$TREE" --out "$D" --tag "$PHASE" --wait-hours 0.3 \
    --warm-s 300 2>&1 | tee "$D/shots.out"
  [ "${PIPESTATUS[0]}" = 0 ] || fail=1
  kill -9 $LOAD $SRV 2>/dev/null; wait $LOAD $SRV 2>/dev/null
  echo "[$PHASE] stopped"
done
[ $fail = 0 ] && echo "complete: true" || echo "FAIL a phase did not finish"
exit $fail
