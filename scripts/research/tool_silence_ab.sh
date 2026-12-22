#!/bin/sh
# Longest silence during a file-writing tool call on Qwen4: integ-1222 before, this checkout after.
set -u
AFTER=$(cd "$(dirname "$0")/../.." && pwd)
BEFORE=/Volumes/P5Plus/yunshu-build/m-api-before
OUT=/Volumes/P5Plus/yunshu-build/rsi/tool-silence
MODEL=/Volumes/P5Plus/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
PY=~/Yunshu/.venv/bin/python
mkdir -p "$OUT/home"
rc=0
for side in before after; do
    if [ $side = before ]; then dir=$BEFORE; else dir=$AFTER; fi
    echo "== $side $(git -C "$dir" rev-parse --short HEAD)"
    (cd "$dir" && HOME="$OUT/home" TOOL_SILENCE_LOG="$OUT/$side.server.log" \
        "$PY" "$AFTER/scripts/research/tool_silence.py" "$MODEL" 18991) || rc=$?
done
exit $rc
