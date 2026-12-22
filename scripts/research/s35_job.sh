#!/bin/sh
# SPEC-35 rerun of one arm on the current tree: s35_job.sh {yunshu|separate}. Cells, then the scripted and SDK turns.
set -eu
ARM=$1
W=$(cd "$(dirname "$0")/../.." && pwd)
S=/Volumes/P5Plus/yunshu-build/tmp/s35
R=/Volumes/P5Plus/yunshu-build/rsi/results/s35-1222
mkdir -p "$S/home" "$R"
export HOME="$S/home" HF_HOME="$S/home/hf" HF_HUB_OFFLINE=1
AUX=""
[ "$ARM" = separate ] && AUX="--aux-base {aux_url}"
TURNS="$S/sdk-venv/bin/python $W/scripts/research/s35_turns.py --base {url} --work {work}/t --label $ARM-r1 $AUX"
rm -f "$R/$ARM-r1.jsonl" "$R/$ARM-r1-turns.jsonl" "$R/$ARM-r1-turns-scripted.jsonl"
cd "$W"
exec ~/Yunshu/.venv/bin/python scripts/research/s35_window.py --arm "$ARM" --round 1 \
  --work "$S/w-$ARM" --out "$R/$ARM-r1.jsonl" --ref "$S/ref.npz" --port 18995 \
  --after "$TURNS --out $R/$ARM-r1-turns-scripted.jsonl --scripted" \
  --after "$TURNS --out $R/$ARM-r1-turns.jsonl"
