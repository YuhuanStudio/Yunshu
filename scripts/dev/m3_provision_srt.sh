#!/bin/bash
# Install the srt sandbox CLI and a standalone Node (>= 22.12) into the helper Mac's Yunshu checkout
# (.m3-home/srt, git-excluded) so the code-execution tests run there instead of skipping "srt is not available".
# m3run exports YUNSHU_TEST_SRT_BIN=<that dir>/node_modules/.bin when it exists. Nothing outside the checkout is written.
#   scripts/dev/m3_provision_srt.sh      (srt tree: $YVP_BUILD_ROOT/srt; standalone node binary: $YVP_BUILD_ROOT/node-darwin-arm64/node)
set -euo pipefail
eval "$(python3 "$(cd "$(dirname "$0")" && pwd)/../../python/yunshu_verify/paths.py" --sh)"
HOST=${M3_HOST:-$YVP_M3_HOST}; KEY=${M3_KEY:-$HOME/.ssh/yunshu_m3}; REPO=${M3_REPO:-$YVP_M3_REPO}
SRC=${SRT_SRC:-$YVP_BUILD_ROOT/srt}; NODE=${NODE_SRC:-$YVP_BUILD_ROOT/node-darwin-arm64/node}
E=(-e "ssh -i $KEY -o BatchMode=yes")
ssh -i "$KEY" -o BatchMode=yes "$HOST" "mkdir -p '$REPO/.m3-home/srt'"
rsync -a --delete "${E[@]}" "$SRC/node_modules" "$SRC/package.json" "$HOST:$REPO/.m3-home/srt/"
rsync -a "${E[@]}" "$NODE" "$HOST:$REPO/.m3-home/srt/node_modules/.bin/node"
ssh -i "$KEY" -o BatchMode=yes "$HOST" "'$REPO/.m3-home/srt/node_modules/.bin/node' --version"
# the Qwen vocab-only GGUF for the CPU-lane tests (opt-in: pass QWEN_VOCAB_GGUF=<repo>/.m3-home/vocab/ggml-vocab-qwen2.gguf; those tests currently fail on Metal, see HANDOFF)
ssh -i "$KEY" -o BatchMode=yes "$HOST" "mkdir -p '$REPO/.m3-home/vocab'"
rsync -a "${E[@]}" "${VOCAB_SRC:-$YVP_BUILD_ROOT/vocab/ggml-vocab-qwen2.gguf}" "$HOST:$REPO/.m3-home/vocab/"
