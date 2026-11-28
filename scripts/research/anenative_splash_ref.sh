#!/bin/bash
# Splash 1.4.0 cold TTFT with its ANE split on (splash-latest) or off (splash-noane), via gaptable.
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"

set -euo pipefail
ENGINE=${1:?engine}; CTX=${2:?ctx}; REP=${3:?rep}
export TMPDIR=${YVP_BUILD_ROOT}/tmp/anenative2
exec ${YVP_PYTHON} ${YVP_BUILD_ROOT}/wt-final-0152c4bb/scripts/research/gaptable.py run \
  --manifest ${YVP_BUILD_ROOT}/lead/gaptable-0152c4bb/manifest.json \
  --out ${YVP_BUILD_ROOT}/codex/anenative-splash-ref --src ${YVP_BUILD_ROOT}/wt-final-0152c4bb \
  --engine "$ENGINE" --rep "$REP" --part decode --ctx "$CTX" --kind prose
