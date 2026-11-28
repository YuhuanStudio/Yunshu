#!/bin/bash
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"
YVP_VENVS=${YV_VENVS:-$(dirname "$YVP_MODELS_PRIMARY")/venvs}

set -euo pipefail
cd ${YVP_BUILD_ROOT}/wt-anenative2
export PYTHONPATH=$PWD/python TMPDIR=${YVP_BUILD_ROOT}/tmp/anenative2
mkdir -p "$TMPDIR"
nice -n 15 ${YVP_PYTHON} -m pytest tests/unit/test_ane_native_bench.py -q -p no:cacheprovider
exec ${YVP_VENVS}/anesplit-mlx/bin/python scripts/research/anenative_coreml_plan.py --out ${YVP_BUILD_ROOT}/codex/anenative-coreml-plan.json --packages \
 ${YVP_BUILD_ROOT}/codex/anenative-conc-pilot-cache/l40-c17408-r128-fp16.mlpackage \
 ${YVP_BUILD_ROOT}/codex/anenative-matrix-cache/l40-c17408-r128-int8-h6.mlpackage \
 ${YVP_BUILD_ROOT}/codex/anenative-matrix-cache/l40-c2176-r1024-fp16-h6.mlpackage \
 ${YVP_BUILD_ROOT}/codex/anenative-matrix-cache/l40-c4352-r1024-int8-h6.mlpackage
