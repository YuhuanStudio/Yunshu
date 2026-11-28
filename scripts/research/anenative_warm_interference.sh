#!/bin/bash
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"

set -euo pipefail
cd "${ANENATIVE_ROOT:-${YVP_BUILD_ROOT}/wt-anenative2}"
export PYTHONPATH=$PWD/python TMPDIR=${YVP_BUILD_ROOT}/tmp/anenative2
export TFB_WORK=${YVP_BUILD_ROOT}/snapshot014/corpus TFB_EXACT_PROMPTS=1 TFB_PORT_LAST=18996
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p "$TMPDIR"
nice -n 15 ${YVP_PYTHON} -m pytest tests/unit/test_ane_native_bench.py -q -p no:cacheprovider
exec ${YVP_PYTHON} scripts/research/anenative_warm_interference.py "$@"
