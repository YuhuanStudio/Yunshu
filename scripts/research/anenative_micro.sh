#!/bin/bash
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"
YVP_VENVS=${YV_VENVS:-$(dirname "$YVP_MODELS_PRIMARY")/venvs}

set -euo pipefail
cd ${YVP_BUILD_ROOT}/wt-anenative2
export PYTHONPATH=$PWD/python
export TMPDIR=${YVP_BUILD_ROOT}/tmp/anenative2
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p "$TMPDIR"
nice -n 15 ${YVP_PYTHON} -m pytest tests/unit/test_ane_native.py tests/unit/test_ane_convert.py -q -p no:cacheprovider
exec ${YVP_VENVS}/anesplit-mlx/bin/python scripts/research/anenative_micro.py "$@"
