#!/bin/bash
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"

set -euo pipefail
cd ${YVP_BUILD_ROOT}/wt-anenative2
export PYTHONPATH=$PWD/python
export TMPDIR=${YVP_BUILD_ROOT}/tmp/anenative2
exec ${YVP_PYTHON} scripts/research/anenative_real_acts.py "$@"
