#!/bin/bash
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"
YVP_VENVS=${YV_VENVS:-$(dirname "$YVP_MODELS_PRIMARY")/venvs}

set -euo pipefail
cd ${YVP_BUILD_ROOT}/wt-anenative2
export PYTHONPATH=$PWD/python
export TMPDIR=${YVP_BUILD_ROOT}/tmp/anenative2
mkdir -p "$TMPDIR"
nice -n 15 ${YVP_PYTHON} -m pytest tests/unit/test_ane_native.py tests/unit/test_ane_convert.py tests/unit/test_vendor_manifest.py tests/unit/test_path_parity.py -q -p no:cacheprovider
${YVP_VENVS}/anesplit-mlx/bin/python scripts/research/anenative_probe.py --cache ${YVP_BUILD_ROOT}/codex/anenative-cache --mode fp16 "$@"
${YVP_VENVS}/anesplit-mlx/bin/python scripts/research/anenative_probe.py --cache ${YVP_BUILD_ROOT}/codex/anenative-cache --mode int8 "$@"
# precheck runs at submit, not in this job: gpuq submit --precheck '${YVP_BUILD_ROOT}/lead/precheck.sh <tree> tests/unit/test_ane_native.py tests/unit/test_ane_convert.py' -- scripts/research/anenative_pilot.sh
set +e
UV_PROJECT_ENVIRONMENT=${YVP_MAIN_CHECKOUT}/.venv UV_NO_SYNC=1 nice -n 15 just vendor-check --no-fetch > ${YVP_BUILD_ROOT}/codex/anenative-vendor.log 2>&1
vendor_rc=$?
printf '%s\n' "$vendor_rc" > ${YVP_BUILD_ROOT}/codex/anenative-vendor.rc
set -e
printf '{"complete":true,"vendor_check_rc":%s}\n' "$vendor_rc"
