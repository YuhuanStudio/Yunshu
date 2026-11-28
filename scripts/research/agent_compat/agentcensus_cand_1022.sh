#!/bin/bash
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"

set -euo pipefail
cd ${YVP_BUILD_ROOT}/wt-codex-agentcensus
mkdir -p "$PWD/docs/research/agentcensus/tmp"
export TMPDIR="$PWD/docs/research/agentcensus/tmp" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/python"
export TFB_YUNSHU_SRC="$PWD/python" TFB_PORT_LAST=18996
nice -n 15 ${YVP_PYTHON} -m pytest tests/unit/test_agentcensus_1022.py tests/unit/test_anthropic_thinking_display.py tests/unit/test_coding_agent_api_fixes.py tests/unit/test_agent_compat_stream_check.py -q -p no:cacheprovider
exec ${YVP_PYTHON} scripts/research/agent_compat/census_1022.py --model ${YVP_MODELS_PRIMARY}/Jundot/Qwen3.8-27B-oQ4e-mtp --source "$PWD/python" --out ${YVP_BUILD_ROOT}/codex/agentcensus-cand-1022b
