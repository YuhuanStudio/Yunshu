#!/bin/sh
# idle follow-up probe with one server setting: idle_followup_variant.sh MODEL KEY=VALUE [probe args]
m="$1"; kv="$2"; shift 2
eval "$(python3 "$(dirname "$0")/../../python/yunshu_verify/paths.py" --sh)"
exec "$YVP_PYTHON" "$(dirname "$0")/served_idle_followup_probe.py" "$m" --env "$kv" "$@"
