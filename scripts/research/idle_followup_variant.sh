#!/bin/sh
# idle follow-up probe with one server setting: idle_followup_variant.sh MODEL KEY=VALUE [probe args]
m="$1"; kv="$2"; shift 2
exec /Users/yuhuan/Documents/YuhuanStudio/Yunshu/.venv/bin/python "$(dirname "$0")/served_idle_followup_probe.py" "$m" --env "$kv" "$@"
