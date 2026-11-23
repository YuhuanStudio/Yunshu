#!/bin/bash
# Remove a stale output file, then run the command (scripts that refuse to overwrite their --out). usage: recover_fresh.sh OUT cmd...
set -euo pipefail
OUT=$1; shift
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
exec "$@"
