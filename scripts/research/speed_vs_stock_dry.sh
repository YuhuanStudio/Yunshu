#!/bin/sh
# Dry run of the stock arm for each checkpoint (lazy load, template, tokenizer, stop-id mask; no weights, no generation).
# Every checkpoint is tried; the exit status is nonzero if any failed. Usage: speed_vs_stock_dry.sh OUT_DIR MODEL...
out="$1"; shift
rc=0
here="$(cd "$(dirname "$0")" && pwd)"
for m in "$@"; do
  n="$(echo "$m" | tr '/' '_')"
  echo "== $m"
  "${PYTHON:-python3}" "$here/speed_vs_stock.py" "$m" --out "$out/dry_$n.json" --dry-run-stock || { echo "DRY RUN FAILED: $m"; rc=1; }
done
exit $rc
