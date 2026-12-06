#!/bin/bash
# Run the unit suite once per pytest-xdist setting and print one summary line each (wall seconds, pass/fail line).
#   scripts/dev/m3run --committed -- bash scripts/dev/m3_nsweep.sh "-n 8" "-n 12" "-n 12 --dist worksteal"
# Exits non-zero when any setting's run fails, so m3run reports NOT-A-PASS instead of PASS.
status=0
for cfg in "$@"; do
  s=$(date +%s)
  python -m pytest -q $cfg tests/unit -p no:cacheprovider --durations=30 > "$TMPDIR/sweep.out" 2>&1 || status=1
  e=$(date +%s)
  echo "SWEEP [$cfg] wall=$((e - s))s load=$(uptime | sed 's/.*averages: //') :: $(tail -1 "$TMPDIR/sweep.out")"
  grep -E "^[0-9.]+s (call|setup|teardown)" "$TMPDIR/sweep.out" | head -30 | sed "s/^/DUR[$cfg] /"
  grep -E "^(FAILED|ERROR)" "$TMPDIR/sweep.out" | head -20 | sed "s/^/FAIL[$cfg] /"
done
exit $status
