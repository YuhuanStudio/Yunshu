#!/bin/bash
# Loop one test N times on the M3, each run under a hard 150 s backstop; a run that does not finish keeps its output (hang_<i>.txt).
N=${1:-30}
T="tests/unit/test_cpu_gateway_hybrid_e2e.py::test_batched_row_equals_the_row_alone_and_a_dead_end_fails_only_its_row"
for i in $(seq 1 "$N"); do
  python -X faulthandler -m pytest -q -s -p no:cacheprovider -o faulthandler_timeout=60 "$T" > "run_$i.txt" 2>&1 &
  pid=$!
  ( sleep 150; kill -9 "$pid" 2>/dev/null ) &
  guard=$!
  wait "$pid"; rc=$?
  kill "$guard" 2>/dev/null
  if [ "$rc" -ne 0 ]; then echo "HANG-or-FAIL run $i rc=$rc"; cp "run_$i.txt" "hang_$i.txt"; else echo "run $i ok"; fi
done
for f in hang_*.txt; do [ -e "$f" ] && { echo "##### $f"; grep -E "PROBE|batch runner|row failed|POST /v1" "$f" | head -40; tail -120 "$f"; }; done
exit 0
