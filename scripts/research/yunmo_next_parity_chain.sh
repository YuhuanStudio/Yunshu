#!/bin/bash
# On the helper: reference logits (torch CPU) then the port's parity check, default and small attention window.
set -e
M=${1:?model dir}
for w in 0 8; do
  W=""
  [ "$w" != 0 ] && W="--window $w"
  python scripts/research/yunmo_next_ref_logits.py --model "$M" --out ref_w$w.npz $W
  python scripts/research/yunmo_next_parity.py --model "$M" --ref ref_w$w.npz $W
done
