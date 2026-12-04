from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

root = Path(__file__).parents[2] / "scripts/research"
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location(
    "conversation_turns", root / "conversation_turns.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

GIB = 1 << 30


def test_mem_reads_the_ledger_fields():
    out = m.mem(
        {
            "mlx": {"active_bytes": 2 * GIB, "peak_bytes": 3 * GIB},
            "host": {"swap_used_gb": 1.5},
        }
    )
    assert out == {"metal_active_gib": 2.0, "metal_peak_gib": 3.0, "swap_used_gib": 1.5}
