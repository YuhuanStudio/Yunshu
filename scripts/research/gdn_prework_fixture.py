"""Write ``tests/unit/fixtures/gdn_prework_kernels.json``: the frozen recording of the two qwen35_gdn_prework sources (CPU only).

usage: gdn_prework_fixture.py   (run from the repo root with PYTHONPATH=python)"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests" / "support")]

import gdn_prework_record as rec  # noqa: E402


def main() -> None:
    out = {variant: rec.record(module) for variant, module in rec.MODULES.items()}
    path = ROOT / "tests" / "unit" / "fixtures" / "gdn_prework_kernels.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for variant, data in out.items():
        print(
            variant,
            len(data["kernels"]),
            "kernels",
            len(data["constants"]),
            "constants",
            len(data["functions"]),
            "functions",
            len(data["sources"]),
            "sources",
        )


if __name__ == "__main__":
    main()
