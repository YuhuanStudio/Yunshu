"""MODM: which blocks the layer plan names for a loaded model, and why the dense decode layer would refuse it.

usage: modm_plan_kinds.py MODEL_DIR   (a gpuq job: it loads the model through the engine's own loader)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def main() -> int:
    from yunshu_engine.arch import plan_build
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver import dense

    engine = Engine(sys.argv[1])
    engine.load()
    lm = engine._model.language_model
    plan = plan_build.build_plan(lm, plan_build.text_config(lm))
    print(
        "PLAN",
        plan.summary() if hasattr(plan, "summary") else plan.kinds("attention"),
        flush=True,
    )
    for block in ("attention", "mlp", "kv"):
        print("KINDS", block, sorted(plan.kinds(block)), flush=True)
    print("DENSE", dense.why_not(lm), flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
