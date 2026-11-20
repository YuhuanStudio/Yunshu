"""Q-2: the layer class ``default_layer`` and ``REGISTRY.select`` pick for the same model, side by side.

``python layer_choice_probe.py OUT.json`` loads (engage as the engine does) every tiny checkpoint plus the 27B (lazy: layer
choice reads structure, not weights) and records ``type(default_layer(lm))`` and ``type(REGISTRY.select(model))``. Exit 1 when a
model that the engine's production driver branch serves (``_round_driver_wanted`` true: spec family) differs. Run through gpuq.
``judge`` is the CPU-testable part.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TINY = Path("/Volumes/Micron/models/tiny")
BIG = {"27b": "/Volumes/P5Plus/models/Jundot/Qwen3.8-27B-oQ4e-mtp"}
TINY_FAMILIES = ("qwen35", "flashnext", "generic", "gemma4", "glm5", "dsv4")


def judge(rows: list[dict]) -> list[str]:
    """Names of the models whose default and select class differ and which the production default branch serves."""
    return [r["name"] for r in rows if r["driver_branch"] and r["default"] != r["select"]]


def _row(name: str, model, config: dict) -> dict:
    from yunshu_engine.arch import registry
    from yunshu_engine.round_driver.layer import REGISTRY, default_layer, language_model

    lm = language_model(model)
    return {
        "name": name,
        "model_type": config.get("model_type"),
        "default": type(default_layer(lm)).__name__,
        "select": type(REGISTRY.select(model)).__name__,
        # the production branch without layer= is the spec-family one (vlm_engine use_driver)
        "driver_branch": bool(registry.is_spec_model_type(config.get("model_type"))),
    }


def main(out: str) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import family_isolation_matrix as fim

    rows = []
    for fam in TINY_FAMILIES:
        try:
            model = fim._engage(fam)
            rows.append(_row(f"tiny-{fam}", model, json.loads((TINY / fam / "config.json").read_text())))
        except Exception as exc:  # recorded, never silent
            rows.append({"name": f"tiny-{fam}", "error": repr(exc), "driver_branch": False, "default": "", "select": ""})
    from mlx_vlm.utils import load

    for name, path in BIG.items():
        model, _ = load(path, lazy=True)
        rows.append(_row(name, model, json.loads((Path(path) / "config.json").read_text())))
    bad = judge(rows)
    Path(out).write_text(json.dumps({"rows": rows, "differ": bad, "complete": True}, indent=1))
    for r in rows:
        print(r)
    print("DIFFER:", bad)
    return 1 if bad or any("error" in r for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
