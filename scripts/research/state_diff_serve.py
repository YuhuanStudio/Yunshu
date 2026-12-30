"""``yunshu serve`` plus a state snapshotter: touch $SNAP_DIR/<name>.req and the process-global scalars / small containers of
every yunshu / mlx_lm / mlx_vlm module are written to $SNAP_DIR/<name>.json (N-7 leak hunting; run under gpuq)."""

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)
if __name__ == "__main__":
    _hermetic.scrub(in_place=True)

import json
import os
import sys
import threading
import time
import types

SNAP = os.environ["SNAP_DIR"]


def snapshot() -> dict:
    out = {}
    for mod_name, mod in list(sys.modules.items()):
        if (
            not mod_name.startswith(("yunshu_engine", "mlx_lm", "mlx_vlm"))
            or mod is None
        ):
            continue
        for k, v in list(vars(mod).items()):
            if k.startswith("__") or isinstance(
                v, (types.ModuleType, type, types.FunctionType)
            ):
                continue
            key = f"{mod_name}.{k}"
            try:
                if v is None or isinstance(v, (bool, int, float, str)):
                    out[key] = repr(v)[:120]
                elif isinstance(v, (dict, list, set, tuple)) and len(v) <= 40:
                    out[key] = repr(v)[:300]
                elif isinstance(v, (dict, list, set)):
                    out[key] = f"len={len(v)}"
            except Exception:
                pass
    return out


def watch():
    seen = set()
    while True:
        time.sleep(0.2)
        for f in os.listdir(SNAP):
            if f.endswith(".req") and f not in seen:
                seen.add(f)
                data = snapshot()
                tmp = os.path.join(SNAP, f[:-4] + ".tmp")
                with open(tmp, "w") as fh:
                    json.dump(data, fh)
                os.replace(tmp, os.path.join(SNAP, f[:-4] + ".json"))


os.makedirs(SNAP, exist_ok=True)
threading.Thread(target=watch, daemon=True).start()
from yunshu_cli import main  # noqa: E402

sys.argv = ["yunshu", *sys.argv[1:]]
main()
