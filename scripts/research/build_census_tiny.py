"""Write the census tiny checkpoint of one architecture to a directory (a model the step probe can load): ``build_census_tiny.py TYPE OUT_DIR``.

The binding census builds these in a temporary directory; this keeps one on disk so a gpuq probe (``generic_rows_step_probe.py``) can run on a
sparse-MoE or other architecture no real checkpoint on disk covers. Exits nonzero when the type cannot be built (no checkpoint written)."""

from __future__ import annotations

import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    model_type, out = argv[0], Path(argv[1])
    from tests.support import zeroadapt_census as census

    try:
        why = census.build(model_type, out)
    except Exception as exc:  # noqa: BLE001 - a type that cannot be built is a nonzero exit, not a traceback
        why = f"{type(exc).__name__}: {exc}"
    if why is not None:
        print(f"cannot build {model_type}: {why}", file=sys.stderr)
        return 1
    if not any(out.glob("*.safetensors")):
        print(f"built {model_type} but {out} has no safetensors", file=sys.stderr)
        return 1
    print(f"built {model_type} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
