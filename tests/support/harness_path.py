"""Where the research harness lives, for tests: one place to change when harness files are archived or promoted.

``harness_path("x.py")`` is a file or directory under it; ``use_harness("sub")`` puts that directory on ``sys.path``
(at the front, as every test did before) so ``import tfbench`` style imports work."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "scripts" / "research"


def harness_path(*parts: str) -> Path:
    return HARNESS.joinpath(*parts)


def use_harness(*sub: str) -> Path:
    p = harness_path(*sub)
    if not sys.path or sys.path[0] != str(p):
        sys.path.insert(0, str(p))
    return p


def load_script(name: str, path: Path):
    """Import a script file as a private module: registered in ``sys.modules`` only while it executes (dataclasses
    and pickling look the module up by name), then the previous entry is restored, so a later test that imports the
    same name never gets this copy and the result does not depend on collection order."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    saved = sys.modules.get(name)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        if saved is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = saved
    return mod
