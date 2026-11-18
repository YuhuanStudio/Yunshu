"""Load one kernel source as a second, separate module (a variant).

A vendored kernel tree (``omlx/``, ``omlx_q4/``) is one source per file. When two trees need the same source with a
different setting, the second copy must not share module state with the first. ``load_variant`` executes the source
as a new module object under the caller's own dotted name, with ``VARIANT`` set before the body runs. Relative imports
in the source resolve against the caller's package, so ``from . import helper`` picks up the caller's sibling.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_KERNELS_DIR = Path(__file__).resolve().parent


def load_variant(
    name: str,
    source_package: str,
    source_module: str,
    *,
    variant: str,
    base_dir: str | Path | None = None,
) -> None:
    """Replace the caller's module ``name`` with a fresh execution of ``<base>/<source_package>/<source_module>.py``.

    ``name`` is the caller's ``__name__``. The new module takes that name and the caller's ``__package__``, and
    ``VARIANT`` is set before the source executes. If the source raises, the caller's module is restored and the
    error propagates.
    """
    base = _KERNELS_DIR if base_dir is None else Path(base_dir)
    path = base / source_package / f"{source_module}.py"
    caller = sys.modules.get(name)
    package = (
        caller.__package__
        if caller is not None and caller.__package__ is not None
        else name.rpartition(".")[0]
    )

    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=None
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot build a module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = package
    module.VARIANT = variant  # type: ignore[attr-defined]

    sys.modules[name] = module
    try:
        code = compile(path.read_text(), str(path), "exec")
        exec(code, module.__dict__)  # noqa: S102  (trusted in-tree kernel source)
    except BaseException:
        if caller is not None:
            sys.modules[name] = caller
        else:
            sys.modules.pop(name, None)
        raise
