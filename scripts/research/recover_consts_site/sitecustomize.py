"""Override module constants in every Python process that has this directory on PYTHONPATH (RECOVER sweeps).

YUNSHU_RECOVER_CONSTS="pkg.mod.NAME=value;pkg.mod2.NAME2=value" (value: a Python literal). The override is applied
right after the named module finishes importing, before anything else reads it, and logged to stderr as
``RECOVER_CONSTS applied pkg.mod.NAME=value``. A missing constant is an error, never a silent no-op.
"""

from __future__ import annotations

import ast
import importlib.abc
import importlib.machinery
import os
import sys


def parse_spec(spec: str) -> list[tuple[str, str, object]]:
    out = []
    for item in filter(None, (s.strip() for s in spec.split(";"))):
        target, _, raw = item.partition("=")
        module, _, name = target.rpartition(".")
        if not module or not name or not raw:
            raise ValueError(f"bad override {item!r}")
        out.append((module, name, ast.literal_eval(raw)))
    return out


def apply_overrides(mod, overrides, log=None) -> None:
    log = log or sys.stderr
    for module, name, value in overrides:
        if module != mod.__name__:
            continue
        if not hasattr(mod, name):
            raise AttributeError(f"{module} has no constant {name}")
        setattr(mod, name, value)
        print(f"RECOVER_CONSTS applied {module}.{name}={value!r}", file=log, flush=True)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, overrides):
        self.inner, self.overrides = inner, overrides

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        apply_overrides(module, self.overrides)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, overrides):
        self.overrides = overrides
        self.names = {m for m, _, _ in overrides}

    def find_spec(self, fullname, path, target=None):
        if fullname not in self.names:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader, self.overrides)
        return spec


def install(env_value: str | None) -> None:
    if env_value:
        sys.meta_path.insert(0, _Finder(parse_spec(env_value)))


install(os.environ.get("YUNSHU_RECOVER_CONSTS"))
