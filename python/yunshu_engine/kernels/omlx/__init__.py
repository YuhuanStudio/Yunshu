"""Moved to ``yunshu_engine.arch.qwen35.kernels.omlx`` (MODV2 A4). Same package and submodule objects (sys.modules alias)."""

import importlib
import pkgutil
import sys

_pkg = importlib.import_module('yunshu_engine.arch.qwen35.kernels.omlx')
for _m in pkgutil.walk_packages(_pkg.__path__, _pkg.__name__ + '.'):
    sys.modules['yunshu_engine.kernels.omlx' + _m.name[len(_pkg.__name__):]] = importlib.import_module(_m.name)
sys.modules[__name__] = _pkg
