"""Moved to ``yunshu_engine.arch.qwen4.kernels.qwen4_qsa`` (MODV2 A3). Same package and submodule objects (sys.modules alias)."""

import importlib
import pkgutil
import sys

_pkg = importlib.import_module('yunshu_engine.arch.qwen4.kernels.qwen4_qsa')
for _m in pkgutil.walk_packages(_pkg.__path__, _pkg.__name__ + '.'):
    sys.modules['yunshu_engine.kernels.qwen4_qsa' + _m.name[len(_pkg.__name__):]] = importlib.import_module(_m.name)
sys.modules[__name__] = _pkg
