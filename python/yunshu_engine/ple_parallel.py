"""Moved to ``yunshu_engine.arch.qwen4.ple_parallel`` (MODV2 A3). This name is the same module object (sys.modules alias)."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module('yunshu_engine.arch.qwen4.ple_parallel')
