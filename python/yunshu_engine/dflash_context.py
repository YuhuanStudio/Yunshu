"""Moved to ``yunshu_engine.arch.qwen35.dflash_context`` (MODV2 A4). This name is the same module object (sys.modules alias)."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module('yunshu_engine.arch.qwen35.dflash_context')
