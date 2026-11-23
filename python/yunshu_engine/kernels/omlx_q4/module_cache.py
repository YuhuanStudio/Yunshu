# SPDX-License-Identifier: Apache-2.0
"""Per-module caches of static decode decisions: the oMLX source, loaded as a separate q4 module."""

from .._variant import load_variant

load_variant(__name__, "omlx", "module_cache", variant="q4")
