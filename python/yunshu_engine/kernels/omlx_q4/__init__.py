"""Qwen4 (Flash-Next) kernels vendored from oMLX 125ca681 (Apache-2.0); see THIRD_PARTY_NOTICES.md.

One source per file: ``module_cache``, ``verify_qmm``, ``moe_verify_gather``, ``row_exact_qmv`` and ``gdn_verify_fused`` here are
three-line loaders that run the ``omlx/`` source as a second module with ``VARIANT = "q4"`` (``_variant.load_variant``: own module
state, kernel names suffixed ``_q4``), so the q4 behaviour is that source's own ``VARIANT`` branches and not a copy.

``gdn_prework`` is the one file that stays two sources (tests/unit/test_gdn_prework_trees.py pins this, and
tests/unit/test_gdn_prework_source_parity.py holds the frozen recording of both). They differ in kind, not by a flag: the Qwen3.5
launcher renders its Metal source from ``gdn_qk_eps`` while the q4 one dispatches a different fixed ``_SOURCE``; the q4 file also
owns the Qwen4 prefill / decode / batch-decode / 16-row verify plans, their kernels and constants, which the Qwen3.5 file has
no counterpart for (about 1800 of its 2250 lines). A ``VARIANT`` switch would put one family's plans behind the other's patch
entry point (``apply_qwen35_gdn_prework_patch`` exists in both under different install-registry rows).
"""
# SPDX-License-Identifier: Apache-2.0
