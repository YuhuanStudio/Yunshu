"""Group-sum table cleanup of the verify kernels (shared by the packed and Flash-Next adapters)."""

from __future__ import annotations


def clear_group_sums() -> None:
    """Drop the verify kernels' per-forward group-sum tables (thread-local, keyed by array).

    The packed / Flash-Next layers register every GDN block output there; only the tree-verify
    paths used to clear it, so each decode step of a driver row left its 48 layers' outputs (and
    the Metal buffers behind them) alive: ~1600 arrays per second for the life of the server."""
    from yunshu_engine.kernels.omlx import qwen35_verify_qmm as q35
    from yunshu_engine.kernels.omlx_q4 import qwen35_verify_qmm as q4

    q35.clear_group_sums()
    q4.clear_group_sums()  # type: ignore[attr-defined]  # variant module is loaded at runtime
