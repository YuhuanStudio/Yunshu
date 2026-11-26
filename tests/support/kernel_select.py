"""Test helper: make named ``kernels.select`` impls decline (a rule's answer is forced, every other impl keeps its real rule)."""

from __future__ import annotations

from yunshu_engine.kernels import select


def decline(monkeypatch, op: str, *impls: str) -> None:
    real = select.accepts
    declined = {(op, impl) for impl in impls}

    def accepts(o, impl, *args, **kwargs):
        return False if (o, impl) in declined else real(o, impl, *args, **kwargs)

    monkeypatch.setattr(select, "accepts", accepts)
