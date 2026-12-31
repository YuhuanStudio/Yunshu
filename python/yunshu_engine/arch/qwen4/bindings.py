"""Private Qwen4 forward with a private Qwen3.5 parent for its shared blocks."""

from __future__ import annotations

from typing import Any

from yunshu_engine.arch.qwen4.family import qwen4_first_module
from yunshu_engine.blocks import owned
from yunshu_engine.kernels.model_bindings import prepare as prepare_parent


def prepare(lm: Any) -> tuple[Any, Any]:
    parent = prepare_parent(lm)
    existing = getattr(lm, "_yunshu_qwen4_verifier", None)
    if existing is not None:
        return existing, parent
    language = qwen4_first_module("language")
    assert language is not None
    base = type(language._QWEN4_BATCH_INVARIANT_FORWARD)
    cls = type(
        base.__name__,
        (base, type(parent)),
        {
            "__module__": base.__module__,
            "__qualname__": base.__qualname__,
            "_yunshu_binding_base": base,
        },
    )
    verifier = cls()
    object.__setattr__(lm, "_yunshu_qwen4_verifier", verifier)
    owned.bind_globals(
        lm,
        {
            "_QWEN4_BATCH_INVARIANT_FORWARD": verifier,
            "_QWEN4_EXACT_SPECULATIVE_VERIFIER": verifier,
        },
    )
    return verifier, parent
