"""Block protocol (MODM M-4): the structural contract every attention and MLP block satisfies.

Stdlib and typing only; nothing here imports mlx. A block is chosen by structure, not by family.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import ClassVar, Protocol, Self, runtime_checkable


@dataclass(frozen=True)
class KVSpec:
    kind: str
    n_kv_heads: int | None
    head_dim: int | None
    window: int | None = None
    latent_dim: int | None = None
    compress_ratio: int | None = None
    recurrent: bool = False


@dataclass(frozen=True)
class Invariance:
    split_invariant: bool
    needs: tuple[str, ...] = ()
    alignment: int = 64


@runtime_checkable
class AttentionBlock(Protocol):
    kind: ClassVar[str]
    invariance: ClassVar[Invariance]

    @classmethod
    def bind(cls, module, cfg) -> Self: ...

    def __call__(self, x, spans, lane, cache): ...

    def kv_spec(self) -> KVSpec: ...


@runtime_checkable
class MLPBlock(Protocol):
    kind: ClassVar[str]
    invariance: ClassVar[Invariance]

    @classmethod
    def bind(cls, module, cfg) -> Self: ...

    def __call__(self, x2d, spans, lane): ...


_MISSING = object()


def _member(block_cls, name: str):
    """Look a member up through the MRO, ignoring ``object`` and ``type`` defaults."""
    for klass in block_cls.__mro__:
        if klass is object:
            break
        if name in klass.__dict__:
            return klass.__dict__[name]
    return _MISSING


def _is_attention(block_cls) -> bool:
    call = _member(block_cls, "__call__")
    if callable(call):
        return "cache" in inspect.signature(call).parameters
    return _member(block_cls, "kv_spec") is not _MISSING


def conforms(block_cls) -> list[str]:
    """Return the problems that keep ``block_cls`` from satisfying the block protocol; [] means conformant."""
    problems: list[str] = []
    kind = _member(block_cls, "kind")
    if not isinstance(kind, str):
        problems.append("kind: missing or not a str")
    if not isinstance(_member(block_cls, "invariance"), Invariance):
        problems.append("invariance: missing or not an Invariance")
    bind = _member(block_cls, "bind")
    if not (callable(bind) or isinstance(bind, (classmethod, staticmethod))):
        problems.append("bind: missing or not callable")
    if not callable(_member(block_cls, "__call__")):
        problems.append("__call__: missing")
    if _is_attention(block_cls) and not callable(_member(block_cls, "kv_spec")):
        problems.append("kv_spec: missing")
    return problems
