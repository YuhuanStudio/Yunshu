"""LayerPlan data model (MODM DESIGN section 2). Stdlib only; no mlx import."""

from __future__ import annotations

from dataclasses import dataclass

_BLOCKS = ("attention", "mlp", "kv")


@dataclass(frozen=True)
class BlockChoice:
    """One block of a layer. ``unsupported`` is the reason; empty means usable."""

    kind: str
    split_invariant: bool = False
    unsupported: str = ""


@dataclass(frozen=True)
class LayerSpec:
    index: int
    attention: BlockChoice
    mlp: BlockChoice
    kv: BlockChoice

    def blocks(self) -> tuple[tuple[str, BlockChoice], ...]:
        return (("attention", self.attention), ("mlp", self.mlp), ("kv", self.kv))


@dataclass(frozen=True)
class LayerPlan:
    layers: tuple[LayerSpec, ...]

    @property
    def unsupported(self) -> str:
        """First non-empty reason in layer-index order, then block order; "" when plannable."""
        if not self.layers:
            return "no decoder layers"
        for layer in self.layers:
            for block, choice in layer.blocks():
                if choice.unsupported:
                    return f"layer {layer.index} {block}: {choice.unsupported}"
        return ""

    @property
    def split_invariant(self) -> bool:
        if not self.layers:
            return False
        for layer in self.layers:
            for _, choice in layer.blocks():
                if not choice.split_invariant or choice.unsupported:
                    return False
        return True

    @property
    def prefill_alignment(self) -> int:
        return 64 if self.split_invariant else 0

    def atom_grid(self, default: int) -> int:
        """The prefill span atom the layer's own forward uses when the plan is not split invariant. Hook point:
        today every layer runs the driver's atom, so this returns ``default``."""
        return default

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for layer in self.layers:
            for block, choice in layer.blocks():
                key = f"{block}:{choice.kind}"
                out[key] = out.get(key, 0) + 1
        return out

    def kinds(self, block: str) -> frozenset[str]:
        if block not in _BLOCKS:
            raise ValueError(f"unknown block {block!r}; expected one of {_BLOCKS}")
        return frozenset(
            choice.kind
            for layer in self.layers
            for name, choice in layer.blocks()
            if name == block
        )

    def summary(self) -> str:
        text = "layer plan: " + ", ".join(f"{k} x{n}" for k, n in self.counts().items())
        reason = self.unsupported
        if reason:
            text += f"; unsupported: {reason}"
        return text
