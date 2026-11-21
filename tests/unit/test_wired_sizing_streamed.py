"""A streamed model's arenas count toward the wired-limit sizing (Flash-Next: parameters 5.6 GiB, arenas ~60 GiB)."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine import idle_memory


def _arr(n):
    return SimpleNamespace(nbytes=n)


def test_arena_bytes_are_counted():
    arena = SimpleNamespace(
        arrays={("up_proj", "weight"): _arr(40), ("down_proj", "weight"): _arr(2)}
    )
    layer = SimpleNamespace(switch_mlp=SimpleNamespace(arena=arena))
    plain = SimpleNamespace()
    model = SimpleNamespace(
        parameters=lambda: {"embed": _arr(8)},
        named_modules=lambda: [("layers.0.mlp", layer), ("layers.1.attn", plain)],
    )
    assert idle_memory.model_parameter_bytes(model) == 50
    assert idle_memory.wants_wired_limit(50, 100) is False
    assert idle_memory.wants_wired_limit(idle_memory.model_parameter_bytes(model), 90)
