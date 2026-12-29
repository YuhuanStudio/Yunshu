"""One tile predicate and one int8 slot write (F12 audit item 6): ``ragged_attention.tile_for`` decides the token-tile kernel
for the lane attention, the block attention and the decode batch alike, and ``kv.write_int8_rows`` is the only int8 slot write."""

import inspect

import mlx.core as mx
import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.blocks import kv  # noqa: E402
from yunshu_engine.kernels import ragged_attention as ra  # noqa: E402
from yunshu_engine.round_driver import batch  # noqa: E402


@pytest.mark.parametrize(
    "head_dim,group,ready,want",
    [
        (256, 8, True, True),
        (256, 4, True, True),
        (256, 9, True, False),
        (128, 4, True, False),
        (256, 8, False, False),
    ],
)
def test_tile_for(monkeypatch, head_dim, group, ready, want):
    monkeypatch.setattr(ra, "tile_ready", lambda: ready)
    assert ra.tile_for(head_dim, group) is want


def test_no_inline_tile_predicate_remains():
    # source-scan: structure guard, the head-dim / group predicate lives only in ragged_attention.tile_for (no inline copy)
    for module in (kv, batch):
        src = inspect.getsource(module)
        assert (
            "<= 8 and tile_ready()" not in src and "<= 8 and ra.tile_ready()" not in src
        )
        assert "tile_serves(" in src


def _attention(head_dim, heads, kv_heads):
    from types import SimpleNamespace

    q = mx.ones((1, heads, 2, head_dim), dtype=mx.bfloat16)
    k = mx.ones((1, kv_heads, 2, head_dim), dtype=mx.bfloat16)
    v = mx.ones((1, kv_heads, 2, head_dim), dtype=mx.bfloat16)
    return SimpleNamespace(
        q_proj=lambda x: x,
        k_proj=lambda x: x,
        v_proj=lambda x: x,
        _prepare_projected_qkv=lambda *a: (
            q,
            k,
            v,
            mx.zeros((1, 2, heads * head_dim)),
            None,
        ),
        scale=0.5,
        o_proj=lambda x: x,
    )


def _spy_decode(monkeypatch, record):
    real = ra.ragged_decode_attention

    def spy(*args, **kwargs):
        record.append(kwargs.get("impl"))
        return real(*args, **kwargs)

    monkeypatch.setattr(ra, "ragged_decode_attention", spy)


@pytest.mark.parametrize("kv_format", ["bf16", "int8"])
def test_one_int8_slot_write(monkeypatch, kv_format):
    """The decode batch quantizes the new keys once per layer call (``kv.write_int8_rows``) and never in bf16 mode."""
    quantized = []
    real = ra.quantize_kv_pair
    monkeypatch.setattr(
        ra, "quantize_kv_pair", lambda k, v: quantized.append(1) or real(k, v)
    )
    slots = batch.Slots(1, kv_format)
    slot = slots.alloc()
    slots.reserve(2)
    plan = batch.KVPlan.make([slot], [0], 2)
    out = batch.attend(_attention(256, 2, 2), mx.zeros((1, 2, 256)), slots, 0, plan)
    mx.eval(out)
    assert len(quantized) == (1 if kv_format == "int8" else 0)


def test_one_int8_slot_write_in_the_block_attention(monkeypatch):
    from types import SimpleNamespace

    quantized = []
    real = ra.quantize_kv_pair
    monkeypatch.setattr(
        ra, "quantize_kv_pair", lambda k, v: quantized.append(1) or real(k, v)
    )
    heads, hd = 2, 256
    attn = SimpleNamespace(
        n_heads=heads, n_kv_heads=heads, scale=0.5, rope=lambda x, offset=None: x,
        q_proj=None, k_proj=None, v_proj=None, o_proj=None,
    )  # fmt: skip
    slots = batch.Slots(1, "int8")
    slot = slots.alloc()
    slots.reserve(2)
    plan = batch.KVPlan.make([slot], [0], 2)
    out = kv.slot_attention(
        attn,
        mx.ones((2, heads * hd), dtype=mx.bfloat16),
        0,
        plan,
        slots,
        lambda m, x: x,
        False,
    )
    mx.eval(out)
    assert len(quantized) == 1


def test_every_caller_of_the_decode_batch_attend_is_a_qwen35_family_gated_attention():
    """``round_driver.batch.attend`` is the Qwen3.5-family gated-attention decode step (its callers: the packed decode batch, the
    MTP head, DFlash). Every Qwen3.5 / Flash-Next checkpoint on disk has head_dim 256 (0.8B, 2B, 9B, 27B, 35B-A3B, the tiny
    fixtures); the dense text layer and the generic layer reach ``blocks.kv.slot_attention`` instead. A caller outside
    ``arch/qwen35`` needs a review of the tile predicate (``tile_for`` refuses head_dim != 256: the call then takes the
    auto kernel, correct for any head size)."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
    callers = set()
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith(
                "round_driver.batch"
            ):
                if any(alias.name == "attend" for alias in node.names):
                    callers.add(str(path.relative_to(root)))
    assert callers == {"arch/qwen35/mtp.py", "arch/qwen35/decode_batch.py"}, callers


@pytest.mark.parametrize("head_dim,want", [(256, "tile"), (128, "auto")])
def test_tile_for_refuses_a_non_256_head_and_the_batch_takes_the_auto_kernel(
    monkeypatch, head_dim, want
):
    if want == "tile" and not ra.tile_ready():
        pytest.skip(
            "the tile kernel does not build here (no MetalPerformancePrimitives)"
        )
    monkeypatch.setattr(ra, "tile_ready", lambda: True)
    impls = []
    _spy_decode(monkeypatch, impls)
    slots = batch.Slots(1)
    slot = slots.alloc()
    slots.reserve(2)
    plan = batch.KVPlan.make([slot], [0], 2)
    out = batch.attend(
        _attention(head_dim, 2, 2), mx.zeros((1, 2, head_dim)), slots, 0, plan
    )
    mx.eval(out)
    assert impls == [want]
