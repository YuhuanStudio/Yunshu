"""One tile predicate and one int8 slot write (F12 audit item 6): ``ragged_attention.tile_for`` decides the token-tile kernel
for the lane attention, the block attention and the decode batch alike, and ``kv.write_int8_rows`` is the only int8 slot write."""

import inspect

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.blocks import kv  # noqa: E402
from yunshu_engine.kernels import ragged_attention as ra  # noqa: E402
from yunshu_engine.round_driver import batch  # noqa: E402


@pytest.mark.parametrize(
    "head_dim,group,ready,want",
    [(256, 8, True, True), (256, 4, True, True), (256, 9, True, False), (128, 4, True, False), (256, 8, False, False)],
)
def test_tile_for(monkeypatch, head_dim, group, ready, want):
    monkeypatch.setattr(ra, "tile_ready", lambda: ready)
    assert ra.tile_for(head_dim, group) is want


def test_no_inline_tile_predicate_remains():
    for module in (kv, batch):
        src = inspect.getsource(module)
        assert "<= 8 and tile_ready()" not in src and "<= 8 and ra.tile_ready()" not in src
        assert "tile_for(" in src


def test_one_int8_slot_write():
    assert "quantize_kv_pair" not in inspect.getsource(batch.attend) and "quantize_kv_pair" not in inspect.getsource(kv.slot_attention)
    assert "write_int8_rows(" in inspect.getsource(batch.attend)
    assert "write_int8_rows(" in inspect.getsource(kv.slot_attention)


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
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("round_driver.batch"):
                if any(alias.name == "attend" for alias in node.names):
                    callers.add(str(path.relative_to(root)))
    assert callers == {"arch/qwen35/mtp.py", "arch/qwen35/decode_batch.py"}, callers


def test_tile_for_refuses_a_non_256_head_and_the_batch_takes_the_auto_kernel(monkeypatch):
    monkeypatch.setattr(ra, "tile_ready", lambda: True)
    assert ra.tile_for(128, 4) is False and ra.tile_for(64, 1) is False
    assert 'impl="tile" if tile else "auto"' in inspect.getsource(batch.attend)
