"""Fused QSA block selection equals upstream's relu / sum / divide / mask / argpartition / sort chain exactly,
including ties at the cut (the GPU argpartition keeps the higher block index)."""

import math

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as qfs

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Metal GPU")

TOPK, HI = 512, 4
DIVISOR = math.sqrt(128)


def reference(raw, complete):
    scores = mx.sum(mx.maximum(raw, 0), axis=1)
    scores = scores / DIVISOR
    blocks = raw.shape[-1]
    valid = mx.arange(blocks, dtype=mx.int32)[None, None] < complete[..., None]
    scores = mx.where(valid, scores, -mx.inf)
    picked = mx.argpartition(scores, kth=-TOPK, axis=-1)[..., -TOPK:].astype(mx.int32)
    picked = mx.where(picked < complete[..., None], picked, -1)
    return mx.sort(picked, axis=-1)


def run(raw_np, complete_np):
    raw = mx.array(raw_np)
    complete = mx.array(np.array(complete_np, dtype=np.int32)[None])
    want = reference(raw, complete)
    got = qfs.select_blocks(raw, complete, TOPK, DIVISOR)
    mx.eval(want, got)
    return np.array(want), np.array(got)


def patterns(rng, rows, blocks):
    normal = rng.normal(size=(1, HI, rows, blocks)).astype(np.float32)
    yield "normal", normal
    yield "int0-3", rng.integers(-1, 4, size=(1, HI, rows, blocks)).astype(np.float32)
    yield "all-equal", np.ones((1, HI, rows, blocks), np.float32)
    yield "all-zero-relu", -np.abs(normal)  # every relu is 0: a full-width tie
    cut = np.full((1, HI, rows, blocks), -1.0, np.float32)
    cut[..., :300] = 5.0 + rng.random((1, HI, rows, 300))
    cut[..., 300:1200] = 2.0  # a wide tie straddling the cut
    yield "cutoff-tie", cut
    half = normal.copy()
    half[..., rng.permutation(blocks)[: blocks // 2]] = 0.5
    yield "half-tie", half
    mixed = normal.copy()
    mixed[..., rng.permutation(blocks)[: blocks // 3]] = -0.0  # negative zeros
    yield "neg-zero", mixed


@pytest.mark.parametrize("rows", [1, 2, 5])
@pytest.mark.parametrize("blocks", [512, 513, 700, 2051, 8200, 33000])
def test_equals_upstream_chain(rows, blocks):
    rng = np.random.default_rng(rows * 1000 + blocks)
    # complete counts: every block valid, the last row one short, and a short row (fewer valid than the top-k)
    for complete in (
        [blocks] * rows,
        [blocks] * (rows - 1) + [blocks - 1],
        [max(blocks - 3 * r, 1) for r in range(rows)],
        [min(blocks, 300)] * rows,
    ):
        for name, raw in patterns(rng, rows, blocks):
            want, got = run(raw, complete)
            assert np.array_equal(want, got), (
                f"{name} rows={rows} blocks={blocks} complete={complete}"
            )


def test_blocks_fewer_than_top_k_and_empty():
    rng = np.random.default_rng(3)
    raw = mx.array(rng.normal(size=(1, HI, 2, 300)).astype(np.float32))
    complete = mx.array(np.array([[300, 299]], dtype=np.int32))
    got = np.array(qfs.select_blocks(raw, complete, TOPK, DIVISOR))
    for r, c in enumerate((300, 299)):
        assert got[0, r].tolist() == [-1] * (TOPK - c) + list(range(c))
    empty = qfs.select_blocks(
        mx.zeros((1, HI, 2, 0)), mx.zeros((1, 2), mx.int32), TOPK, DIVISOR
    )
    assert np.array(empty).tolist() == [[[-1] * TOPK] * 2]


def test_batched_rows():
    rng = np.random.default_rng(5)
    raw_np = rng.integers(-1, 4, size=(3, HI, 2, 2500)).astype(np.float32)
    complete_np = np.array([[2500, 2499], [2000, 2000], [700, 600]], dtype=np.int32)
    raw, complete = mx.array(raw_np), mx.array(complete_np)
    want, got = (
        reference(raw, complete),
        qfs.select_blocks(raw, complete, TOPK, DIVISOR),
    )
    mx.eval(want, got)
    assert np.array_equal(np.array(want), np.array(got))


def test_install_replaces_the_method_and_pins_the_patched_signature():
    import inspect

    from mlx_vlm.models.qwen4_exp.config import TextConfig

    from tests.support.qwen4_mtp_support import tiny_config

    base = qfs._language().Qwen4ExpQSAIndexer
    module = base(TextConfig.from_dict(tiny_config()), None)  # its rotary is not asked
    qfs.install(module)
    qfs.install(module)
    cls = type(module)
    try:
        assert cls.select_from_projected._yunshu_fused_select
        assert (
            tuple(inspect.signature(qfs.select_from_projected).parameters)
            == qfs.EXPECTED_SIGNATURE
        )
    finally:
        # The patch lives only for this test: worker processes run other files' tests
        # afterwards and they must see upstream (the threadgroup-cap gate tests assert
        # a clean slate).
        qfs.uninstall()


def test_vendor_json_pins_the_upstream_sources():
    """If mlx-vlm changes either patched function, this fails (and `just vendor-check` reports it)."""
    import importlib.util
    import json
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "check_upstream", repo / "scripts/vendor/check_upstream.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    entries = {
        e["path"]: e
        for e in json.loads((repo / "vendor.json").read_text())["patches"]
        if e["path"].endswith(
            ("qsa_fused_select.py", "qsa_decode_strided.py", "qwen4_attn_prologue.py")
        )
    }
    assert len(entries) == 3
    for e in entries.values():
        digest, _ = mod.symbol_fingerprint(e["module"], e["symbol"])
        assert digest == e["source_sha256"], (
            f"upstream {e['symbol']} changed: review the patch"
        )


def test_row_tile_bounds_the_scores_at_any_context():
    assert qfs.row_tile(4, 8192) >= 2048  # a 32K context: all 2048 rows at once
    assert qfs.row_tile(4, 16384) == 1024
    assert qfs.row_tile(4, 65536) == 256  # 262K
    assert qfs.row_tile(4, 262144) == qfs.MIN_TILE_ROWS  # 1M: the floor


@pytest.mark.parametrize("rows", [1, 255, 256, 257, 700])
def test_tiled_scoring_picks_what_one_matmul_picks(rows, monkeypatch):
    """select_tiled scores a few rows at a time: the picks equal the untiled matmul + select_blocks for any row count."""
    monkeypatch.setattr(
        qfs, "TILE_BYTES", 4 * 1500 * 4 * 128
    )  # 128-row tiles for these shapes
    rng = np.random.default_rng(rows)
    head_dim, blocks = 128, 1500
    query = mx.array(rng.normal(size=(1, HI, rows, head_dim)).astype(np.float32))
    keys = mx.array(rng.normal(size=(1, 1, blocks, head_dim)).astype(np.float32))
    complete = mx.array(
        (np.arange(rows, dtype=np.int32) * 2 + 600).clip(0, blocks)[None]
    )
    scores = query @ keys.astype(mx.float32).transpose(0, 1, 3, 2)
    want = qfs.select_blocks(scores, complete, TOPK, DIVISOR)
    got = qfs.select_tiled(query, keys, complete, TOPK, DIVISOR)
    mx.eval(want, got)
    assert np.array_equal(np.array(want), np.array(got))
    assert qfs.is_sorted(got)


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("blocks", [4096, 4099, 9000, 33000])
def test_split_kernel_equals_one_threadgroup_kernel(rows, blocks):
    from yunshu_engine.arch.qwen4.kernels import qsa_split_select as ss

    rng = np.random.default_rng(rows * 7 + blocks)
    scale = mx.array([DIVISOR], dtype=mx.float32)
    for complete in (
        [blocks] * rows,
        [blocks - 1] * rows,
        [max(blocks - 5 * r, 1) for r in range(rows)],
        [min(blocks, 300)] * rows,
        [min(blocks, 512)] * rows,
    ):
        comp = mx.array(np.array(complete, dtype=np.int32)[None])
        for name, raw_np in patterns(rng, rows, blocks):
            raw = mx.array(raw_np)
            want = qfs.select_blocks(raw, comp, TOPK, DIVISOR)
            got = ss.select_blocks_split(raw, comp, scale, TOPK)
            mx.eval(want, got)
            assert np.array_equal(np.array(want), np.array(got)), (
                f"{name} rows={rows} blocks={blocks} complete={complete}"
            )
