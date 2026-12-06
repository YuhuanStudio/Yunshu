import importlib.util
import math
from pathlib import Path

import mlx.core as mx

SCRIPT = (
    Path(__file__).resolve().parents[1].parent
    / "scripts"
    / "research"
    / "qsa_select_bench.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("qsb", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_omlx_select_picks_the_top_blocks_ascending():
    mod = _load()
    keys = mx.random.normal((1, 1, 64, 8))
    query = mx.random.normal((1, 2, 1, 8))
    got = mod.omlx_select(
        query, keys, mx.array([[64]], dtype=mx.int32), 5, math.sqrt(8)
    )
    raw = mx.sum(mx.maximum(query @ keys.transpose(0, 1, 3, 2), 0), axis=1)[0, 0]
    want = sorted(mx.argsort(-raw)[:5].tolist())
    assert got.reshape(-1).tolist() == want


def test_summarize():
    assert _load().summarize([0.001, 0.002, 0.003], 10) == 200.0
