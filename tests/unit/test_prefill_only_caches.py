"""Prefill-only cache slots (arch data) released by the generic layer, and an admission gate that measures.

GLM-5.3 prefill keeps 64 KiB per token per DSA layer of expanded K/V that decode never reads (decode attends the
512-wide latent); it was neither released nor counted, so a 32K prompt swapped the machine.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from yunshu_engine import memory_admission as ma
from yunshu_engine.arch import registry
from yunshu_engine.arch.manifest import PrefillOnlyCaches

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.round_driver import generic  # noqa: E402
from yunshu_engine.round_driver.composed import ComposedLayer

GIB = 1 << 30
SRC = Path(__file__).resolve().parents[2] / "python/yunshu_engine"


@pytest.mark.parametrize("holder", ["model", "transformer"])
def test_memory_probes_never_index_beyond_a_learned_position_table(holder):
    class Limited:
        def __call__(self, *args, **kwargs):
            pytest.fail("an oversized probe must not enter the model")

    lm = Limited()
    setattr(
        lm,
        holder,
        SimpleNamespace(wpe=SimpleNamespace(weight=SimpleNamespace(shape=(16, 4)))),
    )
    assert generic.measure_prefill_workspace(lm, step=8) is None
    with pytest.raises(ValueError, match="position table"):
        generic.measure_cache_cost(lm, n1=8, n2=32)


class _Sub:
    """A KVCache stand-in: nbytes counts its arrays."""

    def __init__(self, tokens=0, per_token=0):
        self.offset = tokens
        self.keys = object() if tokens else None
        self.values = object() if tokens else None
        self._bytes = tokens * per_token

    @property
    def nbytes(self):
        return self._bytes if self.keys is not None else 0


class _Layer:
    def __init__(self, *subs):
        self.caches = list(subs)


def _row_cache(tokens, layers=3):
    return [_Layer(_Sub(tokens, 1024), _Sub(tokens, 65536)) for _ in range(layers)]


def test_declaration_is_data_on_the_arch():
    for mt in ("glm5_next", "glm5_next_text"):
        spec = registry.declaration("PREFILL_ONLY_CACHES", mt)
        assert isinstance(spec, PrefillOnlyCaches) and spec.slots == (-1,)
    assert registry.declaration("PREFILL_ONLY_CACHES", "qwen3_5") is None
    assert registry.declaration("PREFILL_ONLY_CACHES", None) is None


def test_generic_layer_picks_up_the_declaration():
    lm = SimpleNamespace(config=SimpleNamespace(model_type="glm5_next_text"))
    assert ComposedLayer(registry.adapter("generic"), lm).state.prefill_only.slots == (
        -1,
    )
    assert (
        ComposedLayer(
            registry.adapter("generic"), SimpleNamespace(), model_type="qwen3_5"
        ).state.prefill_only
        is None
    )


def test_release_empties_only_the_declared_slots():
    cache = _row_cache(100)
    freed = generic.release_prefill_only(cache, (-1,))
    assert freed == 3 * 100 * 65536
    assert all(c.caches[0].keys is not None and c.caches[1].keys is None for c in cache)
    assert generic.prefill_only_bytes(cache, (-1,)) == 0


def test_fit_releases_when_growth_exceeds_room_and_keeps_otherwise():
    spec = generic.PrefillOnly((-1,), room=lambda n: 10 * GIB)
    cache = _row_cache(1000)
    assert generic.fit_prefill_only(cache, spec, 4000, 512) == 0
    assert generic.prefill_only_bytes(cache, (-1,)) > 0
    spec.room = lambda n: 1  # nothing left
    assert generic.fit_prefill_only(cache, spec, 4000, 512) > 0
    assert generic.prefill_only_bytes(cache, (-1,)) == 0
    assert generic.fit_prefill_only(cache, spec, 4000, 512) == 0  # already dropped
    assert generic.fit_prefill_only(_row_cache(0), spec, 4000, 512) == 0  # nothing yet


def test_fit_judges_the_whole_prompt_not_the_next_span():
    cache = _row_cache(1000)  # 3 layers x 64 KiB: 192 KiB per token
    spec = generic.PrefillOnly((-1,), room=lambda n: 100 * (1 << 20))
    # the next 100 tokens fit, the 9000 still to come do not
    assert generic.fit_prefill_only(cache, spec, 10000, 100) > 0


def test_apc_view_hides_the_slots_without_touching_the_row():
    from mlx_vlm.models.cache import CacheList, KVCache

    row = [CacheList(KVCache(), KVCache())]
    k = mx.zeros((1, 2, 4, 8))
    for sub in row[0].caches:
        sub.update_and_fetch(k, k)
    view = generic.apc_view(row, (-1,))
    assert view[0].caches[0] is row[0].caches[0]
    assert view[0].caches[1].keys is None and row[0].caches[1].keys is not None


def test_engine_code_names_no_model():
    for name in ("round_driver/generic.py", "round_driver/layer.py"):
        tree = ast.parse((SRC / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "glm" not in node.value.lower(), (name, node.value)


GLM_LIKE = {
    "model_type": "glm5_next",
    "text_config": {
        "num_hidden_layers": 45,
        "hidden_size": 4096,
        "num_attention_heads": 64,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"] * 22
        + ["linear_attention"],
    },
}
KW = dict(total_bytes=128 * GIB, ceiling_gb=None, reserve_gb=None)


def test_config_geometry_reads_zero_for_a_latent_attention_family():
    assert ma.kv_bytes_per_token(GLM_LIKE) == 0
    assert ma.build_gate(GLM_LIKE, **KW) is None  # no gate: any prompt was admitted


def test_gate_takes_the_measured_cache_cost_and_counts_the_expansion():
    persistent, slot, layers = 14 * 1024, 704 * 1024, 11
    gate = ma.build_gate(GLM_LIKE, measured=(persistent, slot, layers), **KW)
    assert gate is not None
    assert gate.kv_per_token == persistent
    assert gate.expand_per_token == slot // layers
    plain = ma.MemoryGate(kv_per_token=persistent, act_per_token=0, attn_heads=0)
    n = 32768
    assert gate.estimate(n, 0) - plain.estimate(n, 0) >= n * (slot // layers)


def test_prefill_room_is_what_is_free_after_a_chunk_workspace():
    gate = ma.MemoryGate(
        kv_per_token=1024,
        act_per_token=1000,
        attn_heads=64,
        reserve_bytes=GIB,
        ceiling_free=lambda: 9 * GIB,
    )
    n = 8192
    work = 2048 * 1000 + 2048 * n * 64 * 2
    assert gate.prefill_room(n) == 9 * GIB - work - GIB
    assert ma.MemoryGate(kv_per_token=1, act_per_token=0).prefill_room(n) is None


def test_measured_workspace_replaces_the_dense_score_formula():
    # a sparse-attention model: a flat 100 MiB per chunk, 1 KiB per context token, no dense scores
    dense = ma.MemoryGate(kv_per_token=1024, act_per_token=0, attn_heads=64)
    sparse = ma.MemoryGate(
        kv_per_token=1024,
        act_per_token=0,
        attn_heads=64,
        workspace=(100 << 20, 2048 * 0 + 1024),
    )
    n = 32768
    assert dense.estimate(n, 0) - n * 1024 > 7.9 * GIB  # the dense term this replaces
    want = int(100 * (1 << 20) + 1024 * n)
    assert (
        sparse.estimate(n, 0) - n * 1024 == want
    )  # no hidden size: no embeddings term
    withe = ma.MemoryGate(
        kv_per_token=0, act_per_token=4096 * 2 * ma.ACT_EXPANSION, workspace=(0, 0)
    )
    assert withe.estimate(n, 0) == n * 4096 * 2  # the prompt's bf16 embeddings
    # scales by the chunk, not the context: a 100-token suffix is a small slice of the chunk
    assert sparse.chunk_workspace(100, n) == int(100 / 2048 * want)
    assert sparse.prefill_room(n) is None
    sparse._ceiling_free = lambda: 9 * GIB
    assert sparse.prefill_room(n) == 9 * GIB - want - sparse.reserve


def test_build_gate_takes_the_measured_workspace():
    gate = ma.build_gate(
        GLM_LIKE, measured=(14336, 704 * 1024, 11), workspace=(5, 7), **KW
    )
    assert gate is not None and gate.workspace == (5, 7)


def test_measure_prefill_workspace_fits_the_line_through_three_chunks(monkeypatch):
    peaks = iter(
        [500, 700, 900]
    )  # chunk 1 at context 8: 500 bytes, chunk 3 at context 24: 900

    class Lm:
        def __call__(self, ids, cache=None):
            return mx.zeros((1, ids.shape[1], 4))

    monkeypatch.setattr(generic, "new_cache", lambda lm: [])
    monkeypatch.setattr(mx, "get_peak_memory", lambda: next(peaks))
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    fixed, per_ctx = generic.measure_prefill_workspace(Lm(), step=8)
    assert per_ctx == 25 and fixed == 500 - 25 * 8
