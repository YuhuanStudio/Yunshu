"""Quantization predicates decide by scales presence, not weight.size % 64.

Upstream mlx-vlm c3342fb7 ("Load quantized per-head embeddings with odd row
counts") removed the total-element-count skip from its load predicate: a
quantized module whose odd row count makes ``weight.size % 64 != 0`` was
silently kept bf16 even with its scales on disk, and the strict load then met
quantized tensors a bf16 module cannot hold. Both Yunshu manifest-driven
predicates (the VLM load path and the derived EmbeddingGemma2 loader) carry
the same rule. Pure Python: the predicate never computes, and the real
packing constraint (last dim % group_size) lives in
``_quantize_shape_safety_patch`` / upstream ``to_quantized``, not here.
"""

from yunshu_engine.embedding_gemma2_loader import _gemma2_quantize_predicate
from yunshu_engine.engine_load import _vlm_quantize_predicate

QUANT = {"group_size": 64, "bits": 4, "mode": "affine"}


class _FakeWeight:
    def __init__(self, size):
        self.size = size
        self.shape = (size, 1)


class _FakeModule:
    """Quantizable-module stand-in: only ``to_quantized`` and ``weight`` matter."""

    def __init__(self, size):
        self.weight = _FakeWeight(size)

    def to_quantized(self, group_size=None, bits=None, mode="affine"):
        return self


def _manifest(*paths):
    # scales-only manifest entries: tensor_quantization_override bails out
    # before touching shapes when the packed weight is absent, so the
    # predicate's scales check is what decides (no mx arrays needed).
    return {f"{p}.scales": "packed" for p in paths}


def test_odd_row_count_module_with_scales_quantizes():
    # 33 rows * 32 cols = 1056 elements: 1056 % 64 == 32 — exactly the shape
    # the old skip refused (upstream's per-head embedding with odd row
    # counts, quantizable because the last dim divides its own group size).
    m = _FakeModule(33 * 32)
    assert m.weight.size % 64 != 0
    pred = _vlm_quantize_predicate(object(), QUANT, _manifest("emb"), {})
    assert pred("emb", m) is True


def test_module_without_scales_stays_bf16():
    # size % 64 == 0 here too: the old predicate quantized on size alone when
    # no manifest was consulted; scales presence is still the decision.
    m = _FakeModule(64 * 64)
    pred = _vlm_quantize_predicate(object(), QUANT, {}, {})
    assert pred("lin", m) is False


def test_module_without_to_quantized_is_never_quantized():
    class _Plain:
        weight = _FakeWeight(4096)

    pred = _vlm_quantize_predicate(object(), QUANT, _manifest("lin"), {})
    assert pred("lin", _Plain()) is False


def test_per_module_false_still_honored():
    m = _FakeModule(4096)
    pred = _vlm_quantize_predicate(object(), {"lin": False}, _manifest("lin"), {})
    assert pred("lin", m) is False


def test_gemma2_loader_same_scales_rule():
    m = _FakeModule(33 * 64)
    path = "language_model.embed_tokens"
    pred = _gemma2_quantize_predicate(QUANT, object(), _manifest(path))
    assert pred(path, m) is True
    assert _gemma2_quantize_predicate(QUANT, object(), {})(path, m) is False


def test_gemma2_loader_per_module_false_still_honored():
    m = _FakeModule(4096)
    path = "language_model.embed_tokens"
    pred = _gemma2_quantize_predicate(
        {"embed_tokens": False}, object(), _manifest(path)
    )
    # upstream's helper maps a False override to {} (falsy), not to False
    assert not pred(path, m)
