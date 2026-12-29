"""A first-generation DFlash drafter on the DFlash2 draft path: same proposals as its own class, its own mask vector, a bounded context."""

import zipfile

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

pytest.importorskip("mlx_vlm")

from mlx_vlm.speculative.drafters.qwen3_dflash.config import DFlashConfig  # noqa: E402
from mlx_vlm.speculative.drafters.qwen3_dflash.dflash import (  # noqa: E402
    DFlashDraftModel,
)

from yunshu_engine.arch.qwen35 import (  # noqa: E402
    dflash_plain,
    dflash_ring,
    dflash_tree,
)
from yunshu_engine.arch.qwen35.dflash_context import context_window  # noqa: E402

H, MASK = 128, 7


def drafter(window=16, last="full_attention"):
    mx.random.seed(5)
    d = DFlashDraftModel(
        DFlashConfig(
            hidden_size=H,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=512,
            mask_token_id=MASK,
            max_position_embeddings=8192,
            block_size=8,
            num_target_layers=8,
            layer_types=["sliding_attention", last],
            sliding_window=window,
            target_layer_ids=[1, 2],
        )
    )
    d.embed_tokens = nn.Embedding(512, H)
    d.lm_head = nn.Linear(H, 512, bias=False)
    mx.eval(d.parameters())
    d.set_dtype(mx.bfloat16)
    return d


def pt(path, raw, kind=b"BFloat16Storage"):
    with zipfile.ZipFile(path / "mask_embedding.pt", "w") as z:
        z.writestr("mask_embedding/data.pkl", b"..." + kind + b"...")
        z.writestr("mask_embedding/byteorder", "little")
        z.writestr("mask_embedding/data/0", raw)
        z.writestr("mask_embedding/version", "3")


def test_the_ring_proposes_what_the_drafters_own_class_proposes(tmp_path):
    """Context shorter than the window: the full-attention layer sees the same rows either way."""
    vector = mx.random.normal((H,), key=mx.random.key(3)).astype(mx.bfloat16)
    pt(tmp_path, np.array(vector.view(mx.uint16)).tobytes())
    own, plain = drafter(), dflash_plain.adapt(drafter(), tmp_path)
    assert context_window(own) is None and context_window(plain) == 15
    own.embed_tokens.weight[MASK] = vector
    hidden = mx.random.normal((1, 9, 2 * H)).astype(mx.bfloat16)
    inputs = mx.array([[11] + [MASK] * 5], dtype=mx.int32)
    want = own._hidden(inputs, hidden, own.make_cache())[:, 1:]
    ring = dflash_ring.Ring(plain, 32, 15)
    ring.append(plain, hidden, mx.array([9], dtype=mx.int32))
    got = dflash_ring.draft_hidden(plain, ring, mx.array([11], dtype=mx.int32), 5)
    assert mx.abs(got - want).max().item() < 0.05
    lat = dflash_tree.lattice_from_hidden(plain, got, mx.array([11]))
    best = mx.take_along_axis(lat.cands, mx.argmax(lat.unary, axis=-1)[:, None], axis=-1)  # fmt: skip
    assert best[:, 0].tolist() == mx.argmax(plain._logits(got)[0], axis=-1).tolist()
    assert not any(mx.any(x).item() for x in (lat.hproj, lat.succ, lat.pred))


def test_the_mask_vector_replaces_only_the_mask_token(tmp_path):
    pt(tmp_path, np.full(H, 0x3F80, dtype=np.uint16).tobytes())  # ones
    plain = dflash_plain.adapt(drafter(), tmp_path)
    h = plain._embed_input_tokens(mx.array([[3, MASK, 4]]))
    assert mx.all(h[0, 1] == 1).item()
    assert mx.array_equal(h[0, 0], plain.embed_tokens.weight[3]).item()


def test_a_drafter_without_the_file_reads_the_targets_embedding(tmp_path):
    plain = dflash_plain.adapt(drafter(), tmp_path)
    h = plain._embed_input_tokens(mx.array([[MASK]]))
    assert mx.array_equal(h[0, 0], plain.embed_tokens.weight[MASK]).item()


def test_a_vector_of_another_size_is_refused(tmp_path):
    pt(tmp_path, b"\0" * 10)
    with pytest.raises(ValueError, match="10 bytes are not 128"):
        dflash_plain.adapt(drafter(), tmp_path)


def test_a_drafter_that_reads_everything_is_refused(tmp_path):
    d = drafter()
    d.config.sliding_window = None
    with pytest.raises(ValueError, match="without any sliding window"):
        dflash_plain.adapt(d, tmp_path)


def test_another_generation_is_left_alone(tmp_path):
    class Other(DFlashDraftModel):
        pass

    d = drafter()
    d.__class__ = Other
    assert dflash_plain.adapt(d, tmp_path) is d and type(d) is Other
