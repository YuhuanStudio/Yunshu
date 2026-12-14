"""Native-ANE small models, host side: packing, the affine dequantiser, the XLM-R loader and reference score (no device)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from yunshu_engine.ane import small_models as sm
from yunshu_verify import paths as _vpaths


def _small_dir(name: str) -> Path:
    """A small checkpoint: the copy m3run synced under $M3_MODELS, else the models dir of this machine (same rule as test_inkling2_attention._tiny_dir)."""
    root = os.environ.get("M3_MODELS")
    return Path(root) / name if root else Path(f"{_vpaths.MODELS_PRIMARY}/{name}")


BASE = _small_dir("bge-reranker-base")
M3 = _small_dir("bge-reranker-v2-m3-mlx-affine8")


def test_plan_calls_packs_first_fit_and_picks_smallest_bucket():
    calls = sm.plan_calls([100, 100, 100, 100, 100, 30], (128, 256, 512))
    assert sorted(i for _, g in calls for i in g) == [0, 1, 2, 3, 4, 5]
    assert len(calls) == 2 and sorted(t for t, _ in calls) == [128, 512]
    assert all(sum([100, 100, 100, 100, 100, 30][i] for i in g) <= t for t, g in calls)
    assert sm.plan_calls([5], (128, 256)) == [(128, [0])]
    with pytest.raises(ValueError):
        sm.plan_calls([600], (128, 512))


def test_block_mask_encoder_and_causal():
    m = sm.block_mask([2, 2], 6, causal=False)
    assert m[0, 1] == 0 and m[0, 2] < -1 and m[5, 5] == 0
    c = sm.block_mask([3], 4, causal=True)
    assert c[0, 1] < -1 and c[2, 0] == 0 and c[3, 3] == 0


def test_dequant_affine_roundtrip():
    rng = np.random.default_rng(0)
    out, n, grp = 3, 128, 64
    codes = rng.integers(0, 256, (out, n), dtype=np.uint8)
    scales = rng.uniform(0.001, 0.02, (out, n // grp)).astype(np.float32)
    biases = rng.normal(0, 0.1, (out, n // grp)).astype(np.float32)
    packed = codes.view(np.uint32)  # little-endian, 4 codes per word (MLX layout)
    want = codes.reshape(out, -1, grp) * scales[..., None] + biases[..., None]
    assert np.allclose(
        sm.dequant_affine(packed, scales, biases), want.reshape(out, n), atol=1e-6
    )


@pytest.mark.skipif(not BASE.exists(), reason="bge-reranker-base not on this machine")
def test_xlmr_reference_matches_huggingface():
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    from tokenizers import Tokenizer

    ck = sm.load_xlmr(BASE)
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    ids = tok.encode(
        "how many people live in berlin", "Berlin has about 3.7 million inhabitants."
    ).ids
    m = tr.AutoModelForSequenceClassification.from_pretrained(
        str(BASE), torch_dtype=torch.float32
    ).eval()
    with torch.inference_mode():
        want = float(m(input_ids=torch.tensor([ids])).logits[0, 0])
    assert abs(sm.xlmr_reference(ck, ids) - want) < 2e-3


@pytest.mark.skipif(
    not M3.exists(), reason="bge-reranker-v2-m3 affine8 not on this machine"
)
def test_v2m3_dequantised_reference_ranks_sensibly():
    from tokenizers import Tokenizer

    ck = sm.load_xlmr(M3)
    assert len(ck.layers) == 24 and ck.layers[0].wq.shape == (1024, 1024)
    tok = Tokenizer.from_file(str(M3 / "tokenizer.json"))
    q = "how many people live in berlin"
    good = sm.xlmr_reference(
        ck, tok.encode(q, "Berlin had a population of about 3.7 million people.").ids
    )
    bad = sm.xlmr_reference(
        ck,
        tok.encode(
            q, "The recipe calls for two cups of flour and a pinch of salt."
        ).ids,
    )
    assert np.isfinite([good, bad]).all() and good > bad


QEMB = _small_dir("Qwen3-Embedding-0.6B")
QRR = _small_dir("Qwen3-Reranker-0.6B")


class _NumpyStack:
    """Stands in for the device programs: the fp32 numpy reference of the same layers on the same packed inputs."""

    def __init__(self, m):
        self.m = m

    def run(self, side, x):
        from yunshu_engine.ane.qwen3_program import reference_layer

        mask, cos, sin = side
        h = x.T.astype(np.float32)
        for lw in self.m.layers:
            h = reference_layer(
                h, lw, mask, cos, sin, self.m.nh, self.m.nkv, self.m.hd, self.m.eps
            )
        return h.T


@pytest.mark.skipif(
    not QEMB.exists(), reason="Qwen3-Embedding-0.6B not on this machine"
)
def test_qwen3_embedding_host_path_matches_huggingface(tmp_path):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    m = sm.Qwen3Ane(QEMB, "embed", tmp_path)
    m.stack = lambda t: _NumpyStack(m)
    texts = [
        "The quarterly review covers three themes.",
        "voice replies must be instant",
        "a",
    ]
    got = m.embed_texts(texts)
    hf = tr.AutoModel.from_pretrained(str(QEMB), torch_dtype=torch.float32).eval()
    with torch.inference_mode():
        for i, t in enumerate(texts):
            ids = torch.tensor([m.tok.encode(t).ids])
            h = hf(input_ids=ids).last_hidden_state[0, -1]
            want = torch.nn.functional.normalize(h, dim=-1).numpy()
            assert float(got[i] @ want) > 0.9999


@pytest.mark.skipif(not QRR.exists(), reason="Qwen3-Reranker-0.6B not on this machine")
def test_qwen3_reranker_host_path_matches_huggingface(tmp_path):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    m = sm.Qwen3Ane(QRR, "rerank", tmp_path)
    m.stack = lambda t: _NumpyStack(m)
    docs = [
        "Berlin had a population of about 3.7 million people.",
        "Flour, sugar and a pinch of salt.",
    ]
    got = m.rerank("how many people live in berlin", docs)
    hf = tr.AutoModelForCausalLM.from_pretrained(
        str(QRR), torch_dtype=torch.float32
    ).eval()
    no, yes = m.tok.token_to_id("no"), m.tok.token_to_id("yes")
    with torch.inference_mode():
        for i, p in enumerate(m.rerank_prompts("how many people live in berlin", docs)):
            lg = hf(input_ids=torch.tensor([m.tok.encode(p).ids])).logits[0, -1]
            want = float(torch.softmax(torch.stack([lg[no], lg[yes]]), 0)[1])
            assert abs(got[i] - want) < 2e-3


MINILM = _small_dir("ms-marco-MiniLM-L-6-v2")


class _EncoderHostStack:
    """The fp32 numpy encoder layers on the packed [C, T] input; the block structure is read back from the additive mask."""

    def __init__(self, m):
        self.m = m
        self.layers = list(m.ck.layers)

    def run(self, side, x):
        from yunshu_engine.ane.encoder_program import reference_layer

        mask = side[0]
        t = mask.shape[0]
        segs, o = [], 0
        while o < t:
            e = o + 1
            while (
                e < t
                and mask[e - 1, e] == 0
                and mask[e, e - 1] == 0
                and mask[e, e] == 0
                and (e - 1 == o or mask[o, e - 1] == 0)
            ):
                e += 1
            segs.append((o, e))
            o = e
        y = np.zeros_like(x, dtype=np.float32)
        for a, b in segs:
            h = x[:, a:b].T.astype(np.float32)
            for lw in self.layers:
                h = reference_layer(
                    h, lw, self.m.ck.heads, pre_ln=False, eps=self.m.ck.eps
                )
            y[:, a:b] = h.T
        return y


@pytest.mark.skipif(
    not MINILM.exists(), reason="ms-marco-MiniLM-L-6-v2 not on this machine"
)
@pytest.mark.parametrize("pooling", ["MEAN", "CLS"])
def test_encoder_embedder_host_path_matches_huggingface(tmp_path, pooling):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    m = sm.EncoderEmbedder(MINILM, tmp_path, pooling=pooling)
    m.stack = lambda t: _EncoderHostStack(m)
    texts = [
        "how many people live in berlin",
        "The quarterly review covers three themes.",
        "a",
    ]
    got = m.embed_texts(texts)
    hf = tr.AutoModel.from_pretrained(str(MINILM), torch_dtype=torch.float32).eval()
    tok = tr.AutoTokenizer.from_pretrained(str(MINILM))
    with torch.inference_mode():
        for i, t in enumerate(texts):
            h = hf(**tok(t, return_tensors="pt")).last_hidden_state[0]
            v = h[0] if pooling == "CLS" else h.mean(0)
            want = torch.nn.functional.normalize(v, dim=-1).numpy()
            assert (
                float(got[i] @ want) > 0.999
            )  # tanh-GELU in the program reference vs the checkpoint's erf-GELU


@pytest.mark.skipif(not QRR.exists(), reason="Qwen3-Reranker-0.6B not on this machine")
def test_qwen3_pair_ids_equal_the_gpu_engines_recipe(tmp_path):
    tr = pytest.importorskip("transformers")
    from yunshu_engine.scoring_engine import qwen_input_ids

    m = sm.Qwen3Ane(QRR, "rerank", tmp_path)
    hf = tr.AutoTokenizer.from_pretrained(str(QRR))
    pairs = [
        ("how many people live in berlin", "Berlin has 3.7 million inhabitants."),
        ("q", "d " * 700),
    ]
    for inst in (None, "Judge by topic"):
        got = m.pair_ids(pairs, inst)
        for (q, d), ids in zip(pairs, got, strict=True):
            want = qwen_input_ids(hf, q, d, inst, max_length=512)
            assert ids == want
