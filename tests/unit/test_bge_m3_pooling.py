"""Invented tiny XLM-R checkpoint: BGE-M3 projections versus NumPy, no downloads."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm.models.xlm_roberta")

from yunshu_engine.bge_m3 import load_head  # noqa: E402
from yunshu_engine.encoder_embedding_engine import EncoderEmbeddingEngine  # noqa: E402
from yunshu_gateway.main import create_app  # noqa: E402
from yunshu_gateway.routers import scoring  # noqa: E402


@pytest.fixture
def checkpoint(tmp_path):
    from mlx.utils import tree_flatten
    from mlx_vlm.models.xlm_roberta import ModelConfig
    from mlx_vlm.models.xlm_roberta.xlm_roberta import Model
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    config = {
        "architectures": ["XLMRobertaModel"],
        "model_type": "xlm-roberta",
        "vocab_size": 8,
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 16,
        "max_position_embeddings": 18,
        "bos_token_id": 0,
        "pad_token_id": 1,
        "eos_token_id": 2,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.random.seed(126)
    model = Model(ModelConfig.from_dict(config))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    vocab = {
        t: i
        for i, t in enumerate(["<s>", "<pad>", "</s>", "<unk>", "a", "b", "c", "d"])
    }
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = WhitespaceSplit()
    tok.post_processor = TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_max_length=16,
    ).save_pretrained(tmp_path)
    rng = np.random.default_rng(126)
    for name, width in [("sparse_linear", 1), ("colbert_linear", 8)]:
        mx.save_safetensors(
            str(tmp_path / f"{name}.safetensors"),
            {
                "weight": mx.array(rng.normal(size=(width, 8)).astype(np.float32)),
                "bias": mx.array(rng.normal(size=(width,)).astype(np.float32)),
            },
        )
    return tmp_path


@pytest.fixture
def engine(checkpoint):
    eng = EncoderEmbeddingEngine(str(checkpoint))
    eng._load_sync()
    return eng


def test_projections_match_numpy(engine):
    text = "a b a <pad> c"
    enc = engine._tokenizer(text)
    hidden = np.array(
        engine._model(
            **{k: mx.array([v]) for k, v in enc.items()}
        ).last_hidden_state.tolist()
    )[0]
    w, b = engine._heads["token_classify"]
    expected = np.maximum(hidden @ np.array(w.tolist()).T + np.array(b.tolist()), 0)[
        :, 0
    ]
    np.testing.assert_allclose(
        engine.token_pool([text], "token_classify")[0], expected[1:-1], atol=1e-6
    )
    w, b = engine._heads["token_embed"]
    projected = hidden @ np.array(w.tolist()).T + np.array(b.tolist())
    expected_vecs = projected / np.maximum(
        np.linalg.norm(projected, axis=-1, keepdims=True), 1e-12
    )
    got = engine.token_pool([text], "token_embed")[0]
    np.testing.assert_allclose(got, expected_vecs[1:], atol=1e-6)
    assert len(got) == len(enc["input_ids"]) - 1  # EOS retained by vLLM
    np.testing.assert_allclose(np.linalg.norm(got, axis=-1), 1, atol=1e-6)


def test_encoder_loading_remains_strict_with_head_safetensors(checkpoint):
    file = checkpoint / "model.safetensors"
    weights = mx.load(str(file))
    weights.pop(next(iter(weights)))
    mx.save_safetensors(str(file), weights)
    with pytest.raises(ValueError, match="Missing"):
        EncoderEmbeddingEngine(str(checkpoint))._load_sync()


def test_indexed_encoder_with_optional_head_files(checkpoint):
    weights = mx.load(str(checkpoint / "model.safetensors"))
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model.safetensors" for key in weights}})
    )
    engine = EncoderEmbeddingEngine(str(checkpoint))
    engine._load_sync()
    assert len(engine.token_pool(["a b"], "token_embed")[0]) == 3
    assert engine._model.model_path == checkpoint
    assert (checkpoint / "sparse_linear.safetensors").is_file()


def test_truncation_dense_regression_zero_norm_and_release(engine, checkpoint):
    before = engine.embed(["a b"])
    assert len(engine.token_pool(["a " * 40], "token_embed")[0]) == 15
    engine.max_seq_length = 4
    assert len(engine.token_pool(["a " * 40], "token_classify")[0]) == 2
    engine.max_seq_length = 0
    engine.token_pool(["a b"], "token_classify")
    assert engine.embed(["a b"]) == before
    w, b = engine._heads["token_embed"]
    engine._heads["token_embed"] = (mx.zeros_like(w), mx.zeros_like(b))
    assert engine.token_pool(["a"], "token_embed") == [[[0.0] * 8] * 2]
    engine._release()
    assert not engine.is_loaded and engine._heads == {}
    # Removing optional heads keeps the same dense encoder result.
    for p in checkpoint.glob("*_linear.safetensors"):
        p.unlink()
    plain = EncoderEmbeddingEngine(str(checkpoint))
    plain._load_sync()
    assert plain.embed(["a b"]) == before
    for task, name in [
        ("token_embed", "colbert_linear"),
        ("token_classify", "sparse_linear"),
    ]:
        with pytest.raises(ValueError, match=name):
            plain.token_pool(["a"], task)


def test_head_safetensors_prefix_precedence_and_validation(checkpoint):
    name = "sparse_linear"
    path = checkpoint / f"{name}.safetensors"
    mx.save_safetensors(
        str(path), {f"{name}.weight": mx.ones((1, 8)), f"{name}.bias": mx.ones((1,))}
    )
    (checkpoint / f"{name}.pt").write_bytes(b"invalid pickle must not be opened")
    assert load_head(checkpoint, name, 8)[0].tolist() == [[1.0] * 8]
    mx.save_safetensors(str(path), {"weight": mx.ones((2, 8)), "bias": mx.ones((2,))})
    with pytest.raises(ValueError, match="sparse_linear.*shapes"):
        load_head(checkpoint, name, 8)
    mx.save_safetensors(str(path), {"weight": mx.ones((1, 8))})
    with pytest.raises(ValueError, match="weight and bias"):
        load_head(checkpoint, name, 8)
    mx.save_safetensors(
        str(path), {"weight": mx.full((1, 8), float("nan")), "bias": mx.ones((1,))}
    )
    with pytest.raises(ValueError, match="non-finite"):
        load_head(checkpoint, name, 8)


def test_pt_load_is_weights_only(checkpoint, monkeypatch):
    torch = pytest.importorskip("torch")
    original = torch.load
    calls = []

    def load(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", load)
    for name in ("sparse_linear", "colbert_linear"):
        safe = checkpoint / f"{name}.safetensors"
        tensors = {k: torch.tensor(v.tolist()) for k, v in mx.load(str(safe)).items()}
        torch.save(tensors, checkpoint / f"{name}.pt")
        safe.unlink()
    eng = EncoderEmbeddingEngine(str(checkpoint))
    eng._load_sync()
    assert len(eng.token_pool(["a"], "token_classify")[0]) == 1
    assert calls == [{"map_location": "cpu", "weights_only": True}] * 2
    torch.save({"weight": SimpleNamespace(value=1)}, checkpoint / "sparse_linear.pt")
    with pytest.raises(Exception, match="Weights only load failed"):
        load_head(checkpoint, "sparse_linear", 8)


@pytest.mark.usefixtures("without_memory_admission")
@pytest.mark.parametrize("path", ["/pooling", "/v1/pooling"])
def test_http_format_and_missing_head(engine, monkeypatch, path):
    async def resolve(registry, model):
        return engine

    monkeypatch.setattr(scoring, "_resolve_engine", resolve)
    client = TestClient(create_app())
    for task in ("token_embed", "token_classify"):
        r = client.post(
            path, json={"model": "m", "input": ["a b a", "c"], "task": task}
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert (
            body["object"] == "list"
            and body["id"].startswith("pool-")
            and body["created"] > 0
        )
        assert body["usage"] == {"prompt_tokens": 8, "total_tokens": 8}
        assert body["data"] == [
            {"object": "pooling", "index": i, "data": v}
            for i, v in enumerate(engine.token_pool(["a b a", "c"], task))
        ]
    r = client.post(
        path, json={"model": "m", "input": "a " * 40, "task": "token_embed"}
    )
    assert r.status_code == 200 and r.json()["usage"]["prompt_tokens"] == 16
    assert len(r.json()["data"][0]["data"]) == 15
    from yunshu_gateway.routers import embeddings

    monkeypatch.setattr(embeddings, "_resolve_embedding_engine", resolve)
    r = client.post("/v1/embeddings", json={"model": "m", "input": "a b"})
    assert r.status_code == 200, r.text
    assert r.json()["data"][0]["embedding"] == engine.embed(["a b"])[0]
    engine._heads.clear()
    for task, name in [
        ("token_embed", "colbert_linear"),
        ("token_classify", "sparse_linear"),
    ]:
        r = client.post(path, json={"model": "m", "input": "a", "task": task})
        assert r.status_code == 400 and name in r.json()["error"]["message"]

    async def no_heads(registry, model):
        return object()

    monkeypatch.setattr(scoring, "_resolve_engine", no_heads)
    r = client.post(path, json={"model": "m", "input": "a", "task": "token_embed"})
    assert r.status_code == 400 and "colbert_linear" in r.text


@pytest.mark.parametrize(
    "extra",
    [
        {"input": ["a"] * 33},
        {"input": ["a" * 8193]},
        {"input": ["a" * 8000] * 5},  # token_embed: a vector per token
        {"input": " "},
        {"encoding_format": "base64"},
        {"task": "plugin"},
        {"task": "unknown"},
    ],
)
def test_token_request_limits(extra):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        scoring.PoolingRequest(
            **({"model": "m", "input": "a", "task": "token_embed"} | extra)
        )


def test_sparse_scores_take_a_batch_of_full_texts():
    req = scoring.PoolingRequest(
        model="m", input=["a" * 8000] * 32, task="token_classify"
    )
    assert len(req.input) == 32


# ── B-305 / SPEC-141 part 3: several callers at once ─────────────────────────────
#
# The row: "embeddings and rerank from several callers together — each pair and caller runs
# alone". Eight callers of different lengths, concurrently: each must get its own vectors, equal
# to what the same text gives on its own, in its own order, and one caller going away must not
# change what the others get.


# eight callers, each with three texts of its own lengths: a caller's whole list comes back, in
# its own order, and none of it is another caller's
TEXTS = [
    ["a", "a b", "a b a"],
    ["a b a c", "a " * 6],
    ["b " * 12, "a", "a b"],
    ["a b " * 9, "c d " * 20, "a b a"],
    ["c", "d", "a b a c"],
    ["a " * 6, "b " * 12, "a"],
    ["a b a", "a b " * 9],
    ["c d " * 20, "a b", "a b a c", "a"],
]


@pytest.mark.usefixtures("without_memory_admission")
def test_eight_callers_each_get_their_own_vectors(engine, monkeypatch):
    import asyncio

    import httpx

    from yunshu_gateway.routers import embeddings

    async def resolve(registry, model):
        return engine

    monkeypatch.setattr(embeddings, "_resolve_embedding_engine", resolve)
    lone = [engine.embed(texts) for texts in TEXTS]

    async def main():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://t"
        ) as client:

            async def one(texts):
                r = await client.post(
                    "/v1/embeddings", json={"model": "m", "input": texts}
                )
                assert r.status_code == 200, r.text
                body = r.json()
                assert [d["index"] for d in body["data"]] == list(range(len(texts)))
                return [d["embedding"] for d in body["data"]]

            return await asyncio.gather(*(one(t) for t in TEXTS))

    got = asyncio.run(main())
    assert len(got) == len(TEXTS)
    for i, (texts, vecs) in enumerate(zip(TEXTS, got, strict=True)):
        assert vecs == lone[i], f"caller {i} ({texts!r}) did not get its own vectors"


@pytest.mark.usefixtures("without_memory_admission")
def test_a_caller_that_goes_away_leaves_the_others_alone(engine, monkeypatch):
    import asyncio

    import httpx

    from yunshu_gateway.routers import embeddings

    async def resolve(registry, model):
        return engine

    monkeypatch.setattr(embeddings, "_resolve_embedding_engine", resolve)
    lone = [engine.embed(t) for t in TEXTS]

    async def main():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://t"
        ) as client:

            async def one(text):
                r = await client.post(
                    "/v1/embeddings", json={"model": "m", "input": text}
                )
                return r.json()["data"][0]["embedding"]

            tasks = [asyncio.create_task(one(t)) for t in TEXTS]
            await asyncio.sleep(0)  # let them all start
            tasks[3].cancel()  # one caller goes away mid-flight
            return await asyncio.gather(*tasks[:3] + tasks[4:], return_exceptions=True)

    rest = asyncio.run(main())
    keep = [i for i in range(len(TEXTS)) if i != 3]
    for i, vec in zip(keep, rest, strict=True):
        assert not isinstance(vec, BaseException), vec
        assert vec == lone[i][0], f"caller {i} lost its vector when another went away"


@pytest.mark.usefixtures("without_memory_admission")
def test_eight_rerank_callers_keep_their_order(engine, monkeypatch):
    import asyncio

    import httpx

    async def resolve(registry, model):
        return engine

    monkeypatch.setattr(scoring, "_resolve_engine", resolve)
    docs = [["a b", "c"], ["a " * 5, "b", "c d"], ["a b a c"]]

    async def main():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://t"
        ) as client:

            async def one(ds):
                r = await client.post(
                    "/v1/rerank", json={"model": "m", "query": "a", "documents": ds}
                )
                assert r.status_code == 200, r.text
                return [d["index"] for d in r.json()["results"]]

            return await asyncio.gather(*(one(ds) for ds in docs))

    async def lone():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://t"
        ) as client:
            out = []
            for ds in docs:
                r = await client.post(
                    "/v1/rerank", json={"model": "m", "query": "a", "documents": ds}
                )
                out.append([d["index"] for d in r.json()["results"]])
            return out

    alone = asyncio.run(lone())
    got = asyncio.run(main())
    assert got == alone, "a concurrent caller got another caller's ranking"
    for ds, order in zip(docs, got, strict=True):  # its own documents, none borrowed
        assert sorted(order) == list(range(len(ds)))
