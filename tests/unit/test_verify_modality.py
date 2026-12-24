"""The modality executor against stand-in servers: each mode passes on a correct engine and fails on a broken one."""

from __future__ import annotations

import io
import math
import struct
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import target  # noqa: E402
from yunshu_verify.executors import Ctx, Fail, modality  # noqa: E402
from yunshu_verify.spec import Cell  # noqa: E402


class Resp:
    def __init__(self, status=200, body=None, content=b""):
        self.status_code, self._body, self.content = status, body, content
        self.text = str(body)

    def json(self):
        return self._body


class Client:
    def __init__(self, routes):
        self.routes = routes

    def post(self, path, **kw):
        return self.routes[path](kw)

    def get(self, path, **kw):
        return Resp(404, {})


def cell(mode, **kw):
    return Cell(
        id="c", covers=("x",), level="L1", kind="modality", params={"mode": mode, **kw}
    )


def ctx(routes):
    return Ctx(client=Client(routes), vars={"model": "m"})


def vec(text):
    """A bag-of-letters embedding: texts sharing words are near, unrelated ones are far."""
    v = [0.0] * 256
    for w in text.lower().split():
        v[hash_stable(w) % 256] += 1.0
    return v


def hash_stable(w):
    return sum(ord(c) * (i + 7) for i, c in enumerate(w))


def embeddings(kw, scale=1.0):
    texts = kw["json"]["input"]
    dims = kw["json"].get("dimensions")
    if dims and dims > 256:
        return Resp(400, {"error": "dimensions too large"})
    texts = [texts] if isinstance(texts, str) else texts
    norm = lambda v: [x / (math.sqrt(sum(y * y for y in v)) or 1) for x in v]  # noqa: E731
    data = [
        {"index": i, "embedding": norm(vec(t)[:dims] if dims else vec(t))}
        for i, t in enumerate(texts)
    ]
    if kw["json"].get("encoding_format") == "base64":
        import base64

        for d in data:
            d["embedding"] = base64.b64encode(
                struct.pack(f"<{len(d['embedding'])}f", *d["embedding"])
            ).decode()
    return Resp(200, {"data": data, "usage": {"prompt_tokens": 9}})


def api_embed(kw):
    r = embeddings({"json": {"input": kw["json"]["input"]}})
    return Resp(200, {"embeddings": [d["embedding"] for d in r._body["data"]]})


def test_embeddings_pass_and_catch_no_usage():
    modality.run(
        cell("embeddings"), ctx({"/v1/embeddings": embeddings, "/api/embed": api_embed})
    )
    with pytest.raises(Fail, match="usage"):
        modality.run(
            cell("embeddings"),
            ctx(
                {
                    "/v1/embeddings": lambda kw: Resp(
                        200,
                        {
                            "data": [
                                {"index": i, "embedding": [1.0, 2.0]}
                                for i in range(len(kw["json"]["input"]))
                            ]
                        },
                    ),
                    "/api/embed": api_embed,
                }
            ),
        )


def test_embeddings_reject_nan():
    def bad(kw):
        r = embeddings(kw)
        r._body["data"][0]["embedding"][0] = math.nan
        return r

    with pytest.raises(Fail, match="NaN"):
        modality.run(
            cell("embeddings"), ctx({"/v1/embeddings": bad, "/api/embed": api_embed})
        )


RERANKED = {
    "results": [
        {"index": 1, "relevance_score": 0.9},
        {"index": 0, "relevance_score": 0.2},
        {"index": 2, "relevance_score": 0.1},
    ]
}


def score_route(scores):
    return lambda kw: Resp(
        200, {"data": [{"index": i, "score": v} for i, v in enumerate(scores)]}
    )


def test_rerank_order():
    modality.run(
        cell("rerank"),
        ctx(
            {
                "/v1/rerank": lambda kw: Resp(200, RERANKED),
                "/v1/score": score_route([0.2, 0.9, 0.1]),
            }
        ),
    )
    with pytest.raises(Fail, match="not first"):
        modality.run(
            cell("rerank"),
            ctx(
                {
                    "/v1/rerank": lambda kw: Resp(
                        200,
                        {
                            "results": [
                                {"index": 0, "relevance_score": 0.9},
                                {"index": 1, "relevance_score": 0.2},
                                {"index": 2, "relevance_score": 0.1},
                            ]
                        },
                    ),
                    "/v1/score": score_route([0.9, 0.2, 0.1]),
                }
            ),
        )


def test_rerank_order_must_equal_the_score_order():
    with pytest.raises(Fail, match="orders the same pairs"):
        modality.run(
            cell("rerank"),
            ctx(
                {
                    "/v1/rerank": lambda kw: Resp(200, RERANKED),
                    "/v1/score": score_route([0.9, 0.2, 0.1]),
                }
            ),
        )


def test_embeddings_must_be_unit_length_and_match_api_embed():
    def unnormalized(kw):
        r = embeddings(kw)
        for d in r._body.get("data", []):
            if isinstance(d["embedding"], list):
                d["embedding"] = [x * 3 for x in d["embedding"]]
        return r

    with pytest.raises(Fail, match="unit length"):
        modality.run(
            cell("embeddings"),
            ctx({"/v1/embeddings": unnormalized, "/api/embed": api_embed}),
        )
    with pytest.raises(Fail, match="/api/embed differs"):
        modality.run(
            cell("embeddings"),
            ctx(
                {
                    "/v1/embeddings": embeddings,
                    "/api/embed": lambda kw: Resp(
                        200, {"embeddings": [[1.0] + [0.0] * 255]}
                    ),
                }
            ),
        )


OCR_TEXT = "INVOICE 48213 Total due: 1,275 EUR Pay before 2026-12-31"


def test_ocr_reads_the_drawn_words_and_counts_the_image():
    modality.run(
        cell("ocr"),
        ctx(
            {
                "/v1/ocr": lambda kw: Resp(
                    200, {"text": OCR_TEXT, "usage": {"prompt_tokens": 300}}
                )
            }
        ),
    )
    with pytest.raises(Fail, match="lacks"):
        modality.run(
            cell("ocr"), ctx({"/v1/ocr": lambda kw: Resp(200, {"text": "INVOICE"})})
        )
    with pytest.raises(Fail, match="prompt_tokens"):
        modality.run(
            cell("ocr"),
            ctx(
                {
                    "/v1/ocr": lambda kw: Resp(
                        200, {"text": OCR_TEXT, "usage": {"prompt_tokens": 0}}
                    )
                }
            ),
        )
    with pytest.raises(Fail, match="drawn words"):
        modality.run(
            cell("ocr"),
            ctx({"/v1/ocr": lambda kw: Resp(200, {"text": "48213 1275 2026-12-31 x"})}),
        )


def wav(seconds):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(struct.pack("<h", 100) * int(8000 * seconds))
    return buf.getvalue()


def test_tts_length_grows_with_text():
    def speech(kw):
        n = len(kw["json"]["input"])
        return Resp(200, content=wav(0.05 * n))

    modality.run(cell("tts"), ctx({"/v1/audio/speech": speech}))
    with pytest.raises(Fail, match="longer"):
        modality.run(
            cell("tts"),
            ctx({"/v1/audio/speech": lambda kw: Resp(200, content=wav(1.0))}),
        )
    with pytest.raises(Fail, match="RIFF"):
        modality.run(
            cell("tts"),
            ctx({"/v1/audio/speech": lambda kw: Resp(200, content=b"ID3 not a wav")}),
        )


def test_error_status_is_a_failure():
    with pytest.raises(Fail, match="500"):
        modality.run(
            cell("rerank"), ctx({"/v1/rerank": lambda kw: Resp(500, {"error": "x"})})
        )


def test_validate_rejects_unknown_mode():
    with pytest.raises(ValueError):
        modality.validate(cell("telepathy"))


def test_one_tree_check_catches_a_foreign_tree(monkeypatch):
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT / "python")}
    target.assert_one_tree({**env})  # this tree: passes
    foreign = ROOT.parent / "elsewhere"
    monkeypatch.setattr(target, "REPO_ROOT", foreign)
    with pytest.raises(RuntimeError, match="one tree"):
        target.assert_one_tree({**env})


def test_kokoro_voice_aliases_and_unknown_voice(tmp_path):
    from yunshu_engine.tts_engine import TTSEngine

    voices = tmp_path / "voices"
    voices.mkdir()
    for n in ("af_alloy", "af_heart"):
        (voices / f"{n}.safetensors").write_bytes(b"")
    eng = TTSEngine.__new__(TTSEngine)
    eng._model_path = str(tmp_path)
    eng._model = None  # not loaded: no named speakers, so the voice packs decide
    assert eng._resolve_voice("alloy") == "af_alloy"
    assert eng._resolve_voice("af_heart") == "af_heart"
    assert eng._resolve_voice(None) is None
    with pytest.raises(ValueError, match="unknown voice"):
        eng._resolve_voice("not-a-voice")
    eng._model_path = str(
        tmp_path / "no-packs"
    )  # a model without local packs takes any name
    assert eng._resolve_voice("whatever") == "whatever"


def test_kokoro_checkpoint_is_detected_as_tts(tmp_path):
    from yunshu_engine.model_manager import ModelType, _detect_model_type

    (tmp_path / "config.json").write_text(
        '{"istftnet": {}, "plbert": {}, "n_token": 178}'
    )
    assert _detect_model_type(str(tmp_path)) == ModelType.TTS


def chat_client(content_for, usage=None):
    """A stand-in server answering /v1/models/m, /v1/chat/completions and /v1/tokenize."""

    class C(Client):
        def get(self, path, **kw):
            return Resp(200, {"yunshu": {}})

        def post(self, path, **kw):
            if path == "/v1/tokenize":
                return Resp(200, {"count": 11})
            body = kw["json"]
            n = body.get("n", 1)
            u = usage or {
                "prompt_tokens": 11,
                "completion_tokens": 5 * n,
                "total_tokens": 11 + 5 * n,
            }
            ch = [
                {
                    "index": i,
                    "finish_reason": "stop",
                    "message": {"content": content_for(body, i)},
                }
                for i in range(n)
            ]
            return Resp(200, {"choices": ch, "usage": u})

    return Ctx(client=C({}), vars={"model": "m"})


def test_json_mode_rejects_prose_around_json():
    from yunshu_verify.executors import chat_contract as cc

    good = chat_client(
        lambda b, i: (
            '{"name": "Ada", "age": 36}' if b.get("response_format") else "hello"
        )
    )
    cc.run(cell("json_mode"), good)
    bad = chat_client(
        lambda b, i: 'Sure! {"name": "Ada"}' if b.get("response_format") else "hello"
    )
    with pytest.raises(Fail, match="not JSON"):
        cc.run(cell("json_mode"), bad)


def test_n_choices_needs_distinct_samples_and_summed_usage():
    from yunshu_verify.executors import chat_contract as cc

    cc.run(cell("n_choices"), chat_client(lambda b, i: f"waves {i}"))
    with pytest.raises(Fail, match="identical"):
        cc.run(cell("n_choices"), chat_client(lambda b, i: "same"))
    with pytest.raises(Fail, match="total_tokens"):
        cc.run(
            cell("n_choices"),
            chat_client(
                lambda b, i: f"w{i}",
                usage={"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 99},
            ),
        )


def test_nightly_plan_skips_models_over_the_budget(capsys, monkeypatch):
    import argparse

    from yunshu_verify import cli, queue

    # the load estimate is injected: the real one reads each checkpoint, and this test is about the budget rule
    monkeypatch.setattr(queue, "_load_estimate", lambda entry, models_dir: 600.0)
    ns = argparse.Namespace(
        budget_min=50.0,
        priority=-1,
        dry_run=True,
        models_dir=None,
        results=None,
        day="all",
        report=False,
    )
    assert cli.cmd_nightly(ns) == 0
    out = capsys.readouterr().out
    assert "-> run" in out and "skipped (budget)" in out


def test_card_reads_always_on_thinking_and_deepseek_encoder(tmp_path):
    from yunshu_engine import model_card as mc

    glm = "{%- if add_generation_prompt -%}\n    <|assistant|>{{- '<think>' -}}\n{%- endif -%}"
    r = mc._reasoning(glm, {}, {})
    assert r["supported"] and r["default_enabled"] is True and r["toggle"] is None
    plain = mc._reasoning("{{ m.content }}", {}, {})
    assert plain == {"supported": False}
    (tmp_path / "config.json").write_text('{"model_type": "deepseek_v4"}')
    tpl = mc.chat_template_text(tmp_path)
    d = mc._reasoning(tpl, {}, {})
    assert (
        d["supported"]
        and d["toggle"] == "enable_thinking"
        and d["default_enabled"] is True
    )
    assert "tool_calls" in tpl


def test_kvcache_subclass_budget_helpers():
    from yunshu_verify.executors import _wire as w

    always = {
        "yunshu": {
            "reasoning": {"supported": True, "default_enabled": True, "toggle": None}
        }
    }
    toggled = {
        "yunshu": {
            "reasoning": {
                "supported": True,
                "default_enabled": True,
                "toggle": "enable_thinking",
            }
        }
    }
    assert (
        w.budget(always, 24) == 4096
        and w.budget(toggled, 24) == 24
        and w.budget({}, 24) == 24
    )
