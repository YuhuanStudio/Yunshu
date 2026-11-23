"""Negative controls for the executor kinds modal_embed, modality, needle and probe: each runs the real executor on a known-bad input and asserts FAIL."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402


class _Resp:
    def __init__(self, code, body):
        self.status_code = code
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class _Stream:
    def __init__(self, lines):
        self.status_code = 200
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_lines(self):
        yield from self._lines


class _Client:
    def __init__(self, post=None, get=None, stream=None):
        self._post, self._get, self._stream = post, get, stream

    def post(self, path, **kw):
        return self._post(path, **kw)

    def get(self, path, **kw):
        return self._get(path, **kw) if self._get else _Resp(200, {})

    def stream(self, method, path, **kw):
        return self._stream(path, **kw)


def _cell(kind, **params):
    return parse_cell(
        "neg",
        {"covers": ["negctrl:" + kind], "level": "L1", "kind": kind, **params},
        "negctrl.toml",
    )


def test_modal_embed_zero_vector_is_fail():
    # a batch whose embeddings are all zero vectors: the executor must refuse it, naming the zero vector
    def post(path, **kw):
        n = len(kw["json"]["input"])
        return _Resp(
            200,
            {"data": [{"index": i, "embedding": [0.0, 0.0, 0.0]} for i in range(n)]},
        )

    ctx = Ctx(client=_Client(post=post), vars={"model": "m"})
    out, _ = runner.run_cell(_cell(kind="modal_embed"), ctx)
    assert out.status == "FAIL" and "zero vector" in " ".join(out.reasons), out


def test_modality_scoring_flat_scores_is_fail():
    # /v1/score gives the paraphrase the same score as the unrelated text: the paraphrase must score higher
    def post(path, **kw):
        if path == "/v1/score":
            return _Resp(200, {"data": [{"score": 0.5}]})
        return _Resp(200, {"data": [{"label": "negative"}]})

    ctx = Ctx(client=_Client(post=post), vars={"model": "m"})
    out, _ = runner.run_cell(_cell(kind="modality", mode="scoring"), ctx)
    assert out.status == "FAIL" and "the paraphrase scores" in " ".join(out.reasons), (
        out
    )


def test_needle_reply_without_ledger_volume_is_fail():
    # every reply is an unrelated refusal: no item holds its ledger volume
    def post(path, **kw):
        return _Resp(
            200,
            {
                "choices": [
                    {"message": {"content": "I cannot tell."}, "finish_reason": "stop"}
                ]
            },
        )

    ctx = Ctx(client=_Client(post=post), vars={"model": "m"})
    out, _ = runner.run_cell(_cell(kind="needle", facts=[50], items=2), ctx)
    assert out.status == "FAIL" and "lacked the ledger volume" in " ".join(
        out.reasons
    ), out


def test_probe_short_generation_is_fail(tmp_path):
    # every stream stops after three tokens: the counters of a stopped generation cannot be compared
    log = tmp_path / "server.log"
    log.write_text("", encoding="utf-8")
    lines = [
        'data: {"choices":[{"delta":{"content":"a"},"logprobs":{"content":[{"token":"a"}]}}]}',
        'data: {"choices":[{"delta":{"content":"b"},"logprobs":{"content":[{"token":"b"}]}}]}',
        'data: {"choices":[{"delta":{"content":"c"},"logprobs":{"content":[{"token":"c"}]}}]}',
        "data: [DONE]",
    ]

    def stream(path, **kw):
        return _Stream(lines)

    ctx = Ctx(
        client=_Client(stream=stream), vars={"model": "m", "server_log": str(log)}
    )
    out, _ = runner.run_cell(
        _cell(kind="probe", prompts=[{"name": "prose", "text": "Tell me a story."}]),
        ctx,
    )
    assert out.status == "FAIL" and "the generation stopped after 3 tokens" in " ".join(
        out.reasons
    ), out
