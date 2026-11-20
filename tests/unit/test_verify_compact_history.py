"""compact_history against a stand-in server: it passes on a correct compaction and names each way a server can fail."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify.executors import Ctx, Fail, compact_history  # noqa: E402
from yunshu_verify.spec import Cell  # noqa: E402


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body, self.text = status, body, str(body)

    def json(self):
        return self._body


class Server:
    """Counts a word as 2 tokens; the window is 30000 tokens."""

    def __init__(self, cached_share=1.0, compaction=True, window=30000, one_pass=False):
        self.cached_share, self.compaction, self.window, self.one_pass = (
            cached_share,
            compaction,
            window,
            one_pass,
        )

    def post(self, path, json=None, timeout=None):
        if path == "/v1/tokenize":
            return Resp(
                200,
                {
                    "count": 2 * len(json["prompt"].split()),
                    "max_model_len": self.window,
                },
            )
        if path == "/v1/chat/completions":
            return Resp(
                200,
                {
                    "choices": [
                        {"message": {"content": "x"}, "finish_reason": "length"}
                    ],
                    "usage": {},
                },
            )
        n = 2 * sum(len(m["content"].split()) for m in json["input"])
        used = min(n, self.window) if self.one_pass else n
        return Resp(
            200,
            {
                "output": [{"type": "compaction"}]
                if self.compaction
                else [{"type": "message"}],
                "usage": {
                    "input_tokens": used,
                    "input_tokens_details": {
                        "cached_tokens": int(n * self.cached_share)
                    },
                },
            },
        )


def run(server, **params):
    cell = Cell(
        id="c",
        covers=("x",),
        level="L2",
        kind="compact_history",
        params={"tokens": 20000, **params},
    )
    return compact_history.run(cell, Ctx(client=server, vars={"model": "m"}))


def test_a_correct_compaction_passes_and_reports_the_window_case():
    out = run(Server())
    assert out.evidence["cached_tokens"] >= 0.8 * out.evidence["history_tokens"]
    assert out.evidence["over_window"]["input_tokens"] > 30000


@pytest.mark.parametrize(
    ("server", "text"),
    [
        (Server(cached_share=0.1), "not reusing the history's prefix cache"),
        (Server(compaction=False), "no compaction item"),
        (Server(one_pass=True), "summed no more than one window"),
    ],
)
def test_each_failure_is_named(server, text):
    with pytest.raises(Fail, match=text):
        run(server)


def test_a_large_window_skips_the_over_window_case_and_says_so():
    assert run(Server(window=200000)).evidence["over_window"].startswith("skipped")


def test_validate_rejects_a_bad_size():
    with pytest.raises(ValueError, match="tokens"):
        compact_history.validate(
            Cell(
                id="c",
                covers=("x",),
                level="L2",
                kind="compact_history",
                params={"tokens": 5},
            )
        )
