"""Negative controls for the executor kinds compact_history, engagement_case, identity and long_ladder: each cell runs its real
executor through runner.run_cell against fake HTTP answers that carry one known-bad input, and must come out FAIL naming it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402


class Resp:
    def __init__(self, status=200, body=None, lines=None):
        self.status_code = status
        self._body = body
        self._lines = lines or []
        self.text = json.dumps(body) if body is not None else "\n".join(self._lines)

    def json(self):
        return self._body

    def read(self):
        return self.text.encode()

    def iter_lines(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Fake:
    """An httpx-style client: ``routes[(METHOD, path)]`` is a Resp or a callable of the request kwargs."""

    def __init__(self, routes):
        self.routes = routes

    def _go(self, method, path, **kw):
        h = self.routes[(method, path)]
        return h(kw) if callable(h) else h

    def get(self, path, **kw):
        return self._go("GET", path, **kw)

    def post(self, path, **kw):
        return self._go("POST", path, **kw)

    def request(self, method, path, **kw):
        return self._go(method, path, **kw)

    def stream(self, method, path, **kw):
        return self._go(method, path, **kw)


def chat(tokens, cached=0):
    """A chat answer: JSON for a plain request, a server-sent stream for ``stream: true``."""
    text = "".join(tokens)

    def answer(kw):
        if kw.get("json", {}).get("stream"):
            return Resp(
                lines=[
                    "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}),
                    "data: "
                    + json.dumps(
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 10,
                                "completion_tokens": len(tokens),
                                "prompt_tokens_details": {"cached_tokens": cached},
                            },
                        }
                    ),
                    "data: [DONE]",
                ]
            )
        return Resp(
            body={
                "choices": [
                    {
                        "message": {"content": text},
                        "logprobs": {
                            "content": [{"token": t, "logprob": 0.0} for t in tokens]
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }
        )

    return answer


def queue(answers):
    it = iter(answers)
    return lambda kw: next(it)(kw)


def ctx_for(routes, model="m"):
    return Ctx(client=Fake(routes), vars={"model": model, "nonce": "n1"})


def run(spec, routes):
    cell = parse_cell(
        "neg",
        {
            "covers": ["route:x"],
            "level": "L1",
            "target": ["server"],
            "est_s": 5,
            **spec,
        },
        "t.toml",
    )
    out, _ = runner.run_cell(cell, ctx_for(routes))
    return out


def test_compact_history_negative_control_no_compaction_item():
    # the history is sized right and warm, but the compaction answer is a plain message with no compaction item and no cached prefix
    routes = {
        ("GET", "/v1/models/m"): Resp(body={"context_length": 131072}),
        ("POST", "/v1/tokenize"): Resp(body={"count": 2000, "max_model_len": 131072}),
        ("POST", "/v1/chat/completions"): chat(["ok"]),
        ("POST", "/v1/responses/compact"): Resp(
            body={
                "output": [{"type": "message"}],
                "usage": {
                    "input_tokens": 2000,
                    "input_tokens_details": {"cached_tokens": 0},
                },
            }
        ),
    }
    out = run({"kind": "compact_history", "tokens": 2000}, routes)
    assert out.status == "FAIL"
    assert any("no compaction item in ['message']" in r for r in out.reasons)


def test_engagement_case_negative_control_counter_flat():
    # the request succeeds but the counter the optimization bumps never moves: a silent fallback
    routes = {
        ("GET", "/v1/yunshu/status"): Resp(
            body={"optimizations": {"one_token_greedy": {"count": 3}}}
        ),
        ("POST", "/v1/chat/completions"): Resp(body={"choices": []}),
    }
    out = run(
        {
            "kind": "engagement_case",
            "counters": ["one_token_greedy"],
            "request": [
                {
                    "method": "POST",
                    "path": "/v1/chat/completions",
                    "json": {"messages": []},
                }
            ],
        },
        routes,
    )
    assert out.status == "FAIL"
    assert any("'one_token_greedy' rose by 0" in r for r in out.reasons)


def test_identity_negative_control_repeat_differs_from_cold():
    # cold, repeat, partial and cold-again answers: the repeat of a unique prefix gives a different third token than the cold run
    routes = {
        ("GET", "/v1/models/m"): Resp(body={}),
        ("POST", "/v1/yunshu/cache/tiers/clear"): Resp(
            body={"cleared": [{"tier": "ram"}]}
        ),
        ("POST", "/v1/chat/completions"): queue(
            [
                chat(["A", "B", "C"]),
                chat(["A", "B", "D"]),
                chat(["A", "B", "C"]),
                chat(["A", "B", "C"]),
            ]
        ),
    }
    out = run({"kind": "identity", "mode": "apc", "max_tokens": 4}, routes)
    assert out.status == "FAIL"
    assert any("repeat vs cold: tokens differ at position 2" in r for r in out.reasons)


def _ladder_routes(reply):
    # a 64K rung whose reply names volume 1 where the asked shelf's volume is 19050: recall is wrong, the rung FAILs
    budget = 65536 - 160 - 64
    mem = {
        "mlx": {"active_bytes": 1 << 30, "peak_bytes": 1 << 30, "cache_bytes": 0},
        "process": {"footprint_bytes": 1 << 30, "compressed_bytes": 0},
        "owners": [],
        "total_gb": 64,
    }
    routes = {
        ("GET", "/v1/models/m"): Resp(
            body={"yunshu": {"context": {"effective": 131072}}}
        ),
        ("POST", "/v1/messages/count_tokens"): Resp(body={"input_tokens": budget}),
        ("POST", "/v1/chat/completions"): chat(reply),
        ("GET", "/v1/yunshu/memory"): Resp(body=mem),
        ("GET", "/debug/memory-census"): Resp(body={"holders": []}),
    }
    return routes


def test_long_ladder_negative_control_wrong_recall():
    routes = _ladder_routes(["1", "\n", "2"])
    out = run({"kind": "long_ladder", "rungs": [65536], "idle_s": 0}, routes)
    assert out.status == "FAIL"
    assert any(
        "rung 65536: recall wrong: shelf 2721 volume 19050" in r for r in out.reasons
    )


def test_long_ladder_wrong_recall_fixture_is_decidable_with_a_right_answer():
    # the twin of the control above: same fixture, right recall; without process.compressed_bytes the fixture could only end INCONCLUSIVE
    out = run(
        {"kind": "long_ladder", "rungs": [65536], "idle_s": 0},
        _ladder_routes(["19050"]),
    )
    assert out.status == "PASS", (out.status, out.reasons)
