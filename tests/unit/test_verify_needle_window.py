"""ab_needle never sends a context over the model's window (gemma-3-1b: 32K window, 53,746 tokens sent -> HTTP 400 on the base arm)."""

import httpx

from yunshu_verify.executors import Ctx, needle
from yunshu_verify.spec import Cell


def _cell():
    return Cell(
        id="ab_needle",
        covers=(),
        level="L2",
        kind="needle",
        params={"facts": [2300, 9200], "items": 2},
    )


def _ctx(window, count_for, posted):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/count_tokens"):
            return httpx.Response(200, json={"input_tokens": count_for})
        if request.method == "POST":
            posted.append(request.url.path)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "17 24"}}], "usage": {}}
        )

    return Ctx(
        client=httpx.Client(
            transport=httpx.MockTransport(handler), base_url="http://t"
        ),
        model={"max_context": window},
        vars={"model": "m", "card": {}},
    )


def test_every_context_above_the_window_is_not_applicable_and_nothing_is_sent(tmp_path):
    posted: list = []
    ctx = _ctx(32768, 53746, posted)
    assert needle.run(_cell(), ctx) is None
    assert posted == []
