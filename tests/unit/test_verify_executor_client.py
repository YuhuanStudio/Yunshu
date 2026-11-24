"""The executors' one POST helper and the ladder cells' shared window / rung plan."""

import httpx
import pytest

from yunshu_verify.executors import Ctx, Fail
from yunshu_verify.executors import _ladder as ladder
from yunshu_verify.executors import long_ladder as ll
from yunshu_verify.executors import memory_ladder as ml
from yunshu_verify.executors._client import post_json, post_ok


def _ctx(status: int, body=None) -> Ctx:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body or {"ok": True})

    return Ctx(
        client=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://t")
    )


def test_post_ok_returns_the_response_on_200():
    assert post_ok(_ctx(200), "/x", json={}).json() == {"ok": True}
    assert post_json(_ctx(200, {"a": 1}), "/x", {}, timeout=5) == {"a": 1}


def test_post_ok_non_200_is_a_fail_naming_path_and_status():
    with pytest.raises(Fail, match=r"POST /x -> 503"):
        post_ok(_ctx(503), "/x", json={})


def test_ladders_share_one_plan_with_their_own_reserve():
    assert ml.model_window is ladder.model_window
    assert ll.plan([1024, 65536], 32768, 128) == ([1024], [(65536, ll_skip(32768))])
    # the memory ladder also needs the reply and a template margin inside the window
    assert ml.plan_rungs([32768], 32768, 128, 32)[0] == []
    assert ll.plan([32768], 32768, 128)[0] == [32768]
    assert ladder.plan_rungs([65536], None, 32)[0] == []


def ll_skip(window: int) -> str:
    return f"above the declared window of {window} tokens"
