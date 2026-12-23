"""The served check of the batched QSA selection (scripts/research/qsa_rows_decline_served.py): its counting and rates."""

import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).parents[2] / "scripts/research/qsa_rows_decline_served.py"
spec = importlib.util.spec_from_file_location("qsa_rows_decline_served", PATH)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_only_the_qsa_counters_and_only_what_changed():
    status = {
        "optimizations": {"qsa.planned.calls": {"count": 3}, "apc_x": {"count": 9}}
    }
    after = {"qsa.planned.calls": 7, "select.decline.qsa.planned.shape": 1}
    assert script.counters(status) == {"qsa.planned.calls": 3}
    assert script.gained(script.counters(status), after) == {
        "qsa.planned.calls": 4,
        "select.decline.qsa.planned.shape": 1,
    }
    assert script.gained(after, after) == {}


def test_the_decode_rate_leaves_out_each_first_token():
    rows = [
        {
            "sent": 0.0,
            "first": 1.0,
            "end": 3.0,
            "tokens": 11,
            "prompt_tokens": 5,
            "sha": "a",
        },
        {
            "sent": 0.0,
            "first": 2.0,
            "end": 5.0,
            "tokens": 11,
            "prompt_tokens": 5,
            "sha": "b",
        },
    ]
    got = script.summarize(rows)
    assert got["decode_tok_s"] == 5.0  # 20 tokens over 1.0 .. 5.0
    assert got["ttft_mean_s"] == 1.5 and got["ttft_max_s"] == 2.0


def test_each_row_and_repeat_has_its_own_text():
    seen = [
        m[0]["content"]
        for phase in ("short4", "long4")
        for rep in range(2)
        for m in script.phase_messages(phase, rep, 3)
    ]
    assert len(seen) == len(set(seen)) == 16
    assert len(script.phase_messages("long1", 0, 3)) == 1


def test_a_port_someone_else_listens_on_gets_no_request(monkeypatch):
    groups = {10: 10, 11: 10, 99: 99}
    monkeypatch.setattr(script.os, "getpgid", groups.__getitem__)
    assert script.own([], 10) is False  # not up yet
    assert script.own([10, 11], 10) is True  # the server and a child of its group
    with pytest.raises(RuntimeError, match="99"):
        script.own([99], 10)
    with pytest.raises(RuntimeError, match="99"):
        script.own([10, 99], 10)


def test_every_request_the_phases_send_is_one_the_server_accepts():
    from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest

    for phase in ("short4", "tool4", "long1", "long4"):
        for messages in script.phase_messages(phase, 0, 3):
            ChatCompletionRequest.model_validate(script.request_body("m", messages, 8))
