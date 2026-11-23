"""VF-NEGCTRL set 4: a negative control for proxy, reasoning_split, round_profile and sdk_case.

Each test runs the kind's real executor through runner.run_cell against a fake served model (httpx.MockTransport) that
returns one known-bad result, and asserts the cell is FAIL with a reason naming that bad input. No server, no GPU, no mlx.
"""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402


def _ctx(handler, **extra_vars) -> Ctx:
    client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://mock"
    )
    return Ctx(client=client, vars={"model": "mock", "nonce": "n0", **extra_vars})


def _json(body: dict) -> httpx.Response:
    return httpx.Response(200, json=body)


def test_proxy_needle_fails_when_tokenize_returns_no_gold_ids():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/tokenize":
            return _json(
                {"tokens": []}
            )  # the bad input: the gold answer has no token ids
        return httpx.Response(404, json={})

    cell = parse_cell(
        "needle",
        {
            "covers": ["x"],
            "level": "L1",
            "kind": "proxy",
            "target": ["server"],
            "est_s": 5,
            "needle_depths": [0.5],
        },
        "t.toml",
    )
    out, _ = runner.run_cell(cell, _ctx(handler))
    assert out.status == "FAIL"
    assert any("returned no token ids for the gold answer" in r for r in out.reasons)


def test_reasoning_split_fails_when_a_marker_leaks_into_content():
    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path == "/v1/models/mock":
            return _json({"yunshu": {"reasoning": {"supported": False}}})
        if (
            path == "/v1/chat/completions"
        ):  # the bad input: a closing marker in the answer text
            return _json(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "42 </think>",
                                "reasoning_content": "",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"completion_tokens": 4},
                }
            )
        if path == "/v1/apply-template":
            return _json({"prompt": "p"})
        if path == "/v1/completions":
            return _json(
                {"choices": [{"text": "42 </think>", "finish_reason": "stop"}]}
            )
        return httpx.Response(404, json={})

    cell = parse_cell(
        "split",
        {
            "covers": ["x"],
            "level": "L1",
            "kind": "reasoning_split",
            "target": ["server"],
            "est_s": 5,
            "prompt": "What is 17 plus 25? Reply with just the number.",
        },
        "t.toml",
    )
    out, _ = runner.run_cell(cell, _ctx(handler))
    assert out.status == "FAIL"
    assert any("a thinking marker leaked into content" in r for r in out.reasons)


def test_round_profile_fails_when_the_log_has_no_timeline_records(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(
        "serving on 127.0.0.1\n"
    )  # the bad input: a log without the GPU-idle / host-time records

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models/mock":
            return _json({})
        if req.url.path == "/v1/chat/completions":
            return _json(
                {
                    "choices": [
                        {"message": {"content": "once upon"}, "finish_reason": "stop"}
                    ],
                    "usage": {"completion_tokens": 3},
                }
            )
        return httpx.Response(404, json={})

    cell = parse_cell(
        "profile",
        {
            "covers": ["x"],
            "level": "L1",
            "kind": "round_profile",
            "target": ["server"],
            "est_s": 5,
            "facts": [70],
            "max_tokens": 768,
        },
        "t.toml",
    )
    out, _ = runner.run_cell(cell, _ctx(handler, server_log=str(log)))
    assert out.status == "FAIL"
    assert any("missing normal timeline host-gap evidence" in r for r in out.reasons)


def test_sdk_case_fails_when_the_parsed_result_breaks_its_expectation():
    def handler(req: httpx.Request) -> httpx.Response:
        if (
            req.url.path == "/v1/chat/completions"
        ):  # the bad input: zero completion tokens for a 4-token request
            return _json(
                {
                    "id": "c1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "mock",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": ""},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 0,
                        "total_tokens": 3,
                    },
                }
            )
        return httpx.Response(404, json={})

    cell = parse_cell(
        "sdk",
        {
            "covers": ["x"],
            "level": "L1",
            "kind": "sdk_case",
            "target": ["server"],
            "est_s": 5,
            "sdk": "openai",
            "step": [
                {
                    "call": "chat.completions.create",
                    "args": {
                        "model": "${model}",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 4,
                    },
                    "expect": [{"json": "usage.completion_tokens", "gte": 1}],
                }
            ],
        },
        "t.toml",
    )
    out, _ = runner.run_cell(cell, _ctx(handler))
    assert out.status == "FAIL"
    assert out.reasons and out.reasons[0].startswith("step 0 chat.completions.create:")
    assert "usage.completion_tokens" in out.reasons[0]
