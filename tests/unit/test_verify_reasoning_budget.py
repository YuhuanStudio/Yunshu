"""An always-reasoning model (catalog trait reasoning_cannot_disable): the reserve on output-token limits and the BUDGET report. A stub server stands for it."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import reasoning_budget as rb  # noqa: E402
from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx, Fail, Outcome  # noqa: E402
from yunshu_verify.spec import Cell  # noqa: E402

THINK = 300  # the stub reasons for this many tokens before it answers


def stub(seen: list):
    """/v1/chat/completions of a model that always reasons THINK tokens first: under that limit the answer is empty, finish length, reasoning present."""

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content)
        seen.append(body)
        limit = body.get("max_tokens", 10_000)
        if "messages" in body and body["messages"][0]["content"].startswith(
            "Reply with the single word"
        ):
            used = THINK
        else:
            used = THINK + 10
        if request.url.path == "/v1/messages":
            if limit < used:
                return httpx.Response(
                    200,
                    json={
                        "stop_reason": "max_tokens",
                        "content": [{"type": "thinking", "thinking": "hmm"}],
                        "usage": {"output_tokens": limit},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "ok"}],
                    "usage": {"output_tokens": used},
                },
            )
        if limit < used:
            msg = {
                "role": "assistant",
                "content": "",
                "reasoning_content": "let me think",
            }
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": msg, "finish_reason": "length"}],
                    "usage": {"completion_tokens": limit},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "ok",
                            "reasoning_content": "done",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": used},
            },
        )

    return handler


def client(seen):
    return httpx.Client(
        base_url="http://stub", transport=httpx.MockTransport(stub(seen))
    )


ENTRY = {"id": "m", "traits": ["chat", rb.TRAIT]}
BODY = {
    "model": "m",
    "messages": [{"role": "user", "content": "say ok"}],
    "max_tokens": 8,
}


def test_a_model_without_the_trait_gets_its_plain_client():
    c = client([])
    assert rb.wrap(c, {"id": "x", "traits": ["chat"]}, "x", {}) is c


def test_the_reserve_is_measured_from_the_models_own_reasoning_and_added_to_the_limit():
    seen: list = []
    notes: dict = {}
    c = rb.wrap(client(seen), ENTRY, "m", notes)
    assert (
        notes["reasoning_reserve_tokens"] == rb.clamp(rb.SAFETY * (THINK + 10))
        and len(notes["reasoning_probe_tokens"]) == 3
    )
    r = c.post("/v1/chat/completions", json=BODY)
    # 8 tokens would have been all reasoning
    assert r.json()["choices"][0]["message"]["content"] == "ok"
    # the caller's body is never mutated
    assert (
        seen[-1]["max_tokens"] == 8 + notes["reasoning_reserve_tokens"]
        and BODY["max_tokens"] == 8
    )


def test_a_catalog_stated_reserve_replaces_the_measurement_and_exact_cells_opt_out():
    notes: dict = {"current_cell_params": {"max_tokens_exact": True}}
    seen: list = []
    c = rb.wrap(client(seen), {**ENTRY, "reasoning_reserve_tokens": 700}, "m", notes)
    assert notes["reasoning_reserve_tokens"] == 700 and not seen  # no probe request
    c.post("/v1/chat/completions", json=BODY)
    assert seen[-1]["max_tokens"] == 8  # the cell asserts the exact count
    notes["current_cell_params"] = {}
    c.post("/v1/chat/completions", json=BODY)
    assert seen[-1]["max_tokens"] == 708
    c.post("/v1/embeddings", json={"max_tokens": 5})  # not an output-limited route
    assert seen[-1]["max_tokens"] == 5


def test_scale_body_covers_every_wire_name_for_the_limit():
    assert rb.scale_body("/v1/responses", {"max_output_tokens": 10}, 100) == (
        {"max_output_tokens": 110},
        True,
    )
    assert rb.scale_body(
        "/api/chat", {"options": {"num_predict": 20, "seed": 1}}, 100
    ) == ({"options": {"num_predict": 120, "seed": 1}}, True)
    assert rb.scale_body(
        "/v1/chat/completions", {"max_completion_tokens": 4, "max_tokens": 6}, 100
    )[0] == {"max_completion_tokens": 104, "max_tokens": 106}
    assert rb.scale_body("/v1/chat/completions", {"messages": []}, 100) == (
        {"messages": []},
        False,
    )


def test_exhausted_judges_each_wire_by_empty_length_and_reasoning():
    cut = {
        "choices": [
            {
                "message": {"content": "", "reasoning_content": "x"},
                "finish_reason": "length",
            }
        ]
    }
    assert rb.exhausted("/v1/chat/completions", cut)
    # nothing was reasoned: an engine fault
    assert not rb.exhausted(
        "/v1/chat/completions",
        {
            "choices": [
                {
                    "message": {"content": "", "reasoning_content": ""},
                    "finish_reason": "length",
                }
            ]
        },
    )
    # it answered
    assert not rb.exhausted(
        "/v1/chat/completions",
        {
            "choices": [
                {
                    "message": {"content": "hi", "reasoning_content": "x"},
                    "finish_reason": "length",
                }
            ]
        },
    )
    assert not rb.exhausted(
        "/v1/chat/completions",
        {
            "choices": [
                {
                    "message": {"content": "", "reasoning_content": "x"},
                    "finish_reason": "stop",
                }
            ]
        },
    )
    assert rb.exhausted(
        "/v1/messages",
        {
            "stop_reason": "max_tokens",
            "content": [{"type": "thinking", "thinking": "x"}],
        },
    )
    assert rb.exhausted(
        "/api/chat",
        {"done_reason": "length", "message": {"content": "", "thinking": "x"}},
    )
    assert rb.exhausted(
        "/v1/responses",
        {
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"type": "reasoning", "summary": [{"text": "x"}]}],
        },
    )
    sse = 'data: {"choices":[{"delta":{"reasoning_content":"hm"}}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n'
    assert rb.exhausted_stream(sse)


def asks_content(ctx, path="/v1/chat/completions"):
    r = ctx.client.post(path, json=BODY)
    if not r.json()["choices"][0]["message"]["content"]:
        raise Fail("json choices.0.message.content = '' fails nonempty True")


def test_an_empty_length_cut_answer_with_reasoning_is_budget_not_a_model_fail(
    monkeypatch,
):
    """The 2026-11-30 Inkling bring-up: 39 cells FAILed 'content = empty' while the model was still reasoning. Without the reserve (a plain client) the same cell is BUDGET."""
    seen: list = []
    cell = Cell(id="api_chat_misc", covers=("x",), level="L1", kind="stub")
    monkeypatch.setattr(
        runner.executors, "executor", lambda kind: lambda c, ctx: asks_content(ctx)
    )
    # reserve 0: the budget is what the cell asked for
    plain = Ctx(client=rb.BudgetClient(client(seen), 0, {}), notes={})
    plain.client._notes = plain.notes
    out, _ = runner.run_cell(cell, plain)
    assert (
        out.status == "INCONCLUSIVE"
        and out.reasons[0].startswith("BUDGET:")
        and out.evidence["budget"] is True
    )
    # the original failure stays on record
    assert "fails nonempty" in " ".join(out.reasons)
    # a real FAIL (the model answered, wrongly) is still a FAIL, and the reserve turns the budget case into a pass
    notes: dict = {}
    ctx = Ctx(client=rb.wrap(client(seen), ENTRY, "m", notes), notes=notes)
    out, _ = runner.run_cell(cell, ctx)
    assert out.status == "PASS"
    monkeypatch.setattr(
        runner.executors,
        "executor",
        lambda kind: lambda c, ctx: (_ for _ in ()).throw(Fail("wrong answer")),
    )
    out, _ = runner.run_cell(cell, ctx)
    assert out.status == "FAIL" and out.reasons == ["wrong answer"]


def test_budget_hits_of_an_earlier_cell_never_color_the_next_one(monkeypatch):
    notes = {
        "budget_hits": [{"cell": "earlier", "path": "/v1/chat/completions"}],
        "current_cell": "later",
    }
    assert rb.judge(notes, Outcome("FAIL", ["x"]), Outcome).status == "FAIL"
    out = Outcome("PASS")
    notes["budget_hits"] = [{"cell": "later", "path": "/v1/messages"}]
    assert rb.judge(notes, out, Outcome) is out  # a passing cell stays passing


def test_the_run_verdict_of_a_budget_only_run_is_inconclusive():
    assert runner.verdict(["PASS", "INCONCLUSIVE"]) == "INCONCLUSIVE"


@pytest.mark.parametrize(
    "measured,want",
    [([], rb.RESERVE_DEFAULT), ([10], rb.RESERVE_MIN), ([5000], rb.RESERVE_MAX)],
)
def test_calibration_clamps_and_falls_back(measured, want):
    class C:
        def __init__(self):
            self.i = 0

        def post(self, url, json=None):
            self.i += 1
            if not measured:
                raise httpx.ConnectError("down")
            return httpx.Response(
                200, json={"usage": {"completion_tokens": measured[0]}}
            )

    assert rb.calibrate(C(), "m")[0] == want


def test_executors_whose_claim_is_a_token_count_never_scale():
    seen: list = []
    notes: dict = {"current_cell_kind": "declp"}
    c = rb.wrap(client(seen), {**ENTRY, "reasoning_reserve_tokens": 700}, "m", notes)
    c.post("/v1/chat/completions", json=BODY)
    assert seen[-1]["max_tokens"] == 8  # logprob-per-token: the count is the claim
    notes["current_cell_kind"] = "http_case"
    c.post("/v1/chat/completions", json=BODY)
    assert seen[-1]["max_tokens"] == 708
