"""The five cells that replaced verify_logit_bias / verify_penalties / verify_sampling_constraints / verify_prefill_guard /
verify_mtp_spec (specs/sampling.toml), run through the real executors against a toy server written as an httpx mock
transport (CPU, no model). Each cell has a model that behaves and a broken twin that ignores the feature and must FAIL;
a verdict that cannot fail proves nothing. The real model receipts are pending (the cells are declared, not yet run on a GPU)."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors, runner  # noqa: E402
from yunshu_verify.executors import Ctx, http_case  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402

CELLS = {c.id: c for c in load_cells()}
FIRST_ID = 7  # the toy tokenizer's id of the word the toy model starts with
CAP = 12
TOY_WORDS = 8  # the toy counts words; the real server counts tokens (more of them for the same text)


def _chat_body(text: str, first_token: str | None = None) -> dict:
    msg = {"role": "assistant", "content": text}
    ch = {"index": 0, "message": msg, "finish_reason": "stop"}
    if first_token is not None:
        ch["logprobs"] = {"content": [{"token": first_token, "logprob": -0.1}]}
    return {"choices": [ch], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}


class Toy:
    """A server whose answer depends on the sampling fields the way the real one must; ``broken`` ignores all of them."""

    def __init__(
        self,
        *,
        broken: bool = False,
        cap: bool = False,
        drafting_changes_output: bool = False,
    ):
        self.broken = broken
        self.cap = cap  # the server runs with the operator prefill cap
        self.draft_on = False
        self.drafting_changes_output = drafting_changes_output

    def client(self) -> httpx.Client:
        return httpx.Client(
            transport=httpx.MockTransport(self.handle), base_url="http://toy"
        )

    def _prompt_words(self, path: str, body: dict) -> int:
        if path == "/v1/responses":
            return len(str(body.get("input", "")).split())
        return sum(len(str(m["content"]).split()) for m in body["messages"])

    def handle(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if req.url.path == "/v1/tokenize":
            return httpx.Response(
                200, json={"tokens": [FIRST_ID] if body["prompt"] == "Blue" else [99]}
            )
        if req.url.path in ("/v1/messages", "/v1/responses"):
            over = self.cap and self._prompt_words(req.url.path, body) > TOY_WORDS
            if over and not self.broken:
                return httpx.Response(413, json={"detail": "prefill limit"})
            return httpx.Response(200, json={"id": "x"})
        text, first = self._answer(body)
        if isinstance(text, int):
            return httpx.Response(text, json={"detail": "bad request"})
        if (
            self.cap
            and self._prompt_words(req.url.path, body) > TOY_WORDS
            and not self.broken
        ):
            return httpx.Response(413, json={"detail": "prefill limit"})
        if self.draft_on and self.drafting_changes_output:
            text += " (drafted)"
        out = _chat_body(text, first)
        if body.get("logprobs") and "banana" in body["messages"][-1]["content"]:
            # the reported logprob of the 2nd token is the one drawn from the penalised logits (a presence penalty lowers it)
            pp = 0 if self.broken else body.get("presence_penalty", 0)
            out["choices"][0]["logprobs"] = {
                "content": [{"token": "banana", "logprob": -0.1}] * 2
                + [{"token": "banana", "logprob": -0.1 - pp}]
            }
            out["choices"][0]["logprobs"]["content"][1]["logprob"] = -0.1 - pp
        return httpx.Response(200, json=out)

    def _answer(self, body: dict):
        fields = {} if self.broken else body
        bias = {int(k): v for k, v in (fields.get("logit_bias") or {}).items()}
        fp, pp = fields.get("frequency_penalty", 0), fields.get("presence_penalty", 0)
        if not self.broken and not (
            -2 <= fp <= 2 and -2 <= pp <= 2
        ):  # the real API schema bounds both
            return 422, None
        user = body["messages"][-1]["content"]
        if "banana" in user:
            if fp or pp:
                return "banana yellow fruit tastes sweet and creamy today", None
            return "banana " * 20, None
        if "daytime sky" in user:
            if bias.get(FIRST_ID, 0) <= -100:
                return "Clear skies", "Clear"
            return "Blue skies", "Blue"
        if "your day" in user:
            if fields.get("top_k") == 1:
                return "I am a program.", None
            return f"Sample from seed {body.get('seed')}.", None
        return "ok", None


def _run(cell_id: str, toy: Toy):
    out, _ = runner.run_cell(
        CELLS[cell_id], Ctx(client=toy.client(), vars={"model": "toy"})
    )
    return out


@pytest.mark.parametrize(
    "cell_id",
    [
        "sampling_logit_bias",
        "sampling_penalties",
        "sampling_top_k_p_min_p",
        "prefill_guard_refuses_over_cap",
    ],
)
def test_cell_passes_a_server_that_honours_the_field(cell_id):
    out = _run(cell_id, Toy(cap=cell_id.startswith("prefill")))
    assert out.status == "PASS", out.reasons


@pytest.mark.parametrize(
    ("cell_id", "reason"),
    [
        ("sampling_logit_bias", "choices.0.logprobs.content.0.token"),
        ("sampling_penalties", "choices.0.message.content"),
        ("sampling_top_k_p_min_p", "choices.0.message.content"),
        ("prefill_guard_refuses_over_cap", "413"),
    ],
)
def test_cell_fails_a_server_that_ignores_the_field(cell_id, reason):
    # known-bad input: the broken twin ignores logit_bias / penalties / top_k and the prefill cap
    out = _run(cell_id, Toy(broken=True, cap=cell_id.startswith("prefill")))
    assert out.status == "FAIL" and reason in " ".join(out.reasons), out.reasons


def test_prefill_cell_sets_the_cap_in_its_own_environment():
    assert dict(CELLS["prefill_guard_refuses_over_cap"].env) == {
        "YUNSHU_MAX_PREFILL_TOKENS": str(CAP)
    }


def _phase_cells():
    """The two phases of mtp_spec_identity as plain http_case cells (the restart itself needs a server; the judging is the steps')."""
    cell = CELLS["mtp_spec_identity"]
    out = []
    for ph in cell.params["phases"]:
        steps = [
            {**s, "expect": [e for e in s["expect"] if "log" not in e]}
            for s in ph["step"]
        ]
        out.append(
            dataclasses.replace(cell, kind="http_case", params={"step": steps}, env=())
        )
    return out


def _mtp_prompts_toy(toy: Toy) -> Toy:
    def handle(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        text = (
            "Fish." if "ocean" in body["messages"][-1]["content"] else "def fib(): pass"
        )
        if toy.draft_on and toy.drafting_changes_output:
            text += " (drafted)"
        r = _chat_body(text)
        r["choices"][0]["logprobs"] = {"content": [{"token": text, "logprob": -0.5}]}
        return httpx.Response(200, json=r)

    toy.handle = handle  # type: ignore[method-assign]
    return toy


@pytest.mark.parametrize(("changes", "status"), [(False, "PASS"), (True, "FAIL")])
def test_mtp_spec_identity_compares_drafting_on_with_off(changes, status):
    # known-bad input (changes=True): with drafting on the model answers differently from drafting off
    toy = _mtp_prompts_toy(Toy(drafting_changes_output=changes))
    on, off = _phase_cells()
    saved: dict = {"model": "toy"}
    toy.draft_on = True
    first = http_case.run(on, Ctx(client=toy.client(), vars=saved), saved)
    toy.draft_on = False
    try:
        second = http_case.run(off, Ctx(client=toy.client(), vars=saved), saved)
        verdict = "PASS" if first.status == second.status == "PASS" else "FAIL"
    except executors.Fail:
        verdict = "FAIL"
    assert verdict == status


def test_mtp_spec_identity_pins_the_drafter_and_compares_text_and_logprobs():
    cell = CELLS["mtp_spec_identity"]
    p1, p2 = cell.params["phases"]
    assert p1["env"] == {"YUNSHU_DRAFT": "mtp"} and p2["env"] == {"YUNSHU_DRAFT": "off"}
    for s in p2["step"]:
        subjects = {e.get("json") for e in s["expect"]}
        assert {"choices.0.message.content", "choices.0.logprobs.content"} <= subjects
