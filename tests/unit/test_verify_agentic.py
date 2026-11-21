"""M12: teacher-forced agentic transcript replay (pure helpers, executor against a fake server, A/B stage)."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import agentic  # noqa: E402
from yunshu_verify.abstages import ExtraStages  # noqa: E402
from yunshu_verify.executors import Ctx, Fail  # noqa: E402
from yunshu_verify.executors import agentic as ex
from yunshu_verify.spec import Cell  # noqa: E402

CORPUS = agentic.load_corpus()
GOOD_CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "read_file", "arguments": json.dumps({"path": "a.md"})},
}


def _resp(j, status=200):
    return SimpleNamespace(status_code=status, text=str(j), json=lambda: j)


def render(msgs, gen, broken=False):
    ids = [1]
    for m in msgs:
        ids += [999, 998] if m["role"] == "assistant" else [10 + len(ids)]
        ids += [
            sum(map(ord, json.dumps(m, sort_keys=True))) % 5000 + 100 + k
            for k in range(3)
        ]
    if broken and not gen:  # the full rendering rewrites the prefix: not a token prefix
        ids[1] += 1
    return ids + ([999, 998] if gen else [])


class Client:
    def __init__(self, lp=-0.5, broken=False, short_rows=False, calls=None, shift=0.0):
        self.lp, self.broken, self.short_rows, self.shift = (
            lp,
            broken,
            short_rows,
            shift,
        )
        self.calls = [GOOD_CALL] if calls is None else calls

    def get(self, path, **k):
        return _resp({"yunshu": {"tools": {"supported": True}}})

    def post(self, path, json=None, **k):
        if path == "/v1/tokenize":
            return _resp(
                {
                    "tokens": render(
                        json["messages"], json["add_generation_prompt"], self.broken
                    )
                }
            )
        ids = render(json["messages"], True)
        if "prompt_logprobs" in json:
            rows = [None] + [
                {
                    "token_id": t,
                    "logprob": self.lp + self.shift * (i % 2),
                    "top_logprobs": [
                        {"token_id": t, "logprob": self.lp},
                        {"token_id": 7, "logprob": -3.0},
                    ],
                }
                for i, t in enumerate(ids[1:])
            ]
            rows = rows[:-1] if self.short_rows else rows
            return _resp({"choices": [{"prompt_logprobs": rows}]})
        return _resp(
            {
                "choices": [
                    {
                        "message": {"content": "", "tool_calls": self.calls},
                        "finish_reason": "tool_calls" if self.calls else "stop",
                    }
                ],
                "usage": {},
            }
        )


def _cell():
    return Cell(
        id="ab_agentic", covers=("x",), level="L2", kind="agentic", params={"topk": 2}
    )


def _run(client, sink=None):
    return ex.run(
        _cell(),
        Ctx(
            client=client, vars={"model": "m"}, notes={"ab_sink": sink} if sink else {}
        ),
    )


def test_gold_span_and_not_a_prefix():
    assert agentic.gold_span([1, 2], [1, 2, 3, 4]) == (2, 4)
    with pytest.raises(ValueError):
        agentic.gold_span([1, 9], [1, 2, 3])
    with pytest.raises(ValueError):
        agentic.gold_span([1, 2], [1, 2])


def test_corpus_turns_include_tool_and_text_turns():
    t = CORPUS["transcripts"][0]["messages"]
    kinds = [agentic.is_tool_turn(t[i]) for i in agentic.turns(t)]
    assert kinds == [True, True, True, False]


def test_trunc_kld_zero_when_equal_and_positive_when_not():
    a = [[1, -0.5], [2, -1.5]]
    assert agentic.trunc_kld(a, a) == pytest.approx(0.0, abs=1e-12)
    assert agentic.trunc_kld(a, [[1, -2.0], [2, -0.2]]) > 0.1


def test_score_turn_rejects_a_row_for_another_token():
    rows = [None, {"token_id": 5, "logprob": -1.0}]
    with pytest.raises(ValueError):
        agentic.score_turn(rows, [0, 6], 1, 2)


def test_run_scores_every_turn_and_grammar():
    got = {}
    out = _run(Client(), lambda cid, d: got.update(d))
    n = sum(len(agentic.turns(t["messages"])) for t in CORPUS["transcripts"])
    assert len(got["turns"]) == n == out.evidence["turns"]
    assert got["grammar_valid"] == 1.0
    assert all(len(t["lp"]) == len(t["top"]) > 0 for t in got["turns"].values())


def test_negative_control_template_that_is_not_a_prefix_fails():
    assert _cell().kind == "agentic"
    with pytest.raises(Fail, match="not a token prefix"):
        _run(Client(broken=True))


def test_negative_control_missing_prompt_logprobs_rows_fails():
    with pytest.raises(Fail, match="prompt_logprobs rows"):
        _run(Client(short_rows=True))


def test_negative_control_invalid_tool_call_fails_alone():
    bad = {
        "id": "c",
        "type": "function",
        "function": {"name": "read_file", "arguments": "{}"},
    }
    with pytest.raises(Fail, match="required argument"):
        _run(Client(calls=[bad]))


def test_invalid_call_in_an_ab_arm_lowers_the_rate_instead_of_raising():
    got = {}
    bad = {
        "id": "c",
        "type": "function",
        "function": {"name": "nope", "arguments": "{}"},
    }
    _run(Client(calls=[bad]), lambda cid, d: got.update(d))
    assert got["grammar_valid"] == 0.0 and got["grammar_problems"]


def _capture(**k):
    got = {}
    _run(Client(**k), lambda cid, d: got.update(d))
    return got


def test_compare_identical_arms_is_ok():
    a = _capture()
    r = agentic.compare(a, copy.deepcopy(a))
    assert r["ok"] and not r["moved"] and not r["missing"]
    assert all(v["mean_kld"] == 0 for v in r["numbers"]["turns"].values())


def test_compare_negative_controls_moved_logprob_and_grammar_and_missing_turn():
    a = _capture()
    r = agentic.compare(a, _capture(shift=-0.4))
    assert not r["ok"] and any("gold logprob" in m for m in r["moved"])
    worse = copy.deepcopy(a)
    worse["grammar_valid"] = 0.5
    assert any("grammar validity fell" in m for m in agentic.compare(a, worse)["moved"])
    gone = copy.deepcopy(a)
    gone["turns"].pop(next(iter(gone["turns"])))
    assert agentic.compare(a, gone)["missing"]


class _Stub(ExtraStages):
    def __init__(self, caps, fail=(), infra=(), na=None):
        self.caps, self._r, self.na = caps, (list(fail), list(infra)), na

    def events(self, kind, *, timing, arm=None, cell=None, rounds=None):
        if self.na is None:
            return [{"variant": f"{arm}.r0", "status": "PASS", "reasons": []}]
        return [{"variant": f"{arm}.r0", "status": "N/A", "reasons": [self.na]}]

    def hard(self, cells, arms, *, timing):
        return self._r

    def capture(self, arm, cell):
        return self.caps.get(arm)

    def stage_result(self, name, fail, infra, numbers, inconclusive=None):
        return {"name": name, "fail": fail, "infra": infra, "numbers": numbers}


def test_stage_fails_closed_on_a_missing_capture_and_on_drift():
    a = _capture()
    assert _Stub({"base": a, "cand": copy.deepcopy(a)}).stage_agentic()["fail"] == []
    assert _Stub({"base": a}).stage_agentic()["infra"]
    drift = _Stub({"base": a, "cand": _capture(shift=-0.4)}).stage_agentic()
    assert drift["fail"]


def test_stage_is_registered_in_ab():
    from yunshu_verify import ab

    assert ab.STAGES["agentic"]["cells"] == ("ab_agentic",) and "agentic" in ab.SUITES


def test_stage_is_not_applicable_when_the_card_has_no_tools():
    r = _Stub({}, na="card declares no tool support").stage_agentic()
    assert r["status"] == "N/A" and "no tool support" in r["reasons"][0]


def test_overall_treats_a_not_applicable_stage_as_neutral_and_all_na_as_na():
    from yunshu_verify import ab

    ok = {"name": "smoke", "status": "PASS"}
    na = {"name": "agentic", "status": "N/A"}
    assert ab.overall([ok, na], ["smoke", "agentic"]) == ("PASS", 0)
    assert ab.overall([na], ["agentic"]) == ("N/A", 0)
    assert (
        ab.overall([{"name": "smoke", "status": "FAIL"}, na], ["smoke", "agentic"])[0]
        == "FAIL"
    )
