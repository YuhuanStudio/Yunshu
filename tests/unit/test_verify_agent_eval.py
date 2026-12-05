"""agent_eval (F18 generated tasks, F19 dependency chains) against a scripted model behind a mock transport: each seeded defect is caught."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.executors import agent_eval as ae  # noqa: E402
from yunshu_verify.spec import load_cells, parse_cell  # noqa: E402

SEED = 18


def card(tools=True, claims=True):
    return {
        "yunshu": {
            "prefix_cache": {"supported": claims},
            "tools": {"supported": tools},
            "reasoning": {"supported": False},
        }
    }


def sse(chunks):
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


class Model:
    """Plays an agent that follows the generated plan; ``bugs`` switch defects on."""

    def __init__(self, tasks, bugs=None):
        self.tasks = {t["prompt"]: t for t in tasks}
        self.bugs = bugs or {}
        self.last_prompt: dict[str, int] = {}

    def plan(self, t):
        if "order" in t:
            return [("lookup", {"key": k}) for k in t["order"]]
        steps = [
            (tool, {"key": a} if tool == "lookup" else {"path": a})
            for (tool, a) in t["env"]
        ]
        if t["kind"] == "sum":
            nums = [
                int(re.search(r"stock=(\d+)", v).group(1)) for v in t["env"].values()
            ]
            steps.append(("add", {"a": nums[0], "b": nums[1]}))
        return steps

    def handle(self, req):
        if req.url.path.startswith("/v1/models/"):
            return httpx.Response(200, json=card())
        body = json.loads(req.content)
        msgs = body["messages"]
        t = self.tasks[msgs[1]["content"]]
        if self.bugs.get("http500") and t["id"] == self.bugs["http500"]:
            return httpx.Response(500, text="boom")
        done = sum(1 for m in msgs if m["role"] == "tool")
        n = len(json.dumps(msgs)) // 3
        prev = self.last_prompt.get(t["id"], 0)
        cached = 0 if (self.bugs.get("nocache") or not prev) else prev
        self.last_prompt[t["id"]] = n
        usage = {
            "prompt_tokens": n,
            "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        plan = self.plan(t)
        if done < len(plan):
            name, args = plan[done]
            if self.bugs.get("wrongchain") and "order" in t and done == 1:
                args = {"key": "amber-000"}
            raw = json.dumps(args)
            if self.bugs.get("badjson"):
                raw = "{not json"
            if self.bugs.get("extra_arg"):
                raw = json.dumps({**args, "verbose": True})
            call = {
                "index": 0,
                "id": f"c{done}",
                "type": "function",
                "function": {"name": name, "arguments": raw},
            }
            chunks = [
                {"choices": [{"delta": {"tool_calls": [call]}}]},
                {
                    "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                    "usage": usage,
                },
            ]
        else:
            text = (
                "no idea"
                if self.bugs.get("wrong")
                else f"The answer is {t['expect'][0]}"
            )
            if self.bugs.get("leak"):
                text = "<tool_call>" + text
            chunks = [
                {"choices": [{"delta": {"content": text}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage},
            ]
        return httpx.Response(
            200, content=sse(chunks), headers={"content-type": "text/event-stream"}
        )


def cell(**kw):
    return parse_cell(
        "ae",
        {
            "covers": ["x"],
            "level": "L1",
            "kind": "agent_eval",
            "target": ["server"],
            "est_s": 1,
            "rules": 150,
            **kw,
        },
        "t.toml",
    )


def run(bugs=None, **kw):
    c = cell(**kw)
    mode = kw.get("mode", "tasks")
    tasks = (
        ae.make_tasks(kw.get("seed", ae.KNOBS["seed"]), kw.get("tasks", 12))
        if mode == "tasks"
        else ae.make_chains(
            kw.get("seed", ae.KNOBS["seed"]),
            kw.get("depths", list(ae.DEFAULT_DEPTHS)),
            kw.get("chains_per_depth", 3),
            kw.get("pad_tokens", 300),
        )
    )
    m = Model(tasks, bugs)
    ctx = Ctx(
        client=httpx.Client(
            transport=httpx.MockTransport(m.handle), base_url="http://t"
        ),
        model={"id": "m"},
        vars={"model": "m"},
    )
    return executors.executor("agent_eval")(c, ctx)


def test_generation_is_deterministic_and_the_chain_hides_the_answer():
    assert ae.make_tasks(SEED, 6) == ae.make_tasks(SEED, 6)
    assert ae.make_tasks(SEED, 6) != ae.make_tasks(SEED + 1, 6)
    ch = ae.make_chains(SEED, [3], 1, 50)[0]
    assert ch["expect"][0] not in ch["prompt"] and ch["order"][1] not in ch["prompt"]
    assert ch["order"][1] in ch["env"][("lookup", ch["order"][0])]


def test_tasks_pass_with_a_model_that_follows_the_plan():
    out = run()
    assert out.status == "PASS", out.reasons
    assert (
        out.evidence["pass_rate"] == 1.0
        and out.evidence["tool_calls"] > 12
        and out.evidence["ttft_ms_median"] is not None
    )
    assert out.evidence["cache_judged"] and out.evidence["kv_quant"] == "off"
    assert {m["name"] for m in out.metrics} >= {
        "agent_eval:tasks:pass_rate",
        "agent_eval:tasks:ttft_p95",
        "agent_eval:tasks:cache_share",
    }


def test_chains_pass_and_count_each_dependent_call():
    out = run(mode="chains", depths=[2, 3, 4], chains_per_depth=2)
    assert out.status == "PASS", out.reasons
    assert out.evidence["out_of_order_calls"] == 0 and out.evidence["pass_by_kind"] == {
        "chain2": "2/2",
        "chain3": "2/2",
        "chain4": "2/2",
    }


def test_a_wrong_key_in_a_chain_fails_and_is_counted():
    out = run({"wrongchain": 1}, mode="chains", depths=[3], chains_per_depth=2)
    assert (
        out.status == "FAIL"
        and out.evidence["out_of_order_calls"] >= 2
        and out.evidence["pass_rate"] == 0.0
    )


def test_a_wrong_final_answer_fails_the_pass_rate():
    out = run({"wrong": 1})
    assert out.status == "FAIL" and any("pass rate" in r for r in out.reasons)


def test_leaked_markup_fails_even_when_the_answer_is_right():
    out = run({"leak": 1})
    assert (
        out.status == "FAIL"
        and any("leaked tool markup" in r for r in out.reasons)
        and out.evidence["leaked_markup"] > 0
    )


def test_malformed_calls_and_unknown_arguments_lower_the_valid_rate():
    for bug in ("badjson", "extra_arg"):
        out = run({bug: 1})
        assert (
            out.status == "FAIL"
            and out.evidence["invalid_calls"] > 0
            and any("valid tool-call rate" in r for r in out.reasons)
        ), bug


def test_a_failed_attempt_stays_in_the_denominator():
    out = run({"http500": "price-0"}, min_pass=1.0)
    assert (
        out.status == "FAIL"
        and out.evidence["failed_attempts"] == 1
        and out.evidence["tasks"] == 12
        and out.evidence["passed"] == 11
    )


def test_a_missing_cache_hit_fails_when_the_card_claims_a_cache():
    out = run({"nocache": 1})
    assert out.status == "FAIL" and any("cached share" in r for r in out.reasons)


def test_kv_quant_is_a_separate_labelled_cell():
    out = run(
        env={"YUNSHU_KV_PRECISION": "int8"},
        mode="chains",
        depths=[2],
        chains_per_depth=1,
    )
    assert out.evidence["kv_quant"] == "8" and all(
        "@kv8" in m["name"] for m in out.metrics
    )


def test_no_tool_support_is_na():
    class NoTools(Model):
        def handle(self, req):
            if req.url.path.startswith("/v1/models/"):
                return httpx.Response(200, json=card(tools=False))
            return super().handle(req)

    ctx = Ctx(
        client=httpx.Client(
            transport=httpx.MockTransport(NoTools([]).handle), base_url="http://t"
        ),
        model={"id": "m"},
        vars={"model": "m"},
    )
    assert executors.executor("agent_eval")(cell(), ctx).status == "N/A"


def test_call_problems_names_each_schema_violation():
    def call(name, args):
        return {"function": {"name": name, "arguments": args}}

    assert ae.call_problems(call("add", '{"a": 1, "b": 2}')) == []
    assert any("unknown tool" in p for p in ae.call_problems(call("rm", "{}")))
    assert any(
        "must be an integer" in p
        for p in ae.call_problems(call("add", '{"a": "1", "b": 2}'))
    )
    assert any("missing" in p for p in ae.call_problems(call("lookup", "{}")))
    assert any(
        "not a JSON object" in p for p in ae.call_problems(call("lookup", "[1]"))
    )


def test_the_shipped_cells_are_registered_and_valid():
    ids = {c.id: c for c in load_cells() if c.kind == "agent_eval"}
    assert set(ids) == {
        "agent_eval_tasks",
        "agent_eval_chains",
        "agent_eval_chains_kv8",
    }
    for c in ids.values():
        ae.validate(c)
    assert (
        dict(ids["agent_eval_chains_kv8"].env) == {"YUNSHU_KV_PRECISION": "int8"}
        and not ids["agent_eval_chains"].env
    )


def test_min_pass_default_matches_spec_floor():
    """The floor set from the b47 real runs (27B + Flash-Next 12/12): 0.9 tolerates one failed task of 12, fails two."""
    assert ae.KNOBS["min_pass"] == 0.9
    assert 11 / 12 >= ae.KNOBS["min_pass"] > 10 / 12
