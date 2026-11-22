"""The quality_eval executor against a fake served model (CPU only). Each scoring rule passes a correct model and fails a
broken one (wrong letters, empty replies, bad JSON, wrong tool arguments); a missing dataset is INFRA; the threshold's
source is required by the lint. The shipped cells' numbers are judged by a model session, not here."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx, lint, quality_eval  # noqa: E402
from yunshu_verify.spec import SPEC_DIR, load_cells, parse_cell  # noqa: E402

CARD = {
    "id": "fake",
    "capabilities": {"tools": True},
    "yunshu": {
        "reasoning": {
            "supported": True,
            "toggle": "enable_thinking",
            "default_enabled": True,
            "effort_levels": [],
        },
        "tools": {"supported": True},
    },
}
NO_TOOLS = {
    "id": "fake",
    "yunshu": {"reasoning": {"supported": False}, "tools": {"supported": False}},
}


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body = status, body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class FakeModel:
    """Answers each chat request with ``answer(body)`` (a message dict); keeps the bodies it was sent."""

    def __init__(self, answer, card=CARD):
        self.answer, self.card, self.bodies = answer, card, []

    def get(self, path, **kw):
        return Resp(200, self.card) if path.startswith("/v1/models/") else Resp(404, {})

    def post(self, path, json=None, **kw):
        assert path == "/v1/chat/completions"
        self.bodies.append(json)
        msg = self.answer(json)
        finish = "tool_calls" if msg.get("tool_calls") else "stop"
        return Resp(
            200,
            {
                "choices": [{"message": msg, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8,
                },
            },
        )


def text(content):
    return {"role": "assistant", "content": content}


def mmlu_file(tmp_path, n=20):
    gold = {}
    rows = []
    for i in range(n):
        q, ans = f"Q{i} which option is right?", "ABCD"[i % 4]
        gold[q] = ans
        rows.append(
            {
                "id": str(i),
                "question": q,
                "choices": ["w", "x", "y", "z"],
                "labels": list("ABCD"),
                "answer": ans,
                "subject": "s",
            }
        )
    path = tmp_path / "mmlu.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path, gold


def letter_cell(path, **over):
    cell = {
        "covers": ["route:POST /v1/chat/completions"], "level": "L2", "kind": "quality_eval", "target": ["server"],
        "requires": ["chat"], "tiers": ["release", "bringup"], "est_s": 10, "scoring": "letter", "thinking": "off",
        "dataset": {"name": "mmlu_pro", "paths": [str(path)], "items": 20},
        "threshold": {"min_accuracy": 0.75, "source": "measurement 2026-10-03 (unit fixture)"},
    }  # fmt: skip
    cell.update(over)
    return parse_cell("quality_fixture", cell, "fixture.toml")


def gold_answerer(gold, wrong_every=None):
    def answer(body):
        prompt = body["messages"][-1]["content"]
        for q, a in gold.items():
            if f"Question: {q}\n" in prompt:
                idx = list(gold).index(q)
                if wrong_every and idx % wrong_every == 0:
                    a = "ABCD"[("ABCD".index(a) + 1) % 4]
                return text(f"The answer is {a}.")
        raise AssertionError("unknown question")

    return answer


def run(cell, model):
    return runner.run_cell(cell, Ctx(client=model, vars={"model": "fake"}))[0]


# -- letter (MMLU-Pro) ------------------------------------------------------------------------------------------


def test_model_answering_correctly_passes_and_thinking_is_off(tmp_path):
    path, gold = mmlu_file(tmp_path)
    model = FakeModel(gold_answerer(gold))
    out = run(letter_cell(path), model)
    assert out.status == "PASS", out.reasons
    assert (
        out.evidence["n"] == 20
        and out.evidence["correct"] == 20
        and out.evidence["accuracy"] == 1.0
    )
    assert all(
        b.get("temperature") == 0 and b.get("enable_thinking") is False
        for b in model.bodies
    )


def test_model_below_threshold_fails(tmp_path):
    path, gold = mmlu_file(tmp_path)
    out = run(
        letter_cell(path), FakeModel(gold_answerer(gold, wrong_every=2))
    )  # half the items wrong: 0.5 < 0.75
    assert out.status == "FAIL"
    assert out.evidence["correct"] == 10
    assert any(
        "below the threshold" in r and "measurement 2026-10-03" in r
        for r in out.reasons
    )


def test_per_item_verdicts_are_summaries_without_reply_text(tmp_path):
    path, gold = mmlu_file(tmp_path, n=4)
    out = run(
        letter_cell(
            path, dataset={"name": "mmlu_pro", "paths": [str(path)], "items": 4}
        ),
        FakeModel(gold_answerer(gold)),
    )
    rows = out.evidence["items"]
    assert len(rows) == 4 and all(
        r["ok"] and r["pred"] in "ABCD" and set(r) == {"id", "ok", "pred"} for r in rows
    )
    assert "The answer is" not in json.dumps(out.evidence)


def test_broken_empty_answers_fail(tmp_path):
    path, _ = mmlu_file(tmp_path)
    out = run(letter_cell(path), FakeModel(lambda body: text("")))
    assert out.status == "FAIL"
    assert out.evidence["accuracy"] == 0.0 and out.evidence["empty"] == 20
    assert any("empty" in r for r in out.reasons)


def test_one_empty_reply_fails_even_above_threshold(tmp_path):
    """Accuracy 0.95 clears 0.75, but a silent empty reply is a defect while max_empty is 0."""
    path, gold = mmlu_file(tmp_path)
    base = gold_answerer(gold)
    first = list(gold)[0]

    def one_empty(body):
        return (
            text("")
            if f"Question: {first}\n" in body["messages"][-1]["content"]
            else base(body)
        )

    out = run(letter_cell(path), FakeModel(one_empty))
    assert out.evidence["correct"] == 19 and out.evidence["empty"] == 1
    assert out.status == "FAIL" and any("empty" in r for r in out.reasons)


def test_missing_dataset_is_infra(tmp_path):
    cell = letter_cell(
        tmp_path / "absent.jsonl",
        dataset={
            "name": "mmlu_pro",
            "paths": [str(tmp_path / "absent.jsonl")],
            "items": 5,
        },
    )
    model = FakeModel(lambda body: text("A"))
    assert run(cell, model).status == "INFRA"
    assert model.bodies == [], "no request is sent when the dataset is missing"


def test_server_error_is_fail_not_pass(tmp_path):
    path, _ = mmlu_file(tmp_path)

    class Broken(FakeModel):
        def post(self, path, json=None, **kw):
            return Resp(500, {"error": "boom"})

    out = run(letter_cell(path), Broken(lambda b: text("A")))
    assert out.status == "FAIL" and "500" in out.reasons[0]


# -- needle, json_schema, tool_args -----------------------------------------------------------------------------


def needle_cell():
    return parse_cell(
        "quality_needle_fixture",
        {
            "covers": ["route:POST /v1/chat/completions"], "level": "L2", "kind": "quality_eval", "target": ["server"],
            "requires": ["chat"], "tiers": ["release"], "est_s": 5, "scoring": "contains", "thinking": "off",
            "dataset": {"name": "needle", "generator": "needle", "facts": [60], "items": 3},
            "threshold": {"min_accuracy": 1.0, "source": "spec: executors/needle.py (unit fixture)"},
        },
        "fixture.toml",
    )  # fmt: skip


def test_needle_mode_passes_when_every_ledger_volume_is_right():
    def answer(body):
        s = int(body["messages"][-1]["content"].rsplit("shelf ", 1)[1].split("?")[0])
        return text(str(s * 7 + 3))

    out = run(needle_cell(), FakeModel(answer))
    assert out.status == "PASS", out.reasons
    assert out.evidence["n"] == 3 and out.evidence["correct"] == 3


def test_needle_mode_fails_on_a_wrong_volume():
    def answer(body):
        s = int(body["messages"][-1]["content"].rsplit("shelf ", 1)[1].split("?")[0])
        return text(str(s * 7 + 4) if s == 1 else str(s * 7 + 3))

    out = run(needle_cell(), FakeModel(answer))
    assert out.status == "FAIL" and out.evidence["correct"] == 2


def json_cell(items):
    return parse_cell(
        "quality_json_fixture",
        {
            "covers": ["route:POST /v1/chat/completions"], "level": "L2", "kind": "quality_eval", "target": ["server"],
            "requires": ["chat"], "tiers": ["release"], "est_s": 5, "scoring": "json_schema", "thinking": "off",
            "dataset": {"name": "json_probe", "items": items},
            "threshold": {"min_accuracy": 1.0, "source": "spec: OpenAI structured outputs (unit fixture)"},
        },
        "fixture.toml",
    )  # fmt: skip


SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "n": {"type": "integer"}},
    "required": ["city", "n"],
    "additionalProperties": False,
}
JSON_ITEMS = [{"id": "a", "prompt": "Give a city and a number.", "schema": SCHEMA}]


def test_json_schema_valid_reply_passes_and_request_is_strict_json_schema():
    model = FakeModel(lambda body: text(json.dumps({"city": "Oslo", "n": 3})))
    out = run(json_cell(JSON_ITEMS), model)
    assert out.status == "PASS", out.reasons
    rf = model.bodies[0]["response_format"]
    assert (
        rf["type"] == "json_schema"
        and rf["json_schema"]["strict"] is True
        and rf["json_schema"]["schema"] == SCHEMA
    )


@pytest.mark.parametrize(
    "reply",
    [
        'Sure! {"city": "Oslo", "n": 3}',  # prose around the document
        json.dumps({"city": "Oslo"}),  # a required key missing
        json.dumps({"city": "Oslo", "n": "three"}),  # wrong type
        json.dumps(
            {"city": "Oslo", "n": 3, "extra": True}
        ),  # additionalProperties false
    ],
)
def test_json_schema_invalid_reply_fails(reply):
    out = run(json_cell(JSON_ITEMS), FakeModel(lambda body: text(reply)))
    assert out.status == "FAIL"
    assert out.evidence["items"][0]["ok"] is False


def test_minimal_validator_matches_the_rules_without_jsonschema(monkeypatch):
    """The fallback used when the jsonschema package is absent gives the same verdicts on these cases."""
    monkeypatch.setitem(
        sys.modules, "jsonschema", None
    )  # an import of None raises ImportError
    assert quality_eval.schema_problems({"city": "Oslo", "n": 3}, SCHEMA) == []
    assert quality_eval.schema_problems({"city": "Oslo"}, SCHEMA) != []
    assert quality_eval.schema_problems({"city": "Oslo", "n": 3.5}, SCHEMA) != []
    assert quality_eval.schema_problems({"city": "Oslo", "n": 3, "x": 1}, SCHEMA) != []
    assert quality_eval.schema_problems([1], SCHEMA) != []


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
TOOL_ITEMS = [
    {
        "id": "paris",
        "prompt": "Weather in Paris?",
        "expect": {"name": "get_weather", "args": {"city": "Paris"}},
    }
]


def tool_cell():
    return parse_cell(
        "quality_tool_fixture",
        {
            "covers": ["route:POST /v1/chat/completions"], "level": "L2", "kind": "quality_eval", "target": ["server"],
            "requires": ["chat"], "tiers": ["release"], "est_s": 5, "scoring": "tool_args", "thinking": "off",
            "tools": TOOLS, "dataset": {"name": "tool_probe", "items": TOOL_ITEMS},
            "threshold": {"min_accuracy": 1.0, "source": "spec: the prompt names the value (unit fixture)"},
        },
        "fixture.toml",
    )  # fmt: skip


def call(name, args):
    return {
        "id": "c1",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def test_tool_call_with_expected_arguments_passes():
    out = run(
        tool_cell(),
        FakeModel(
            lambda body: {
                "role": "assistant",
                "content": "",
                "tool_calls": [call("get_weather", {"city": "paris"})],
            }
        ),
    )
    assert out.status == "PASS", (
        out.reasons
    )  # the comparison ignores case and surrounding spaces in strings


def test_tool_call_with_wrong_argument_fails():
    out = run(
        tool_cell(),
        FakeModel(
            lambda body: {
                "role": "assistant",
                "content": "",
                "tool_calls": [call("get_weather", {"city": "Rome"})],
            }
        ),
    )
    assert (
        out.status == "FAIL"
        and out.evidence["items"][0]["why"] == "argument city differs"
    )


def test_no_tool_call_fails_and_empty_reply_counts_as_empty():
    out = run(tool_cell(), FakeModel(lambda body: text("It is sunny in Paris.")))
    assert (
        out.status == "FAIL"
        and out.evidence["items"][0]["why"] == "no call named get_weather"
    )
    out = run(tool_cell(), FakeModel(lambda body: text("")))
    assert out.status == "FAIL" and out.evidence["empty"] == 1


def test_card_without_tool_support_is_not_applicable():
    out = run(tool_cell(), FakeModel(lambda body: text(""), card=NO_TOOLS))
    assert out.status == "N/A"


# -- the threshold's source and the shipped data -----------------------------------------------------------------


@pytest.mark.parametrize(
    "threshold",
    [
        {"min_accuracy": 0.75},  # no source
        {
            "min_accuracy": 0.75,
            "source": "trust me",
        },  # a source with neither a card, a spec nor a date
        {"min_accuracy": 1.5, "source": "spec: x"},  # out of range
        {"min_accuracy": 0.75, "source": ""},
    ],
)
def test_lint_refuses_a_threshold_without_a_source(tmp_path, threshold):
    path, _ = mmlu_file(tmp_path)
    cell = letter_cell(path, threshold=threshold)
    assert lint(cell), (
        "a threshold without a dated measurement, card or spec must be a lint problem"
    )


def test_lint_accepts_each_kind_of_source(tmp_path):
    path, _ = mmlu_file(tmp_path)
    for src in (
        "measurement 2026-10-03",
        "card: model card of the checkpoint",
        "spec: OpenAI structured outputs",
    ):
        assert (
            lint(letter_cell(path, threshold={"min_accuracy": 0.5, "source": src}))
            == []
        )


def test_lint_refuses_missing_threshold_and_unknown_scoring(tmp_path):
    path, _ = mmlu_file(tmp_path)
    no_threshold = {
        "covers": ["route:POST /v1/chat/completions"], "level": "L2", "kind": "quality_eval", "target": ["server"],
        "est_s": 1, "scoring": "letter", "dataset": {"name": "mmlu_pro", "paths": [str(path)]},
    }  # fmt: skip
    assert any(
        "threshold" in p
        for p in lint(parse_cell("no_threshold", no_threshold, "f.toml"))
    )
    assert lint(letter_cell(path, scoring="vibes"))


def test_shipped_quality_eval_cells_lint_and_run_only_on_release_and_bringup():
    cells = [c for c in load_cells() if c.kind == "quality_eval"]
    assert {c.id for c in cells} == {
        "quality_mmlu_pro",
        "quality_needle",
        "quality_json_schema",
        "quality_tool_args",
    }
    for c in cells:
        assert lint(c) == [], c.id
        assert set(c.tiers) == {"release", "bringup"}, (
            c.id
        )  # not nightly: the 27B nightly estimate must stay inside its budget
        assert "chat" in c.requires and c.est_s > 0
    assert (SPEC_DIR / "quality_eval.toml").is_file()


# -- a measured per-model threshold -------------------------------------------------------------------------------


def per_model_needle_cell(own):
    cell = needle_cell()
    cell.params["threshold"] = {
        "min_accuracy": 1.0,
        "source": "spec: executors/needle.py (unit fixture)",
        "per_model": {"fake": own},
    }
    return cell


def one_miss(body):
    s = int(body["messages"][-1]["content"].rsplit("shelf ", 1)[1].split("?")[0])
    return text(str(s * 7 + 4) if s == 1 else str(s * 7 + 3))


def test_a_per_model_threshold_replaces_the_cell_threshold_for_that_model():
    own = {"min_accuracy": 0.6, "source": "measurement 2026-11-22, gpuq 1122-092317"}
    out = run(per_model_needle_cell(own), FakeModel(one_miss))
    assert out.status == "PASS", out.reasons
    assert out.evidence["min_accuracy"] == 0.6
    assert "1122-092317" in out.evidence["threshold_source"]


def test_a_model_without_its_own_threshold_keeps_the_cells():
    own = {"min_accuracy": 0.6, "source": "measurement 2026-11-22, gpuq 1122-092317"}
    cell = per_model_needle_cell(own)
    cell.params["threshold"]["per_model"] = {"other": own}
    assert run(cell, FakeModel(one_miss)).status == "FAIL"


def test_a_per_model_threshold_without_a_dated_source_is_rejected():
    with pytest.raises(ValueError, match="per_model"):
        quality_eval.validate(
            per_model_needle_cell({"min_accuracy": 0.6, "source": "trust me"})
        )


def test_the_shipped_needle_cell_carries_the_measured_2b_threshold():
    cell = next(c for c in load_cells(SPEC_DIR) if c.id == "quality_needle")
    own = cell.params["threshold"]["per_model"]["qwen3.5-2b-mlx-bf16"]
    assert (
        own["min_accuracy"] == 0.5
    )  # stock itself scores 3, 2, 2 of 4 over three prompt nonces
    assert "1122-092317" in own["source"] and "1123-053730" in own["source"]
    fn = cell.params["threshold"]["per_model"]["qwen3.8-flash-next-oq2.5e-mtp"]
    assert fn["min_accuracy"] == 0.75 and "1123-062727" in fn["source"]
    quality_eval.validate(cell)


def test_a_per_model_threshold_is_keyed_on_the_catalog_id_not_the_served_name():
    own = {"min_accuracy": 0.6, "source": "measurement 2026-11-22, gpuq 1122-092317"}
    cell = per_model_needle_cell(own)
    ctx = Ctx(
        client=FakeModel(one_miss), vars={"model": "served-name"}, model={"id": "fake"}
    )
    out = runner.run_cell(cell, ctx)[0]
    assert out.status == "PASS", out.reasons


def test_the_shipped_mmlu_cell_carries_a_measured_floor_per_model():
    cell = next(c for c in load_cells(SPEC_DIR) if c.id == "quality_mmlu_pro")
    per = cell.params["threshold"]["per_model"]
    assert set(per) == {
        "qwen3.8-27b-oq4e-mtp",
        "qwen3.8-flash-next-oq2.5e-mtp",
        "qwen3.5-2b-mlx-bf16",
        "gemma-4-e4b-it-bf16",
    }
    assert all("1123-0027" in v["source"] for v in per.values())
    quality_eval.validate(cell)
