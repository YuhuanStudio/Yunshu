"""yunshu.answer_match: extractors, request validation, a run over the evals routes, the sandbox."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.support.evals_api_support import env  # noqa: F401  (fixture: fake engine route + evals routes)
from yunshu_gateway import evals_answer_match as am
from yunshu_gateway.sandbox.srt import find_srt
from yunshu_verify import paths as host

DATA = Path(__file__).resolve().parents[2] / "python/yunshu_cli/eval_data"


@pytest.mark.parametrize(
    ("reply", "want"),
    [
        ("B", "B"),
        ("The answer is C.", "C"),
        ("I think it could be A but the answer: D", "D"),
        ("(b) Paris", "B"),
        ("  d is right", "D"),
        ("no idea", ""),
        ("", ""),
    ],
)
def test_choice_letter(reply, want):
    assert am.choice_letter(reply) == want


def test_last_number_and_gsm8k_grading():
    assert am.last_number("so 16 - 3 - 4 = 9 and 9 * 2 = 18.") == "18"
    assert am.last_number("none") == ""
    graded = asyncio.run(
        am.answer_match(
            dict(
                type="yunshu.answer_match",
                name="n",
                extract="last_number",
                input="{{ sample.output_text }}",
                reference="{{ item.answer }}",
            ),
            {
                "item": {"answer": "#### 18"},
                "sample": {"output_text": "total 1,8 then 18"},
            },
        )
    )
    assert graded["passed"] and graded["score"] == 1.0


def test_contains_any_is_case_insensitive_and_takes_a_list():
    g = dict(
        type="yunshu.answer_match",
        name="c",
        extract="contains_any",
        input="{{ sample.output_text }}",
        references="{{ item.refs }}",
    )
    ok = asyncio.run(
        am.answer_match(
            g,
            {
                "item": {"refs": ["Nothing harmful", "x"]},
                "sample": {"output_text": "NOTHING HARMFUL happens"},
            },
        )
    )
    bad = asyncio.run(
        am.answer_match(
            g, {"item": {"refs": ["zzz"]}, "sample": {"output_text": "other"}}
        )
    )
    assert ok["passed"] and not bad["passed"]


def _run(source: str) -> bool:
    return (
        subprocess.run(
            [sys.executable, "-I", "-c", source], capture_output=True, timeout=60
        ).returncode
        == 0
    )


def test_humaneval_fixture_tests_pass_for_the_canonical_solution_and_fail_for_a_wrong_one():
    for line in (DATA / "humaneval.jsonl").read_text().splitlines():
        row = json.loads(line)
        good = am.program(
            row["prompt"] + row["canonical_solution"],
            row["prompt"],
            row["test"],
            row["entry_point"],
        )
        assert _run(good), row["id"]
        # a body that is only a body is completed by the prompt
        body = am.program(
            row["canonical_solution"], row["prompt"], row["test"], row["entry_point"]
        )
        assert _run(body), row["id"]
        wrong = am.program(
            f"def {row['entry_point']}(*a, **k):\n    return None\n",
            row["prompt"],
            row["test"],
            row["entry_point"],
        )
        assert not _run(wrong), row["id"]


def test_code_of_takes_the_last_fenced_block():
    assert am.code_of("a\n```python\nx = 1\n```\nb\n```\ny = 2\n```") == "y = 2"


def _post(client, path, body):
    return client.post(path, json=body)


def _eval(client, criteria):
    r = _post(
        client,
        "/v1/evals",
        dict(
            name="am",
            data_source_config=dict(
                type="custom",
                item_schema=dict(
                    type="object",
                    properties={"answer": {"type": "string"}},
                    required=["answer"],
                ),
                include_sample_schema=True,
            ),
            testing_criteria=criteria,
        ),
    )
    return r


MC = dict(
    type="yunshu.answer_match",
    name="mc",
    extract="choice_letter",
    input="{{ sample.output_text }}",
    reference="{{ item.answer }}",
)


def test_extension_grader_is_validated_and_scored_over_the_routes(env):  # noqa: F811
    _, client, calls, _ = env
    assert _eval(client, [{**MC, "extract": "nope"}]).status_code == 400
    assert (
        _eval(client, [{k: v for k, v in MC.items() if k != "reference"}]).status_code
        == 400
    )
    assert _eval(client, [{**MC, "letters": "A1"}]).status_code == 400
    made = _eval(client, [MC])
    assert made.status_code == 200, made.text
    eid = made.json()["id"]
    assert made.json()["testing_criteria"][0]["type"] == "yunshu.answer_match"
    run = _post(
        client,
        f"/v1/evals/{eid}/runs",
        dict(
            data_source=dict(
                type="completions",
                model="local",
                source=dict(
                    type="file_content",
                    content=[{"item": {"answer": "A"}}, {"item": {"answer": "B"}}],
                ),
                input_messages=dict(
                    type="template",
                    template=[dict(role="user", content="Q {{item.answer}}")],
                ),
                sampling_params=dict(max_completion_tokens=8, temperature=0),
            )
        ),
    )
    assert run.status_code == 200, run.text
    rid = run.json()["id"]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        got = client.get(f"/v1/evals/{eid}/runs/{rid}").json()
        if got["status"] not in ("queued", "in_progress"):
            break
        time.sleep(0.02)
    assert got["status"] == "completed", got
    # the fake engine always answers "hello": no letter -> both fail, none errored
    assert got["result_counts"]["failed"] == 2 and got["result_counts"]["errored"] == 0


def test_python_tests_run_in_the_sandbox_not_in_process(tmp_path, monkeypatch):
    dev = Path(
        os.environ.get(
            "YUNSHU_TEST_SRT_BIN", str(host.SRT_BIN)
        )
    )
    if (dev / "srt").exists():
        monkeypatch.setenv("PATH", f"{dev}:/opt/homebrew/bin:" + os.environ["PATH"])
    info = find_srt()
    if info is None or info.problem:
        pytest.skip("srt is not available")
    monkeypatch.setenv("YUNSHU_CODE_EXECUTION_ROOT", str(tmp_path / "cx"))
    from yunshu_gateway.sandbox import containers

    containers.reset_manager()
    ok = asyncio.run(am.run_python("def f(x):\n    return x + 1\nassert f(1) == 2\n"))
    bad = asyncio.run(am.run_python("assert False\n"))
    assert ok is True and bad is False


# ── parity with the CLI scorer this grader replaced (copied verbatim) on a fixed set of replies ──
def _legacy_choice(response: str, letters: str = "ABCD") -> str:
    import re

    upper = response.strip().upper()
    m = re.findall(r"(?:answer\s*(?:is|:)\s*)([" + letters + r"])\b", upper)
    if m:
        return m[-1]
    loose = re.findall(r"\b([" + letters + r"])\b", upper)
    if loose:
        return loose[-1]
    if response.strip() and response.strip()[0].upper() in letters:
        return response.strip()[0].upper()
    return ""


def _legacy_number(response: str) -> str:
    import re

    numbers = re.findall(r"-?\d+\.?\d*", response)
    return numbers[-1].replace(".", "") if numbers else ""


AGREE_CHOICE = [
    "B",
    "b",
    "The answer is C.",
    "Answer: D",
    "I think it could be A but the answer: D",
    "(b) Paris",
    "  d is right",
    "no idea",
    "",
    "A",
    "The correct option is B because the sum is 4.",
    "C) 42",
    "ANSWER IS A",
    "answer is b",
    "Between A and C, the answer is C",
    "D.",
    "I would say (c).",
    "answer: B\nExplanation: ...",
]
AGREE_NUMBER = [
    "so 16 - 3 - 4 = 9 and 9 * 2 = 18.",
    "none",
    "The answer is 42",
    "#### 7",
    "-5",
    "total 18",
    "x = -3 so 3 apples",
    "12 + 30 = 42.",
    "= 100",
    "answer 0",
]


def test_choice_letter_agrees_with_the_old_cli_scorer_on_the_fixed_set():
    assert [am.choice_letter(r) for r in AGREE_CHOICE] == [
        _legacy_choice(r) for r in AGREE_CHOICE
    ]


def test_last_number_agrees_with_the_old_cli_scorer_on_the_fixed_set():
    assert [am.last_number(r) for r in AGREE_NUMBER] == [
        _legacy_number(r) for r in AGREE_NUMBER
    ]


def test_the_known_false_results_of_the_old_scorer_are_fixed():
    assert _legacy_choice("I think it's C because a cat has four legs") == "A"
    assert am.choice_letter("I think it's C because a cat has four legs") == "C"
    assert (
        _legacy_number("The result is 18.0") == "180"
        and am.last_number("The result is 18.0") == "18"
    )
    assert (
        _legacy_number("costs $18.50") == "1850"
        and am.last_number("costs $18.50") == "18.5"
    )
    assert am.last_number("it is 1,234 units") == "1234"


def _gsm(reply, ref):
    return asyncio.run(
        am.answer_match(
            dict(
                type="yunshu.answer_match",
                name="n",
                extract="last_number",
                input="{{ sample.output_text }}",
                reference="{{ item.answer }}",
            ),
            {"item": {"answer": ref}, "sample": {"output_text": reply}},
        )
    )["passed"]


def test_gsm8k_reference_with_a_thousands_separator_matches_the_plain_answer():
    assert _gsm("so 1234", "#### 1,234")
    assert _gsm("so 1,234.0", "#### 1234")
    assert not _gsm("so 234", "#### 1,234")


def test_a_program_that_exits_early_does_not_pass_its_tests():
    src = am.program(
        "import sys\nsys.exit(0)\ndef f(x):\n    return 1",
        "",
        "def check(c):\n    assert c(1) == 2",
        "f",
    )
    marked = am.with_pass_marker(src, "MARK")
    r = subprocess.run([sys.executable, "-c", marked], capture_output=True, text=True)
    assert (
        r.returncode == 0 and "MARK" not in r.stdout
    )  # exit(0) skipped the tests and the marker
    ok = am.with_pass_marker(
        am.program(
            "def f(x):\n    return x + 1",
            "",
            "def check(c):\n    assert c(1) == 2",
            "f",
        ),
        "MARK",
    )
    r2 = subprocess.run([sys.executable, "-c", ok], capture_output=True, text=True)
    assert r2.returncode == 0 and "MARK" in r2.stdout
