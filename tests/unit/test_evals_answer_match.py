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

from yunshu_gateway import evals_answer_match as am
from yunshu_gateway.sandbox.srt import find_srt

from .test_evals_api import env  # noqa: F401  (fixture: fake engine route + evals routes)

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
    dev = Path("/Volumes/P5Plus/yunshu-build/srt/node_modules/.bin")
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
