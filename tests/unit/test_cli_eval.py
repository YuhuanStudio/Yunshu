"""``yunshu eval`` is a client of /v1/evals: scores follow the server's grader over the shipped items."""

from __future__ import annotations

import re

import httpx
import pytest
import typer
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_cli import eval as cli_eval
from yunshu_gateway import evals_runner, files_store
from yunshu_gateway.routers import evals, files
from yunshu_verify import paths as host


def _answers() -> dict[str, str]:
    """prompt first line -> the correct reply, from the shipped datasets."""
    out = {}
    for name, bench in cli_eval.BENCHMARKS.items():
        for item in cli_eval._load_jsonl(bench.data_file):
            if name == "mmlu":
                out[bench.prompt(item)] = f"The answer is {item['answer']}."
            elif name == "hellaswag":
                out[bench.prompt(item)] = item["label"]
            elif name == "gsm8k":
                out[bench.prompt(item)] = f"So the total is {item['answer']}."
            elif name == "truthfulqa":
                out[bench.prompt(item)] = item["best_answer"]
            elif name == "humaneval":
                out[bench.prompt(item)] = (
                    "```python\n" + item["canonical_solution"] + "```"
                )
    return out


@pytest.fixture
def served(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_EVALS_DIR", str(tmp_path / "evals"))
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    monkeypatch.setenv("YUNSHU_CODE_EXECUTION_ROOT", str(tmp_path / "cx"))
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    files_store.reset_store()
    answers = _answers()
    mode = {"wrong": False}

    app = FastAPI()
    app.state.registry = registry()
    app.include_router(evals.router, prefix="/v1")
    app.include_router(files.router, prefix="/v1")

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": "qwen-test"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        prompt = (await request.json())["messages"][-1]["content"]
        text = "zzz" if mode["wrong"] else answers[prompt]
        return dict(
            choices=[
                dict(message=dict(role="assistant", content=text), finish_reason="stop")
            ],
            usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    with TestClient(app) as client:

        def verb(method):
            def call(url, json=None, headers=None, timeout=None):
                return client.request(method, url.removeprefix("http://gw"), json=json)

            return call

        for name in ("get", "post", "delete"):
            monkeypatch.setattr(httpx, name, verb(name.upper()))
        yield mode
    evals_runner  # noqa: B018  (module kept imported: the runner stops with the app)
    files_store.reset_store()


GW = cli_eval.Gateway("http://gw")


def _score(name):
    bench = cli_eval.BENCHMARKS[name]
    return cli_eval.run_benchmark(
        GW, bench, "qwen-test", cli_eval._load_jsonl(bench.data_file)
    )


@pytest.mark.parametrize("name", ["mmlu", "hellaswag", "gsm8k", "truthfulqa"])
def test_a_model_that_answers_every_item_right_scores_one(served, name):
    r = _score(name)
    assert r.total_questions == len(
        cli_eval._load_jsonl(cli_eval.BENCHMARKS[name].data_file)
    )
    assert r.correct_count == r.total_questions and r.errored == 0


def test_wrong_replies_score_zero(served):
    served["wrong"] = True
    r = _score("mmlu")
    assert r.correct_count == 0 and r.errored == 0


def test_humaneval_runs_the_items_tests_in_the_sandbox(served, monkeypatch):
    import os
    from pathlib import Path

    dev = Path(os.environ.get("YUNSHU_TEST_SRT_BIN", str(host.SRT_BIN)))
    if (dev / "srt").exists():
        monkeypatch.setenv("PATH", f"{dev}:/opt/homebrew/bin:" + os.environ["PATH"])
    from yunshu_gateway.sandbox.srt import find_srt

    info = find_srt()
    if info is None or info.problem:
        pytest.skip("srt is not available")
    assert _score("humaneval").correct_count == 5
    served["wrong"] = True
    assert _score("humaneval").correct_count == 0


def test_the_eval_is_deleted_after_the_run_and_unreachable_servers_fail_closed(
    served, monkeypatch
):
    _score("mmlu")
    assert httpx.get("http://gw/v1/evals").json()["data"] == []
    for name in ("get", "post", "delete"):
        monkeypatch.setattr(
            httpx,
            name,
            lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("down")),
        )
    with pytest.raises(typer.Exit):
        _score("mmlu")


def test_mmlu_prompt_is_the_one_the_old_cli_sent():
    item = {"question": "Q?", "choices": ["a", "b", "c", "d"]}
    assert (
        cli_eval.BENCHMARKS["mmlu"].prompt(item)
        == "Q?\n\nA. a\nB. b\nC. c\nD. d\n\nAnswer with the letter only."
    )
    assert re.fullmatch(
        r"Solve this step by step:\n\nx",
        cli_eval.BENCHMARKS["gsm8k"].prompt({"question": "x"}),
    )


@pytest.mark.parametrize("args", [["mmlu"], ["all"]])
def test_a_handful_of_questions_is_never_reported_as_accuracy(
    served, monkeypatch, args
):
    """B-029: 45 bundled questions printed as MMLU / GSM8K accuracy."""
    import json as _json

    from typer.testing import CliRunner

    from yunshu_cli import app

    if args == ["all"]:
        monkeypatch.delitem(cli_eval.BENCHMARKS, "humaneval")
    r = CliRunner().invoke(app, ["--json", "eval", *args, "--url", "http://gw"])
    assert r.exit_code == 0, r.output
    out = _json.loads(r.stdout)
    assert out["smoke_check"] is True and "accuracy" not in r.stdout
    r = CliRunner().invoke(app, ["eval", *args, "--url", "http://gw"])
    assert "%" not in r.output, [ln for ln in r.output.splitlines() if "%" in ln]
    assert "not an accuracy score" in " ".join(r.output.split())
    assert "20 / 20" in r.output
