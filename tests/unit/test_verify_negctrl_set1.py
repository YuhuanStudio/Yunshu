"""Negative controls of the agentic, card_probe, chat_contract and cli_help executors: each runs the real executor on a known-bad input and must FAIL."""

import sys
from pathlib import Path
from types import SimpleNamespace

import typer.testing

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.executors import agentic as agentic_ex  # noqa: E402
from yunshu_verify.spec import Cell  # noqa: E402


def _resp(j, status=200):
    return SimpleNamespace(
        status_code=status, text=str(j), json=lambda: j, headers={}, content=b""
    )


def test_agentic_fails_on_undeclared_tool_call(monkeypatch):
    # bad input: every grammar answer calls a tool the transcript never declared; the replay scoring is not what is checked here
    monkeypatch.setattr(agentic_ex, "score_transcripts", lambda ctx, corpus, topk: {})
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "no_such_tool", "arguments": "{}"},
    }

    class Client:
        def get(self, path, **kw):
            return _resp({"yunshu": {"tools": {"supported": True}}})

        def post(self, path, json=None, **kw):
            return _resp(
                {
                    "choices": [
                        {
                            "message": {"content": "", "tool_calls": [call]},
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {},
                }
            )

    cell = Cell(id="neg_agentic", covers=("x",), level="L2", kind="agentic")
    out, _ = runner.run_cell(cell, Ctx(client=Client(), vars={"model": "m"}))
    assert out.status == "FAIL"
    assert "no_such_tool" in out.reasons[0]


def test_card_probe_fails_on_claimed_but_broken_logprobs():
    # bad input: the card claims logprobs, but the answer carries no logprobs content
    card = {"yunshu": {"logprobs": {"supported": True}}}

    class Client:
        def get(self, path, **kw):
            return _resp(card)

        def request(self, method, path, **kw):
            return _resp({"choices": [{"message": {"content": "hi"}}]})

    probe = {
        "name": "logprobs",
        "flag": "yunshu.logprobs.supported",
        "step": [
            {
                "method": "POST",
                "path": "/v1/chat/completions",
                "json": {"model": "m", "messages": []},
            }
        ],
        "success": [
            {"status": 200},
            {"json": "choices.0.logprobs.content", "nonempty": True},
        ],
    }
    cell = Cell(
        id="neg_card_probe",
        covers=("x",),
        level="L2",
        kind="card_probe",
        params={"probe": [probe]},
    )
    out, _ = runner.run_cell(cell, Ctx(client=Client(), vars={"model": "m"}))
    assert out.status == "FAIL"
    assert (
        "the card claims it (yunshu.logprobs.supported) but the probe failed"
        in out.reasons[0]
    )


def test_chat_contract_fails_on_identical_n3_samples():
    # bad input: n=3 at temperature 1 returns three identical completions (not independently sampled)
    class Client:
        def get(self, path, **kw):
            return _resp({})

        def post(self, path, json=None, **kw):
            if json.get("n", 1) == 1:
                return _resp(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "message": {"content": "The sea is blue."},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 6,
                            "total_tokens": 16,
                        },
                    }
                )
            return _resp(
                {
                    "choices": [
                        {
                            "index": i,
                            "message": {"content": "The sea is blue."},
                            "finish_reason": "stop",
                        }
                        for i in range(3)
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 18,
                        "total_tokens": 28,
                    },
                }
            )

    cell = Cell(
        id="neg_chat_contract",
        covers=("x",),
        level="L2",
        kind="chat_contract",
        params={"mode": "n_choices"},
    )
    out, _ = runner.run_cell(cell, Ctx(client=Client(), vars={"model": "m"}))
    assert out.status == "FAIL"
    assert "three sampled choices are identical" in out.reasons[0]


def test_cli_help_fails_on_help_that_lists_no_subcommands(monkeypatch):
    # bad input: every --help answers "Usage" but lists no subcommand and none of the root options
    class FakeRunner:
        def invoke(self, app, args, **kw):
            return SimpleNamespace(exit_code=0, output="Usage: yunshu [OPTIONS]\n")

    monkeypatch.setattr(typer.testing, "CliRunner", FakeRunner)
    cell = Cell(id="neg_cli_help", covers=("cli:yunshu",), level="L1", kind="cli_help")
    ctx = Ctx(items=lambda c: [SimpleNamespace(id="cli:yunshu")])
    out, _ = runner.run_cell(cell, ctx)
    assert out.status == "FAIL"
    assert "--help does not list" in out.reasons[0]
    assert "problems: yunshu --help does not list" in out.reasons[0]
