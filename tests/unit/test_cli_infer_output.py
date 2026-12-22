"""What the inference commands print for a person (CLI-16, P-02, P-03)."""

from __future__ import annotations

import httpx
import pytest
from typer.testing import CliRunner

from yunshu_cli import app

ANSWER = "x = data[index] and list[int] [/INST] " + "long " * 40


def _reply(monkeypatch, body):
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, **kw: httpx.Response(
            200, json=body, request=httpx.Request("POST", url)
        ),
    )


@pytest.mark.parametrize("command", ["transcribe", "ocr"])
def test_transcribe_and_ocr_print_the_text(tmp_path, monkeypatch, command):
    f = tmp_path / "in.bin"
    f.write_bytes(b"0")
    _reply(monkeypatch, {"text": ANSWER})
    r = CliRunner().invoke(app, [command, str(f)])
    assert r.exit_code == 0, r.output
    assert r.stdout == ANSWER + "\n"


@pytest.mark.parametrize(
    ("args", "body"),
    [
        (["complete", "hi"], {"choices": [{"message": {"content": ANSWER}}]}),
        (["detokenize", "1"], {"prompt": ANSWER}),
    ],
)
def test_model_text_is_printed_as_it_is(monkeypatch, args, body):
    _reply(monkeypatch, body)
    r = CliRunner().invoke(app, args)
    assert r.exit_code == 0, r.output
    assert r.stdout == ANSWER + "\n"


def test_rerank_does_not_read_documents_as_markup(monkeypatch):
    _reply(monkeypatch, {"results": [{"index": 0, "relevance_score": 1.0}]})
    r = CliRunner().invoke(app, ["rerank", "q", "a[i] [/INST]"])
    assert r.exit_code == 0, r.output
    assert "[0] a[i] [/INST]" in r.stdout
