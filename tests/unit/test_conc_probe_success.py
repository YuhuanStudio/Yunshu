"""Concurrency probes must fail when filler or a completed request supplies no text."""

import json
import threading
import time

import httpx
import pytest

from scripts.research import conc_probe as p


def test_filler_rejects_whitespace_corpus_and_nonpositive_size(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "CORPUS", tmp_path)
    (tmp_path / "blank.txt").write_text(" \n")
    with pytest.raises(ValueError):
        p.filler(100, 0)
    with pytest.raises(ValueError):
        p.filler(0, 0)


@pytest.mark.parametrize("text", ["", " ", "answer"])
def test_complete_stream_requires_nonempty_text(text, monkeypatch):
    events = [
        {
            "choices": [{"delta": {"content": text}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 1, "prompt_tokens": 64},
        }
    ]
    payload = (
        "".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n"
    )
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, text=payload))
    )
    monkeypatch.setattr(p.httpx, "Client", lambda **kw: client)
    rows = []
    if text.strip():
        p.run_one(
            "http://fixture", {}, "a", time.perf_counter(), rows, threading.Lock()
        )
        assert len(rows) == 1
    else:
        with pytest.raises(RuntimeError, match="empty"):
            p.run_one(
                "http://fixture", {}, "a", time.perf_counter(), rows, threading.Lock()
            )
        assert not rows


def test_failed_thread_cannot_produce_successful_scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "body", lambda *a: {})
    monkeypatch.setattr(p, "status_memory", lambda *a: {})

    def fail(*a):
        raise RuntimeError("empty response")

    monkeypatch.setattr(p, "run_one", fail)
    out = tmp_path / "out.jsonl"
    with pytest.raises(RuntimeError, match="failed"):
        p.scenario(
            "http://fixture", "m", out, "stagger", [("a", 0, 1, False, 0)], 1, 64
        )
    assert not out.exists()


def test_empty_files_terminate_and_mixed_corpus_makes_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "CORPUS", tmp_path)
    for i in range(7):
        (tmp_path / f"{i}.txt").write_text("")
    with pytest.raises(ValueError, match="empty filler corpus"):
        p.filler(100, 0)
    (tmp_path / "1.txt").write_text("useful text")
    # The old +7 step could revisit only empty file 0 forever.
    text = p.filler(100, 0)
    assert len(text) == 100 and text.strip()
