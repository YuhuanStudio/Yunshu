"""The busy suite's client leaves when the server says its prompt is being computed, not after a fixed sleep (SPEC-196).

Every test here is CPU-only: a fake gateway on 127.0.0.1 answers ``/v1/completions`` and ``GET /v1/requests/{id}`` with a phase sequence the test chooses.
"""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from kldcap import qleave, qrun  # noqa: E402

from yunshu_gateway.x_yunshu import sanitize_request_id  # noqa: E402

PRISTINE = qrun.give_up


class _State:
    def __init__(self, phases: list[str]) -> None:
        self.phases = phases
        self.posts: list[tuple[str, dict, dict]] = []
        self.gets: list[str] = []
        self.seen = threading.Event()


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:  # the test output stays readable
        pass

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        state: _State = self.server.state  # type: ignore[attr-defined]
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        state.posts.append((self.path, dict(self.headers), json.loads(raw or b"{}")))
        state.seen.set()
        # the client is gone before any reply: that is the whole point of the cut
        self.close_connection = True

    def do_GET(self) -> None:
        state: _State = self.server.state  # type: ignore[attr-defined]
        request_id = self.path.rsplit("/", 1)[-1]
        state.gets.append(request_id)
        # the request has not reached the engine yet: what the gateway really answers
        if not state.seen.wait(2.0):
            self._json(200, {"phase": "queued"})
            return
        phase = state.phases[0] if len(state.phases) == 1 else state.phases.pop(0)
        self._json(200, {"request_id": request_id, "phase": phase})


@pytest.fixture
def fake(monkeypatch):
    """A gateway that answers the two routes the client uses, with the phases the test names."""
    monkeypatch.setattr(qleave, "_ORIGINAL", PRISTINE)
    monkeypatch.setattr(qleave, "FIRST_GAP", 0.01)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def _url(server) -> str:
    return f"http://127.0.0.1:{server.server_address[1]}"


def test_the_client_leaves_when_the_server_says_prefill(fake):
    fake.state = _State(["queued", "starting", "prefill"])
    assert qleave.give_up(_url(fake), "m", "a long prompt", "prompt") is True
    path, headers, body = fake.state.posts[0]
    assert path == "/v1/completions"
    assert body["stream"] is True and body["prompt"] == "a long prompt"
    sent = headers["X-Request-Id"]
    # it waited for the phase instead of closing on a clock: the two phases before prefill were both served and eaten
    assert len(fake.state.gets) >= 3
    # every poll asked about this client's own request, and it stopped on the one that mattered
    assert set(fake.state.gets) == {sent}
    assert fake.state.phases == ["prefill"]


def test_the_id_it_sends_is_one_the_gateway_accepts(fake):
    fake.state = _State(["prefill"])
    qleave.give_up(_url(fake), "m", "text", "prompt")
    sent = fake.state.posts[0][1]["X-Request-Id"]
    # the gateway keeps a client's own id, so the poll can find the row
    assert sanitize_request_id(sent) == sent


def test_a_reply_that_was_over_before_its_prompt_is_an_error(fake):
    fake.state = _State(["queued", "decode"])
    with pytest.raises(RuntimeError, match="decode"):
        qleave.give_up(_url(fake), "m", "text", "prompt")


def test_a_row_never_admitted_is_an_error_and_not_a_quiet_close(fake, monkeypatch):
    monkeypatch.setattr(qleave, "DEADLINE", 0.3)
    fake.state = _State(["queued"])
    with pytest.raises(RuntimeError, match="never showed phase prefill"):
        qleave.give_up(_url(fake), "m", "text", "prompt")


def test_no_poll_gap_can_step_over_a_prompt_that_is_already_over(monkeypatch):
    """The lead's review of 12-29 21:45: Qwen4 computes the leaver's whole prompt in about a second, so a gap that slows
    down to half a second can miss the prefill between two polls and the run then dies with "in decode before its prompt
    was seen". The bound is a property of the schedule, not of one run: every gap is at most MAX_GAP, MAX_GAP is at most a
    tenth of a second, and the client stops on the first poll that says prefill instead of waiting the sequence out."""
    assert qleave.MAX_GAP <= 0.1
    answers = iter(["queued", "queued", "prefill", "decode"])
    monkeypatch.setattr(qleave, "_poll", lambda host, rid: next(answers))
    waited: list[float] = []
    qleave.wait_for_prefill("http://127.0.0.1:1", "qleave.x", sleep=waited.append)
    assert waited == pytest.approx(
        [qleave.FIRST_GAP, qleave.FIRST_GAP * 1.6, qleave.MAX_GAP]
    )
    assert all(gap <= qleave.MAX_GAP + 1e-9 for gap in waited)


def test_every_other_cut_is_the_client_on_disk(fake, monkeypatch):
    called: list[tuple] = []

    def stub(url, model, text, when):
        called.append((url, model, text, when))
        return False

    monkeypatch.setattr(qleave, "_ORIGINAL", stub)
    fake.state = _State(["prefill"])
    assert qleave.give_up(_url(fake), "m", "text", "tokens") is False
    assert called == [(_url(fake), "m", "text", "tokens")]
    # it never asked the server about the phase when when
    assert fake.state.gets == []


def test_install_puts_this_client_in_place_of_the_one_on_disk():
    qleave.install()
    qleave.install()
    assert qrun.give_up is qleave.give_up
    assert qleave._ORIGINAL is PRISTINE
    qrun.give_up = PRISTINE  # leave the module as the other tests found it


def test_the_busy_suite_installs_it(qbusy_group):
    from kldcap import qbusy

    qrun.give_up = PRISTINE
    assert qbusy.given_up(qbusy_group) is not None
    assert qrun.give_up is qleave.give_up
    qrun.give_up = PRISTINE


@pytest.fixture
def qbusy_group():
    from kldcap import qplan

    reqs = [
        qplan.Req(
            wid=f"w{i}",
            text=f"turn {i}",
            prompt_len=4,
            ids=[1, 2, 3, 4],
            forced=[],
            tail=[4],
            max_tokens=8,
        )
        for i in range(3)
    ]
    return qplan.Group("shortafter", reqs, concurrent=True)


def test_a_capture_started_as_a_program_uses_this_client():
    """``python -m kldcap.qrun`` runs a copy named ``__main__``; the client has to be in that one (12-29: it was only in the other, and no run used it)."""
    code = (
        "import runpy, sys\n"
        "from kldcap import qbusy, qleave, qplan\n"
        "seen = {}\n"
        "def main_of_qrun(*a, **k):\n"
        "    qleave.install()\n"
        "    seen['ok'] = sys.modules['__main__'].give_up is qleave.give_up\n"
        "import argparse\n"
        "argparse.ArgumentParser.parse_args = main_of_qrun\n"
        "try:\n"
        "    runpy.run_module('kldcap.qrun', run_name='__main__', alter_sys=True)\n"
        "except (AttributeError, TypeError):\n"
        "    pass\n"
        "print(seen)\n"
    )
    root = Path(__file__).resolve().parents[2]
    env = dict(
        os.environ, PYTHONPATH=f"{root / 'scripts'}{os.pathsep}{root / 'python'}"
    )
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)  # fmt: skip
    assert "{'ok': True}" in done.stdout, done.stdout + done.stderr[-2000:]
