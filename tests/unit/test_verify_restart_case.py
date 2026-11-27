"""``restart_case`` on CPU: a stand-in server that records, in its HOME, whether it was ended by SIGTERM (a graceful shutdown) and
echoes the environment it was started with, so the cell executor's contract is checked without a model: the second server
starts on the first one's HOME, SIGTERM lets the shutdown write its marker and SIGKILL does not, the phase env reaches only
its own server, saved values carry across phases, and a server that does not come up is an error, never a pass."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import runner, session, target  # noqa: E402
from yunshu_verify.executors import Ctx, restart_case  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402

SERVER = textwrap.dedent(
    """
    import json, os, signal, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    port = int(sys.argv[-1])
    marker = os.path.join(os.environ["HOME"], "marker")
    seen = open(marker).read() if os.path.exists(marker) else ""
    if os.environ.get("DIE_AT_START"):
        print("model load failed: boom", flush=True); sys.exit(3)
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code); self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if self.path == "/health/ready": self.reply(200, {"ready": True})
            elif self.path == "/v1/models": self.reply(200, {"data": [{"id": "stand-in"}]})
            elif self.path == "/ping": self.reply(200, {"seen": seen, "mark": os.environ.get("PHASE_MARK", ""), "n": 7})
            else: self.reply(404, {"error": {"message": "nf"}})
    srv = HTTPServer(("127.0.0.1", port), H)
    def on_term(*a):
        open(marker, "w").write("term")  # the server's own shutdown work
        os._exit(0)
    signal.signal(signal.SIGTERM, on_term)
    srv.serve_forever()
    """
)


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(target, "POLL_S", 0.1)


@pytest.fixture
def script(tmp_path, monkeypatch):
    p = tmp_path / "server.py"
    p.write_text(SERVER)

    def make(model_dir, env, log, home):
        return target.Server(
            Path("/x"), env, log, argv=[sys.executable, str(p), "0"], home=home
        )

    monkeypatch.setattr(restart_case, "make_server", make)
    return p


def cell(phases):
    return parse_cell(
        "rc",
        {
            "covers": ["route:GET /ping"],
            "level": "L1",
            "kind": "restart_case",
            "target": ["server"],
            "est_s": 5,
            "env": {"VERIFY_OWN_SERVER": "1"},
            "phases": phases,
        },
        "t.toml",
    )


def ctx(tmp_path):
    return Ctx(
        model={"id": "m"},
        vars={
            "model_dir": "/x",
            "server_env": {"YUNSHU_AUTH_DISABLED": "1"},
            "log_root": str(tmp_path),
        },
    )


def ping(*expect, **kw):
    return {"method": "GET", "path": "/ping", "expect": list(expect), **kw}


def test_term_lets_the_shutdown_write_its_marker_and_the_next_server_sees_it_on_the_same_home(
    script, tmp_path
):
    c = cell(
        [
            {
                "env": {"PHASE_MARK": "one"},
                "stop": "term",
                "step": [
                    ping(
                        {"json": "seen", "eq": ""},
                        {"json": "mark", "eq": "one"},
                        {"json": "n", "eq": 7},
                        save={"first": "n"},
                    )
                ],
            },
            {
                "env": {"PHASE_MARK": "two"},
                "step": [
                    ping(
                        {"json": "seen", "eq": "term"},
                        {"json": "mark", "eq": "two"},
                        {"json": "n", "eq": "${first}"},
                    )
                ],
            },
        ]
    )
    out, _ = runner.run_cell(c, ctx(tmp_path))
    assert out.status == "PASS", out.reasons
    assert [p["stop"] for p in out.evidence["phases"]] == ["term", "term"]


def test_kill_is_a_crash_the_marker_is_never_written(script, tmp_path):
    c = cell(
        [
            {"stop": "kill", "step": [ping({"json": "seen", "eq": ""})]},
            {"step": [ping({"json": "seen", "eq": ""})]},
        ]
    )
    out, _ = runner.run_cell(c, ctx(tmp_path))
    assert out.status == "PASS", out.reasons


def test_a_failed_expectation_in_a_later_phase_fails_the_cell_and_names_the_phase(
    script, tmp_path
):
    c = cell(
        [
            {"step": [ping({"json": "seen", "eq": ""})]},
            {"step": [ping({"json": "seen", "eq": "never"})]},
        ]
    )
    out, _ = runner.run_cell(c, ctx(tmp_path))
    assert out.status == "FAIL" and "phase 1" in " ".join(out.reasons)


def test_a_second_server_that_does_not_come_up_is_not_a_pass(script, tmp_path):
    c = cell(
        [
            {"step": [ping({"json": "n", "eq": 7})]},
            {"env": {"DIE_AT_START": "1"}, "step": [ping({"json": "n", "eq": 7})]},
        ]
    )
    out, _ = runner.run_cell(c, ctx(tmp_path))
    assert out.status != "PASS" and "boom" in " ".join(out.reasons)


def test_servers_and_home_are_gone_after_the_cell(script, tmp_path, monkeypatch):
    import glob
    import tempfile

    monkeypatch.setattr(
        tempfile, "tempdir", str(tmp_path)
    )  # this test's own temp dir: another xdist worker's home dir is not a leak of this cell
    before = set(glob.glob(f"{tempfile.gettempdir()}/verify-restart-home-*"))
    c = cell(
        [
            {"step": [ping({"json": "n", "eq": 7})]},
            {"step": [ping({"json": "n", "eq": 7})]},
        ]
    )
    out, _ = runner.run_cell(c, ctx(tmp_path))
    assert out.status == "PASS"
    assert set(glob.glob(f"{tempfile.gettempdir()}/verify-restart-home-*")) == before


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"phases": [{"step": [ping({"status": 200})]}]}, "at least two phases"),
        (
            {
                "phases": [
                    {"step": [ping({"status": 200})]},
                    {"stop": "pause", "step": [ping({"status": 200})]},
                ]
            },
            "stop is one of",
        ),
        (
            {
                "phases": [
                    {"step": [ping({"status": 200})]},
                    {"extra": 1, "step": [ping({"status": 200})]},
                ]
            },
            "a phase is a table",
        ),
        ({"phases": [{"step": [ping({"status": 200})]}, {"step": []}]}, "phase 1"),
        ({"env": {}}, "VERIFY_OWN_SERVER"),
    ],
)
def test_a_malformed_restart_cell_fails_the_lint(bad, match):
    good = {
        "covers": ["route:GET /ping"],
        "level": "L1",
        "kind": "restart_case",
        "target": ["server"],
        "est_s": 5,
        "env": {"VERIFY_OWN_SERVER": "1"},
        "phases": [
            {"step": [ping({"status": 200})]},
            {"step": [ping({"status": 200})]},
        ],
    }
    c = parse_cell("bad", {**good, **bad}, "t.toml")
    with pytest.raises(ValueError, match=match):
        restart_case.validate(c)


def test_the_session_starts_no_server_for_an_own_server_group(
    tmp_path, monkeypatch, script
):
    (tmp_path / "M").mkdir()
    (tmp_path / "M" / "config.json").write_text("{}")
    started = []
    monkeypatch.setattr(
        session,
        "Server",
        lambda *a, **k: (
            started.append(1) or pytest.fail("the session must not start a server")
        ),
    )
    c = cell(
        [
            {"step": [ping({"json": "n", "eq": 7})]},
            {"step": [ping({"json": "n", "eq": 7})]},
        ]
    )
    plan = runner.select([c], target="server")
    ev: list[dict] = []
    st = session.run_model(
        {"id": "m", "dir": "M", "traits": ["chat"]},
        plan,
        lambda cc: [],
        ev.append,
        run_id="r",
        models_dir=str(tmp_path),
        log_root=tmp_path,
    )
    assert st == ["PASS"] and not started
    assert [e["status"] for e in ev if e["t"] == "session"][-1] == "done"


def test_a_named_home_is_a_fresh_home_and_is_kept_for_later_phases_of_that_name(
    script, tmp_path
):
    c = cell(
        [
            {
                "stop": "term",
                "step": [ping({"json": "seen", "eq": ""})],
            },  # main: marker written at the term stop
            {
                "home": "other",
                "stop": "term",
                "step": [ping({"json": "seen", "eq": ""})],
            },  # a fresh home: nothing to see
            {"step": [ping({"json": "seen", "eq": "term"})]},  # main again: its marker
            {
                "home": "other",
                "step": [ping({"json": "seen", "eq": "term"})],
            },  # other again: its own marker
        ]
    )
    out, _ = runner.run_cell(c, ctx(tmp_path))
    assert out.status == "PASS", out.reasons


def test_home_placeholder_in_a_phase_env_is_that_homes_path(script, tmp_path):
    c = cell(
        [
            {
                "env": {"PHASE_MARK": "${home}/lower"},
                "step": [
                    ping({"json": "mark", "matches": r"verify-restart-home-.*/lower$"})
                ],
            },
            {
                "home": "b",
                "env": {"PHASE_MARK": "${home}/x"},
                "step": [
                    ping({"json": "mark", "matches": r"verify-restart-home-.*/x$"})
                ],
            },
        ]
    )
    out, _ = runner.run_cell(c, ctx(tmp_path))
    assert out.status == "PASS", out.reasons


def test_settle_waits_for_files_without_temp_files_and_a_steady_size(tmp_path):
    from yunshu_verify.executors import Fail

    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "exact_1.safetensors").write_bytes(b"x" * 10)
    restart_case.settle(
        str(tmp_path), "exact_*", 5, quiet_s=0.2, poll_s=0.05
    )  # steady: returns
    (tmp_path / "d" / "exact_2.tmp.npz").write_bytes(b"y")
    with pytest.raises(Fail, match="settle"):
        restart_case.settle(
            str(tmp_path), "exact_*", 0.5, quiet_s=0.2, poll_s=0.05
        )  # a temp file is still being written
    with pytest.raises(Fail, match="settle"):
        restart_case.settle(
            str(tmp_path / "d"), "nothing_*", 0.3, quiet_s=0.1, poll_s=0.05
        )  # no file at all


def test_settle_names_a_refused_spill_as_infra_not_a_fail(tmp_path):
    """b63 crash54k: the host volume had 93.8 GiB free under a 93.2 GiB reserve, the engine skipped the write, and settle failed with a plain
    "no stable files" FAIL. A refused spill is the host's condition: RuntimeError (INFRA) carrying the engine's own reason."""
    log = tmp_path / "s.log"
    log.write_text(
        "WARNING APC disk: write skipped, 93.8 GiB free would fall under the 93.2 GiB reserve; checkpoints are not spilled until space is back\n"
    )
    with pytest.raises(RuntimeError, match="93.8 GiB free"):
        restart_case.settle(
            str(tmp_path / "home"), "exact_*", 0.05, poll_s=0.01, log=log
        )
    with pytest.raises(restart_case.Fail, match="no stable"):
        restart_case.settle(
            str(tmp_path / "home"),
            "exact_*",
            0.05,
            poll_s=0.01,
            log=tmp_path / "none.log",
        )
