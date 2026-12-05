"""Server sessions without a model: a stand-in HTTP server plays the engine, so process start, readiness, the
cell run, the settings grouping and the cleanup (the server is always killed) are tested on CPU in seconds."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import sys
import textwrap
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import runner, serverlaunch, session, target  # noqa: E402
from yunshu_verify.spec import Cell, parse_cell  # noqa: E402

# an upper bound for a hang only: wait_ready returns the moment /health/ready answers and fails at once when the process exits or reports a load error, so a loaded host (full M3 run) is waited out, not failed after a fixed 20 s
READY_S = 240.0

SERVER = textwrap.dedent(
    """
    import json, sys, time
    from http.server import BaseHTTPRequestHandler, HTTPServer
    port, delay = int(sys.argv[-1]), float(sys.argv[-2])
    started = time.time()
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code); self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            ready = time.time() - started >= delay
            if self.path == "/health/ready": self.reply(200 if ready else 503, {"ready": ready, **({"reason": "m: ModuleNotFoundError: No module named 'x'"} if delay == 99 else {"reason": "'/m' cannot be served: no config.json"} if delay == 98 else {})})
            elif self.path == "/v1/models": self.reply(200, {"data": [{"id": "stand-in"}]})
            elif self.path == "/ping": self.reply(200, {"ok": True})
            else: self.reply(404, {"error": {"message": "nf"}})
    try:
        srv = HTTPServer(("127.0.0.1", port), H)
    except OSError as exc:
        print("error: address already in use", exc, flush=True); sys.exit(1)
    srv.serve_forever()
    """
)


@pytest.fixture(autouse=True)
def _fast_polling(monkeypatch):
    monkeypatch.setattr(target, "POLL_S", 0.1)


@pytest.fixture(autouse=True)
def _no_leaked_children():
    """A unit test leaves no live child process (ports: tests/unit/conftest.py gives each xdist worker its own range outside 18990-18999): the stand-ins of an
    earlier version of these tests outlived their pytest (PPID 1), held ports 18991/18992 for 4 h and made a real-model job POST to one."""
    me = os.getpid()
    before = target.process_tree(me)
    yield
    leaked = settled_leaks(me, before)
    for p in leaked:
        with contextlib.suppress(ProcessLookupError):
            os.kill(p, signal.SIGKILL)  # only this test's own children
    assert not leaked, f"the test left live child processes: {leaked}"


def settled_leaks(me: int, before: set[int], grace_s: float = 3.0) -> list[int]:
    """Children of this process that are new since ``before`` and still alive after ``grace_s`` of polling. A child that is mid-exit at the moment
    of the check (a `ps` / `git` another thread of the run spawned, the stand-in's last instants after SIGKILL) is not a leak: the 11-22 full suite
    failed this test's teardown on pid 67726 with the stand-in already killed and reaped (``assert not alive(srv.proc.pid)`` had passed)."""
    deadline = time.monotonic() + grace_s
    while True:
        leaked = [p for p in target.process_tree(me) - before - {me} if alive(p)]
        if not leaked or time.monotonic() >= deadline:
            return leaked
        time.sleep(0.05)


@pytest.fixture
def script(tmp_path):
    p = tmp_path / "server.py"
    p.write_text(SERVER)
    return p


def make_server(script, delay=0.0, log=None, **kw):
    return target.Server(
        Path("/nonexistent"),
        {},
        log or script.parent / "s.log",
        argv=[sys.executable, str(script), str(delay)],
        **kw,
    )


def alive(pid: int) -> bool:
    """Running, not merely present: a child that exited and is not yet reaped is a zombie, and ``kill(pid, 0)`` succeeds on it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    import subprocess

    stat = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    return bool(stat) and not stat.startswith("Z")


def test_server_becomes_ready_serves_requests_and_is_killed_on_stop(script):
    srv = make_server(script, delay=0.5)
    try:
        assert (
            srv.wait_ready(timeout=READY_S) >= 0.4
        )  # not ready before the stand-in's delay
        assert srv.model_id == "stand-in"
        assert srv.client().get("/ping").json() == {"ok": True}
    finally:
        srv.stop()
    assert not alive(srv.proc.pid)


def test_server_that_exits_reports_its_log_tail(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import sys\nprint('model load failed: boom')\nsys.exit(3)\n")
    srv = target.Server(
        Path("/x"), {}, tmp_path / "bad.log", argv=[sys.executable, str(bad)]
    )
    try:
        with pytest.raises(
            RuntimeError, match=r"(?s)exited rc=3.*model load failed: boom"
        ):
            srv.wait_ready(timeout=READY_S)
    finally:
        srv.stop()


def test_a_model_that_failed_to_load_fails_at_once_with_the_reason(script):
    srv = make_server(
        script, delay=99
    )  # the stand-in reports a load error from its first answer
    try:
        t0 = time.monotonic()
        with pytest.raises(target.LoadFailedError, match="ModuleNotFoundError"):
            srv.wait_ready(timeout=READY_S)
        assert time.monotonic() - t0 < 10
    finally:
        srv.stop()


def test_a_model_path_that_cannot_be_served_fails_at_once_too(script):
    srv = make_server(
        script, delay=98
    )  # reason without an Error class name: the server's own "cannot be served"
    try:
        t0 = time.monotonic()
        with pytest.raises(target.LoadFailedError, match="cannot be served"):
            srv.wait_ready(timeout=READY_S)
        assert time.monotonic() - t0 < 10
    finally:
        srv.stop()


def test_server_that_never_becomes_ready_times_out_and_is_still_killed(script):
    srv = make_server(script, delay=60)
    try:
        with pytest.raises(
            RuntimeError,
            match=r"not ready after 1s \(last: /health/ready answered .*ready.*false",
        ):
            srv.wait_ready(timeout=1)
    finally:
        srv.stop()
    assert not alive(srv.proc.pid)


def test_a_server_that_loses_a_bind_race_moves_to_the_next_port(script, tmp_path):
    import socket

    # takes the port after the probe, like a server another worker just started
    squatter = socket.socket()
    squatter.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    first = target.free_port()
    squatter.bind(("127.0.0.1", first))
    squatter.listen()
    real = target.free_port
    ports = iter([first])
    try:
        import yunshu_verify.target as t

        t.free_port = lambda skip=frozenset(): next(ports, None) or real(skip | {first})
        srv = make_server(script)
        try:
            assert srv.wait_ready(timeout=READY_S) >= 0
            assert srv.port != first and srv.port in serverlaunch.PORTS
        finally:
            srv.stop()
    finally:
        t.free_port = real
        squatter.close()


def run_cells(script, tmp_path, cells, monkeypatch):
    """session.run_model with the stand-in server in place of `yunshu serve`."""
    (tmp_path / "M").mkdir(exist_ok=True)
    (tmp_path / "M" / "config.json").write_text("{}")
    monkeypatch.setattr(
        session,
        "Server",
        lambda d, env, log: target.Server(
            d, env, log, argv=[sys.executable, str(script), "0"]
        ),
    )
    entry = {"id": "m", "dir": "M", "traits": ["chat"]}
    plan = runner.select(cells, target="server", traits={"chat"})
    ev: list[dict] = []
    st = session.run_model(
        entry,
        plan,
        lambda c: [],
        ev.append,
        run_id="r",
        models_dir=str(tmp_path),
        log_root=tmp_path,
    )
    return st, ev


def cell(name, path, status=200, **kw):
    return parse_cell(
        name,
        {
            "covers": ["route:GET /ping"],
            "level": "L1",
            "kind": "http_case",
            "target": ["server"],
            "est_s": 1,
            "step": [{"method": "GET", "path": path, "expect": [{"status": status}]}],
            **kw,
        },
        "t.toml",
    )


def test_one_session_runs_every_cell_of_the_model_against_one_server(
    script, tmp_path, monkeypatch
):
    starts = []
    real = target.Server

    def counting(d, env, log):
        starts.append(env)
        return real(d, env, log, argv=[sys.executable, str(script), "0"])

    (tmp_path / "M").mkdir()
    (tmp_path / "M" / "config.json").write_text("{}")
    monkeypatch.setattr(session, "Server", counting)
    cells = [cell("a", "/ping"), cell("b", "/ping"), cell("c", "/missing", status=200)]
    plan = runner.select(cells, target="server", traits={"chat"})
    ev: list[dict] = []
    st = session.run_model(
        {"id": "m", "dir": "M", "traits": ["chat"]},
        plan,
        lambda c: [],
        ev.append,
        run_id="r",
        models_dir=str(tmp_path),
        log_root=tmp_path,
    )
    assert len(starts) == 1  # one load for all three cells
    assert st == [
        "PASS",
        "PASS",
        "FAIL",
    ]  # the third expectation is wrong on purpose: a failure is reported, not hidden
    assert [e["status"] for e in ev if e["t"] == "session"] == [
        "running",
        "running",
        "done",
    ]
    assert runner.verdict(st, ["done"]) == "FAIL"
    assert next(e for e in ev if e["t"] == "session" and "load_s" in e)["load_s"] >= 0


def test_cells_that_need_different_settings_get_separate_servers(
    script, tmp_path, monkeypatch
):
    envs = []
    real = target.Server
    (tmp_path / "M").mkdir()
    (tmp_path / "M" / "config.json").write_text("{}")
    monkeypatch.setattr(
        session,
        "Server",
        lambda d, env, log: (
            envs.append(env)
            or real(d, env, log, argv=[sys.executable, str(script), "0"])
        ),
    )
    cells = [cell("a", "/ping"), cell("b", "/ping", env={"YUNSHU_X": "1"})]
    plan = runner.select(cells, target="server", traits={"chat"})
    session.run_model(
        {"id": "m", "dir": "M", "traits": ["chat"]},
        plan,
        lambda c: [],
        lambda e: None,
        run_id="r",
        models_dir=str(tmp_path),
        log_root=tmp_path,
    )
    diag = {
        "YUNSHU_DEBUG_ROUTES": "1",
        "YUNSHU_AUTH_DISABLED": "1",
    }  # the diagnostics every session mounts
    assert all(
        "YUNSHU_OBSERVE" not in e for e in envs
    )  # it would change timing, logprobs and capture files
    assert envs == [diag, {**diag, "YUNSHU_X": "1"}]


def test_model_variable_is_the_served_id_and_trait_mismatch_is_na(
    script, tmp_path, monkeypatch
):
    c = parse_cell(
        "v",
        {
            "covers": ["route:GET /ping"],
            "level": "L1",
            "kind": "http_case",
            "target": ["server"],
            "est_s": 1,
            "step": [
                {
                    "method": "GET",
                    "path": "/v1/models",
                    "expect": [{"json": "data.0.id", "eq": "${model}"}],
                }
            ],
        },
        "t.toml",
    )
    needs = cell("n", "/ping", requires=["vision"])
    st, ev = run_cells(script, tmp_path, [c, needs], monkeypatch)
    assert sorted(st) == ["N/A", "PASS"]
    assert next(e for e in ev if e["cell_id"] == "n")["reasons"] == ["trait:vision"]


def test_inproc_cells_do_not_run_in_a_server_session():
    inproc = Cell("i", ("route:GET /x",), "L1", "http_case")
    assert runner.select([inproc], target="server").run == []


def _event_rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_session_whose_cell_never_ran_exits_nonzero_and_names_it(
    tmp_path, monkeypatch, capsys
):
    """A job that finished with a NOT_RUN / INFRA cell must not look done (rc 0): the log ends with one FAILED line and the exit is 3."""
    import types

    from yunshu_verify import cli, cli_run, session

    def fake_run_model(entry, plan, items, emit, **kw):
        emit(
            {
                "t": "cell",
                "cell_id": "memory_ladder",
                "status": "NOT_RUN",
                "reasons": ["session did not run: model load failed: NameError"],
            }
        )
        emit({"t": "cell", "cell_id": "other", "status": "PASS", "reasons": []})

    monkeypatch.setattr(session, "run_model", fake_run_model)
    monkeypatch.setattr(
        session, "catalog_entry", lambda m: {"id": "m", "traits": ["chat"]}
    )
    monkeypatch.setattr(cli_run, "_items_provider", lambda: lambda cell: [])
    a = types.SimpleNamespace(
        model="m",
        record_golden=False,
        tier=None,
        only=["memory_ladder"],
        skip_done=False,
        events=str(tmp_path / "ev.jsonl"),
        run_id="r",
        models_dir=None,
    )
    assert cli.cmd_session(a) == 3
    out = capsys.readouterr().out
    assert (
        "FAILED: memory_ladder NOT_RUN: session did not run: model load failed: NameError"
        in out
    )
    assert _event_rows(tmp_path / "ev.jsonl")[-1].get("complete") is True, (
        "the closing record is still written, so the queue does not rerun the job"
    )


def test_ready_answer_of_another_servers_port_is_not_our_readiness(
    script, tmp_path, monkeypatch
):
    """Two sessions that probed the same free port: the loser's process exits on 'address already in use', but the winner's
    stand-in already answers /health/ready on that port. The loser must not report ready (it did before: 0.044 s)."""
    winner = make_server(script, delay=0.0, log=tmp_path / "w.log")
    try:
        deadline = time.monotonic() + 20
        while True:  # the winner listens
            try:
                if target.listener_pids(
                    winner.port, target.process_tree(winner.proc.pid)
                ):
                    break
            except Exception:  # noqa: BLE001
                pass
            assert time.monotonic() < deadline
            time.sleep(0.1)
        real, calls = target.free_port, []

        def same_first(
            skip=frozenset(),
        ):  # the race: the first probe hands the loser the winner's port
            calls.append(1)
            return winner.port if len(calls) == 1 else real(skip | {winner.port})

        monkeypatch.setattr(target, "free_port", same_first)
        loser = make_server(script, delay=0.5, log=tmp_path / "l.log")
        try:
            elapsed = loser.wait_ready(timeout=READY_S)
            assert loser.port != winner.port, "the loser must move to its own port"
            assert (
                elapsed >= 0.4
            )  # its own stand-in's delay, not the winner's instant answer
            assert target.listener_pids(loser.port, target.process_tree(loser.proc.pid))
        finally:
            loser.stop()
    finally:
        winner.stop()


def test_an_exited_unreaped_child_is_not_a_leak_but_a_running_one_is():
    """The 11-22 full-suite teardown failure (pid 67726, server already killed and reaped): a child that has exited but not been waited on is a
    zombie, ``os.kill(pid, 0)`` succeeds on it and the check called it live."""
    import subprocess

    me = os.getpid()
    before = target.process_tree(me)
    done = subprocess.Popen(["true"])
    time.sleep(0.5)  # exited, not reaped: a zombie
    try:
        assert settled_leaks(me, before, grace_s=0.0) == []
    finally:
        done.wait()
    long_ = subprocess.Popen(["sleep", "30"])
    try:
        assert settled_leaks(me, before, grace_s=0.3) == [long_.pid]
    finally:
        long_.kill()
        long_.wait()


def test_tree_packages_come_from_the_tree_under_test(tmp_path):
    for n, init in (
        ("yunshu_engine", True),
        ("yunshu_gateway", True),
        ("yunshu_kv", False),
        ("yunshu_verify", True),
        ("other", True),
    ):
        d = tmp_path / "python" / n
        d.mkdir(parents=True)
        if init:
            (d / "__init__.py").write_text("")
    assert target.tree_packages(tmp_path) == (
        "yunshu_engine",
        "yunshu_gateway",
    )  # no yunshu_kv here: never demanded of this tree
    assert target.tree_packages(tmp_path, own=True) == (
        "yunshu_engine",
        "yunshu_gateway",
        "yunshu_verify",
    )


def test_port_ownership_does_not_call_lsof(script, tmp_path, monkeypatch):
    """The readiness probe that decides ownership must not depend on a 10 s ``lsof`` (job 1126-151542 apc-restart-after-crash-54k: INFRA
    "lsof ... timed out after 10 seconds"). It reads the server process tree's own sockets."""
    import subprocess

    real_run = subprocess.run

    def no_subprocess(*a, **k):
        if a[0][0] == "lsof":
            raise subprocess.TimeoutExpired(a[0], 10)
        return real_run(*a, **k)

    srv = make_server(script, delay=0.0, log=tmp_path / "s.log")
    try:
        srv.wait_ready(timeout=READY_S)
        monkeypatch.setattr(subprocess, "run", no_subprocess)
        assert srv._owns_port()
        assert not target.listener_pids(srv.port + 1, {srv.proc.pid})
    finally:
        monkeypatch.undo()
        srv.stop()


def _session_exit(tmp_path, monkeypatch, statuses):
    import types

    from yunshu_verify import cli, cli_run, session

    def fake_run_model(entry, plan, items, emit, **kw):
        for i, st in enumerate(statuses):
            emit({"t": "cell", "cell_id": f"c{i}", "status": st, "reasons": []})

    monkeypatch.setattr(session, "run_model", fake_run_model)
    monkeypatch.setattr(
        session, "catalog_entry", lambda m: {"id": "m", "traits": ["chat"]}
    )
    monkeypatch.setattr(cli_run, "_items_provider", lambda: lambda cell: [])
    a = types.SimpleNamespace(
        model="m",
        record_golden=False,
        tier=None,
        only=[],
        skip_done=False,
        events=str(tmp_path / "ev.jsonl"),
        run_id="r",
        models_dir=None,
    )
    return cli.cmd_session(a), _event_rows(tmp_path / "ev.jsonl")[-1]


def test_a_session_with_a_fail_or_inconclusive_cell_does_not_exit_zero(
    tmp_path, monkeypatch
):
    """2026-11-28: vrest-seed-gemma was gpuq 'done rc=0' while its only cell was INCONCLUSIVE."""
    assert _session_exit(tmp_path, monkeypatch, ["PASS", "N/A"])[0] == 0
    rc, last = _session_exit(tmp_path, monkeypatch, ["PASS", "INCONCLUSIVE"])
    assert rc == 4 and last.get("complete") is True
    assert _session_exit(tmp_path, monkeypatch, ["INCONCLUSIVE", "FAIL"])[0] == 1
    assert _session_exit(tmp_path, monkeypatch, ["FAIL", "NOT_RUN"])[0] == 3


def test_an_m3_session_whose_cell_failed_is_a_verdict_not_an_infra_run(
    tmp_path, monkeypatch
):
    """cmd_session now exits 1 / 4 for a FAIL / INCONCLUSIVE cell; the M3 lane must not read that exit as a broken session."""
    import types

    from yunshu_verify import cli_run, m3, session

    for rc, cell_status in ((1, "FAIL"), (4, "INCONCLUSIVE"), (3, "NOT_RUN")):
        seen = {}

        def fake_run_on_m3(
            entry, run_id, tier, only, emit, *a, rc=rc, cell_status=cell_status, **k
        ):
            emit(
                {
                    "t": "cell",
                    "cell_id": "c",
                    "status": cell_status,
                    "reasons": [],
                    "run_id": run_id,
                }
            )
            emit({"t": "complete", "complete": True, "run_id": run_id})
            return rc

        monkeypatch.setattr(m3, "run_on_m3", fake_run_on_m3)
        monkeypatch.setattr(
            session,
            "catalog_entry",
            lambda m: {"id": "m", "traits": [], "devices": ["m3"]},
        )
        monkeypatch.setattr(
            cli_run,
            "_finish",
            lambda store, run_id, started, cells, sessions, failed, *a, seen=seen, **k: (
                seen.update(failed=failed) or 0
            ),
        )
        monkeypatch.setattr(m3, "preflight", lambda *a, **k: None)
        monkeypatch.setattr(cli_run.cov, "load_specs", lambda: [])
        monkeypatch.setattr(cli_run.manifest, "build", lambda: [])
        a = types.SimpleNamespace(
            model="m",
            device="m3",
            tier=None,
            only=[],
            results=str(tmp_path / f"r{rc}"),
            models_dir=None,
            no_lock=False,
            cost=None,
        )
        cli_run.cmd_run(a)
        assert seen["failed"] is (rc == 3), (rc, seen)
