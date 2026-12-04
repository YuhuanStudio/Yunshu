"""The GPU-queue session runner with a fake queue client: complete, resume, never-complete, contended and budget paths."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import queue, runner  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402

ENTRY = {"id": "m", "mem_gb": 20, "devices": ["m5"], "traits": ["chat"]}


def cell(cid: str, **kw):
    return parse_cell(
        cid,
        {
            "covers": ["x"],
            "level": "L1",
            "kind": "http_case",
            "target": ["server"],
            "est_s": 10,
            **kw,
        },
        "t.toml",
    )


def cell_ev(run, cid, status="PASS"):
    return {"t": "cell", "run_id": run, "cell_id": cid, "session_id": "s", "model": "m", "variant": "default", "status": status,
            "wall_s": 1.0, "probes_json": {}, "reasons": []}  # fmt: skip


class FakeGq:
    """submit() plays the job: each scripted attempt appends its events to the file the way the session process would."""

    def __init__(
        self,
        attempts,
        contended=False,
        started=1000.0,
        ended=1060.0,
        pauses=(),
        job_fields=None,
    ):
        self.job_fields = job_fields or {}
        self.attempts, self.contended, self.span, self.pauses = (
            list(attempts),
            contended,
            (started, ended),
            list(pauses),
        )
        self.submits: list[dict] = []

    def submit(self, label, argv, **kw):
        self.submits.append({"argv": argv, **kw})
        path = Path(kw["out"])
        for ev in self.attempts.pop(0):
            with path.open("a") as f:
                f.write(json.dumps(ev) + "\n")
        return f"job{len(self.submits)}"

    def wait(self, jid):
        d = {
            "id": jid,
            "state": "done",
            "rc": 0,
            "started": self.span[0],
            "ended": self.span[1],
            "pauses": self.pauses,
            "contended": self.contended,
            **self.job_fields,
        }
        return SimpleNamespace(
            id=jid, d=d, state="done", rc=0, contended=self.contended
        )

    def log_tail(self, jid, n=6):
        return "(log)"


def collect(gq, cells, tmp_path, **kw):
    events: list[dict] = []
    statuses, gpu_s = queue.submit_session(
        ENTRY,
        runner.Plan(cells, []),
        events.append,
        run_id="r1",
        spool=tmp_path,
        tier="merge",
        only=[],
        gq=gq,
        log=lambda m: None,
        **kw,
    )
    return statuses, gpu_s, events


DONE = {"t": "complete", "complete": True}
SESSION = {
    "t": "session",
    "session_id": "s",
    "model": "m",
    "status": "running",
    "load_s": 42.0,
}
OK = {**SESSION, "status": "done"}


def test_a_complete_session_is_ingested_with_its_gpu_seconds(tmp_path):
    cells = [cell("a"), cell("b")]
    gq = FakeGq([[SESSION, cell_ev("r1", "a"), cell_ev("r1", "b", "FAIL"), OK, DONE]])
    statuses, gpu_s, ev = collect(gq, cells, tmp_path)
    assert statuses == ["PASS", "FAIL"] and gpu_s == 60.0
    sess = [e for e in ev if e["t"] == "session"][-1]
    assert (
        sess["status"] == "done"
        and sess["loads"] == 1
        and sess["gpu_s"] == 60.0
        and sess["load_s"] == 42.0
    )
    assert {m["name"] for m in ev if m["t"] == "metric"} >= {"gpu_s", "wall_s"}
    sub = gq.submits[0]
    assert (
        sub["expect_complete"]
        and sub["priority"] == 3
        and not sub["quiet"]
        and "--skip-done" not in sub["argv"]
    )


def test_paused_time_is_not_gpu_time(tmp_path):
    gq = FakeGq(
        [[SESSION, cell_ev("r1", "a"), OK, DONE]],
        pauses=[[1010.0, 1030.0], [1050.0, None]],
    )
    _, gpu_s, _ = collect(gq, [cell("a")], tmp_path)
    assert gpu_s == 60.0 - 20.0 - 10.0  # an open pause lasts to the end of the job


def test_a_job_that_ends_without_complete_is_resumed_once_from_the_unfinished_cell(
    tmp_path,
):
    cells = [cell("a"), cell("b")]
    gq = FakeGq(
        [[SESSION, cell_ev("r1", "a")], [cell_ev("r1", "b"), OK, DONE]]
    )  # first attempt killed after cell a
    statuses, _, ev = collect(gq, cells, tmp_path)
    assert sorted(statuses) == ["PASS", "PASS"]
    assert (
        len(gq.submits) == 2
        and "--skip-done" in gq.submits[1]["argv"]
        and "--skip-done" not in gq.submits[0]["argv"]
    )
    sess = [e for e in ev if e["t"] == "session"][-1]
    assert sess["loads"] == 2 and any(
        m["name"] == "resume_cost_s" for m in ev if m["t"] == "metric"
    )


def test_a_session_that_never_completes_leaves_not_run_and_infra(tmp_path):
    gq = FakeGq([[SESSION, cell_ev("r1", "a")], [SESSION]])
    statuses, _, ev = collect(gq, [cell("a"), cell("b")], tmp_path)
    assert sorted(statuses) == ["NOT_RUN", "PASS"]
    assert [e for e in ev if e["t"] == "session"][-1]["status"] == "INFRA"
    assert runner.verdict(statuses, ["INFRA"]) == "INFRA"


def test_a_torn_last_line_is_not_evidence(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text(json.dumps(DONE) + "\n" + '{"t": "cell", "cell_id": "a", "sta')
    assert queue.complete(queue.read_events(p)) and len(queue.read_events(p)) == 1
    p.write_text('{"t": "complete", "comp')
    assert not queue.complete(queue.read_events(p))


def test_a_contended_timing_session_loses_its_timing_verdicts(tmp_path):
    cells = [cell("speed", timing=True), cell("wire")]
    gq = FakeGq(
        [[SESSION, cell_ev("r1", "speed"), cell_ev("r1", "wire"), OK, DONE]],
        contended=True,
    )
    statuses, _, ev = collect(gq, cells, tmp_path, timing=True)
    assert sorted(statuses) == ["INCONCLUSIVE", "PASS"]
    assert gq.submits[0]["quiet"] is True
    bad = [e for e in ev if e["t"] == "cell" and e["status"] == "INCONCLUSIVE"][0]
    assert "contended" in bad["reasons"][0]
    assert queue.judge_timing({"speed": "FAIL"}, {"speed"}, True) == {
        "speed": "FAIL"
    }  # a failure is never softened
    assert queue.judge_timing({"speed": "PASS"}, {"speed"}, False) == {"speed": "PASS"}


def test_budget_drift_and_tier_cap_are_reported(tmp_path):
    gq = FakeGq([[SESSION, cell_ev("r1", "a"), OK, DONE]], started=1.0, ended=601.0)
    _, gpu_s, ev = collect(gq, [cell("a", est_s=5)], tmp_path)
    assert any(m["name"] == "budget_drift_s" for m in ev if m["t"] == "metric")
    assert (
        not queue.over_budget(gpu_s, "merge")
        and queue.over_budget(46 * 60, "merge")
        and queue.over_budget(21 * 60, "quick")
    )


def test_session_command_carries_the_resume_flag_and_the_tree(tmp_path):
    argv = queue.session_argv(
        ENTRY, "r1", tmp_path / "e.jsonl", "merge", ["a*"], None, True
    )
    assert (
        argv[0] == "env"
        and "yunshu_verify" in argv
        and argv[argv.index("--model") + 1] == "m"
    )
    assert "--skip-done" in argv and argv[argv.index("--only") + 1] == "a*"


def test_a_session_whose_server_never_came_up_is_infra_even_though_the_job_finished(
    tmp_path,
):
    down = {"t": "session", "session_id": "s", "model": "m", "status": "INFRA"}
    gq = FakeGq(
        [
            [
                SESSION,
                {
                    **cell_ev("r1", "a"),
                    "status": "NOT_RUN",
                    "reasons": ["session did not run: server not ready"],
                },
                down,
                DONE,
            ]
        ]
    )
    statuses, _, ev = collect(gq, [cell("a")], tmp_path)
    assert (
        statuses == ["NOT_RUN"] and len(gq.submits) == 1
    )  # no blind retry of a load that failed
    assert [e for e in ev if e["t"] == "session"][-1]["status"] == "INFRA"


def test_a_model_with_several_restart_groups_runs_them_in_one_job(tmp_path):
    cells = [
        cell("a"),
        cell("b", env={"YUNSHU_X": "1"}),
        cell("c", env={"YUNSHU_X": "2"}),
    ]
    s1 = {**SESSION, "session_id": "s1", "status": "done"}
    s2 = {**SESSION, "session_id": "s2", "status": "done"}
    s3 = {**SESSION, "session_id": "s3", "status": "done"}
    gq = FakeGq(
        [[cell_ev("r1", "a"), s1, cell_ev("r1", "b"), s2, cell_ev("r1", "c"), s3, DONE]]
    )
    statuses, _gpu_s, ev = collect(gq, cells, tmp_path)
    assert statuses == ["PASS"] * 3 and len(gq.submits) == 1
    sess = [e for e in ev if e["t"] == "session"][-1]
    assert sess["status"] == "done" and sess["loads"] == 3


def test_machine_swap_is_a_warning_naming_the_cause_not_a_failure(tmp_path):
    """User 11-17: job_swap is a diagnostic column. The cell keeps its verdict; a PASS memory / speed cell carries a WARN that says it is machine-wide
    (the server's own pages are judged per process by runner.run_cell)."""
    cells = [
        cell("memory_long", kind="memory_ladder"),
        cell("speed_decode", kind="speed"),
        cell("plain"),
    ]
    gq = FakeGq(
        [
            [
                SESSION,
                cell_ev("r1", "memory_long"),
                cell_ev("r1", "speed_decode"),
                cell_ev("r1", "plain"),
                OK,
                DONE,
            ]
        ],
        job_fields={"job_swap_mb": 21400.0, "swap_mb": 0.5, "state": "done"},
    )
    statuses, _, ev = collect(gq, cells, tmp_path)
    assert statuses == ["PASS", "PASS", "PASS"]
    why = {e["cell_id"]: e["reasons"] for e in ev if e["t"] == "cell"}
    assert any(
        r.startswith("WARN") and "21400 MB" in r and "machine-wide" in r
        for r in why["memory_long"]
    )
    assert any("21400 MB" in r for r in why["speed_decode"]) and why["plain"] == []


def test_host_swap_growth_and_an_unreadable_value_are_warnings_too(tmp_path):
    cells = [cell("memory_long", kind="memory_ladder")]
    gq = FakeGq(
        [[SESSION, cell_ev("r1", "memory_long"), OK, DONE]],
        job_fields={"job_swap_mb": 0.0, "swap_mb": 3500.0, "state": "done"},
    )
    st, _, ev = collect(gq, cells, tmp_path)
    assert st == ["PASS"] and any(
        "host swap growth" in r and "3500 MB" in r
        for e in ev
        if e["t"] == "cell"
        for r in e["reasons"]
    )
    gq = FakeGq(
        [[SESSION, cell_ev("r1", "memory_long"), OK, DONE]],
        job_fields={"job_swap_mb": None, "swap_mb": 0.0, "state": "done"},
    )
    st, _, ev = collect(
        gq, cells, tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path
    )
    assert st == ["PASS"] and any(
        "unreadable" in r for e in ev if e["t"] == "cell" for r in e["reasons"]
    )


def test_a_quiet_job_with_little_swap_keeps_its_verdicts(tmp_path):
    gq = FakeGq(
        [[SESSION, cell_ev("r1", "memory_long"), OK, DONE]],
        job_fields={"job_swap_mb": 0.0, "swap_mb": 0.07, "state": "done"},
    )
    st, _, _ = collect(gq, [cell("memory_long", kind="memory_ladder")], tmp_path)
    assert st == ["PASS"]


# -- per-process swap (VF-SWAP1): the server's own compressed bytes before and after a memory / ladder / soak cell ----------------
def _client(values):
    it = iter(values)

    class R:
        def __init__(self, v):
            self.status_code = 200
            self._v = v

        def json(self):
            return {"process": {} if self._v is None else {"compressed_bytes": self._v}}

    class C:
        def get(self, path, **kw):
            return R(next(it))

    return C()


def _run(values, status="PASS"):
    from yunshu_verify import executors, runner
    from yunshu_verify.executors import Ctx, Outcome

    executors._load()
    saved = executors._RUN["memory_ladder"]
    executors._RUN["memory_ladder"] = lambda cell, ctx: Outcome(status)
    try:
        return runner.run_cell(
            cell("memory_long", kind="memory_ladder"), Ctx(client=_client(values))
        )[0]
    finally:
        executors._RUN["memory_ladder"] = saved


MIB = 2**20


def test_process_compressed_growth_over_256_mib_fails_naming_the_growth():
    out = _run([100 * MIB, 600 * MIB])
    assert out.status == "FAIL" and "500 MiB" in out.reasons[0]


def test_small_growth_passes_and_records_the_number():
    out = _run([100 * MIB, 150 * MIB])
    assert out.status == "PASS" and any(
        m["name"] == "process_compressed_growth_mib" and m["value"] == 50.0
        for m in out.metrics
    )


def test_a_missing_field_is_inconclusive_never_a_pass():
    out = _run([None, None])
    assert out.status == "INCONCLUSIVE" and "process.compressed_bytes" in out.reasons[0]


def test_a_cell_that_already_failed_keeps_its_own_verdict():
    assert _run([100 * MIB, 900 * MIB], status="FAIL").status == "FAIL"


def test_a_failing_memory_cell_still_reports_the_servers_own_compressed_growth():
    out = _run([100 * MIB, 130 * MIB], status="FAIL")
    assert out.status == "FAIL" and any(
        m["name"] == "process_compressed_growth_mib" and m["value"] == 30.0
        for m in out.metrics
    )


def test_snapshot_tree_tolerates_a_racing_submit(tmp_path, monkeypatch):
    """Two submits on one sha: the loser's ``worktree add`` fails because the winner made the tree; the tree is accepted (gate6-main-fn died on this)."""
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }
    import os

    def run(*a):
        return subprocess.run(
            ["git", "-C", str(repo), *a],
            check=True,
            capture_output=True,
            env={**os.environ, **env},
        )

    run("init", "-q")
    (repo / "f").write_text("x")
    run("add", "f")
    run("commit", "-qm", "c")
    sha = run("rev-parse", "HEAD").stdout.decode().strip()
    snaps = tmp_path / "snaps"
    monkeypatch.setattr(queue, "REPO_ROOT", repo)
    monkeypatch.setattr(queue, "SNAPSHOTS", snaps)
    run(
        "worktree", "add", "--detach", str(snaps / sha[:12]), sha
    )  # the winner, made between the loser's exists() and its add
    real_exists = Path.exists
    monkeypatch.setattr(
        Path, "exists", lambda p: False if p == snaps / sha[:12] else real_exists(p)
    )
    assert queue.snapshot_tree(log=lambda m: None) == snaps / sha[:12]


def long_cell(cid, kind, rungs):
    return parse_cell(
        cid,
        {
            "covers": ["x"],
            "level": "L2",
            "kind": kind,
            "target": ["server"],
            "est_s": 10,
            "rungs": rungs,
        },
        "t.toml",
    )


def test_session_with_a_long_context_ladder_reserves_the_long_headroom(tmp_path):
    # 11-21: a 2B session declared 14 GiB, its 64K-256K ladder peaked at 59 GiB and held p1/p0 jobs in wait-mem behind it
    entry = {"id": "m", "devices": ["m5"], "traits": ["chat"], "mem_gb": 14}
    for kind, rungs, floor in (
        ("long_ladder", [65536, 131072, 262144], 14 + 2 * queue.LONG_HEADROOM_GB),
        ("memory_ladder", [1024, 8192, 32768, 65536], 14 + queue.LONG_HEADROOM_GB),
    ):
        gq = FakeGq([[SESSION, cell_ev("r1", "l"), OK, DONE]])
        events: list[dict] = []
        queue.submit_session(
            entry,
            runner.Plan([long_cell("l", kind, rungs)], []),
            events.append,
            run_id="r1",
            spool=tmp_path,
            tier="merge",
            only=[],
            gq=gq,
            log=lambda m: None,
        )
        assert gq.submits[0]["mem_gb"] >= floor, (kind, gq.submits[0]["mem_gb"])


def test_session_without_long_cells_keeps_the_plain_reservation(tmp_path):
    entry = {"id": "m", "devices": ["m5"], "traits": ["chat"], "mem_gb": 14}
    gq = FakeGq([[SESSION, cell_ev("r1", "a"), OK, DONE]])
    queue.submit_session(
        entry,
        runner.Plan([cell("a"), long_cell("l", "memory_ladder", [1024, 8192])], []),
        lambda e: None,
        run_id="r1",
        spool=tmp_path,
        tier="merge",
        only=[],
        gq=gq,
        log=lambda m: None,
    )
    assert gq.submits[0]["mem_gb"] == 14


def apc_fork_cell(tokens):
    return parse_cell(
        "fork",
        {
            "covers": ["x"],
            "level": "L2",
            "kind": "apc_fork_below_tip",
            "target": ["server"],
            "est_s": 10,
            "tokens": tokens,
        },
        "t.toml",
    )


def test_apc_fork_below_tip_60k_prompt_reserves_the_long_peak(tmp_path):
    # 12-04: the 27B apc_fork_below_tip session (four ~60K prefills) declared 46 GB and peaked at 66.8 / 67.0 GB (jobs 1204-114200-00-gengap-c33b-*, 1204-132414-00-gengap-c33c-976e29ad-27b-*)
    entry = {"id": "m", "devices": ["m5"], "traits": ["chat"], "mem_gb": 46}
    gq = FakeGq([[SESSION, cell_ev("r1", "fork"), OK, DONE]])
    queue.submit_session(
        entry,
        runner.Plan([apc_fork_cell(60000)], []),
        lambda e: None,
        run_id="r1",
        spool=tmp_path,
        tier="merge",
        only=[],
        gq=gq,
        log=lambda m: None,
    )
    assert gq.submits[0]["mem_gb"] >= 70, gq.submits[0]["mem_gb"]


def test_machine_swap_warns_only_a_passing_swap_kind_cell_and_never_changes_a_verdict(
    tmp_path,
):
    cells = [
        cell("mem_ok", kind="memory_ladder"),
        cell("mem_bad", kind="memory_ladder"),
        cell("soak_ok", kind="soak"),
    ]
    gq = FakeGq(
        [
            [
                SESSION,
                cell_ev("r1", "mem_ok"),
                cell_ev("r1", "mem_bad", "FAIL"),
                cell_ev("r1", "soak_ok"),
                OK,
                DONE,
            ]
        ],
        job_fields={"job_swap_mb": 0.0, "swap_mb": 2500.0, "state": "done"},
    )
    st, _, ev = collect(gq, cells, tmp_path)
    assert st == ["PASS", "FAIL", "PASS"]
    why = {e["cell_id"]: e["reasons"] for e in ev if e["t"] == "cell"}
    for cid in ("mem_ok", "soak_ok"):
        assert any(r.startswith("WARN") and "2500 MB" in r for r in why[cid]), cid
    assert why["mem_bad"] == []
