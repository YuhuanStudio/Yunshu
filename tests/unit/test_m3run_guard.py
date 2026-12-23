"""m3run's stall guard and status parser, with a fake queue and clock (no ssh, no helper, no real waiting)."""

import io
import itertools
import queue
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts/dev"
sys.path.insert(0, str(DEV))

import m3run_guard as g  # noqa: E402


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class FakeQueue:
    """Items: str lines, None (end of stream), or a float (that many seconds of silence).

    get() on an empty or silent step advances the fake clock by the poll interval, like a real timeout."""

    def __init__(self, items, clock: FakeClock) -> None:
        self.items = list(items)
        self.clock = clock

    def get(self, timeout: float):
        if not self.items:
            self.clock.t += timeout
            raise queue.Empty
        item = self.items.pop(0)
        if isinstance(item, float):
            self.clock.t += item
            raise queue.Empty
        return item


def _run(items, *, limit_s=900.0, arm="m3run: running"):
    clock = FakeClock()
    stalls = []
    out = io.StringIO()
    rc = g.watch(
        FakeQueue(items, clock),
        g.IdleClock(limit_s, now=clock),
        arm,
        out,
        lambda idle: stalls.append(idle),
        poll_s=1.0,
    )
    return rc, stalls, out.getvalue()


def test_idle_clock_is_disarmed_until_arm_and_never_stalls_before_it():
    clock = FakeClock()
    idle = g.IdleClock(60, now=clock)
    clock.t = 10_000
    assert not idle.armed and not idle.stalled() and idle.idle_s() == 0.0
    idle.touch()  # output before arming does not arm
    assert not idle.armed


def test_idle_clock_stalls_at_the_limit_and_touch_resets_it():
    clock = FakeClock()
    idle = g.IdleClock(60, now=clock)
    idle.arm()
    clock.t = 59.9
    assert not idle.stalled()
    idle.touch()
    clock.t = 100.0
    assert not idle.stalled() and idle.idle_s() == pytest.approx(40.1)
    clock.t = 120.0
    assert idle.stalled()


def test_zero_limit_disables_the_guard():
    clock = FakeClock()
    idle = g.IdleClock(0, now=clock)
    idle.arm()
    clock.t = 10**9
    assert not idle.stalled()


def test_silence_before_the_arm_marker_is_not_a_stall():
    rc, stalls, out = _run(["uv sync...\n", 5000.0, None])
    assert (rc, stalls) == (0, [])
    assert out == "uv sync...\n"


def test_silence_after_the_arm_marker_kills_and_exits_124():
    rc, stalls, out = _run(["m3run: running (job j)\n", "pytest ok\n", 1000.0, None])
    assert rc == g.STALL_EXIT
    assert len(stalls) == 1 and stalls[0] >= 900
    assert "pytest ok\n" in out


def test_steady_output_keeps_the_job_alive_and_end_of_stream_returns_zero():
    rc, stalls, out = _run(
        ["m3run: running (job j)\n", 600.0, "still going\n", 600.0, "done\n", None]
    )
    assert rc == 0 and stalls == []
    assert out.endswith("done\n")


def test_stall_limit_is_measured_from_the_last_output_line():
    rc, stalls, _ = _run(
        ["m3run: running\n", 800.0, "tick\n", 800.0, None], limit_s=900.0
    )
    assert rc == 0 and stalls == []


def test_parse_status_reads_now_and_records_and_alive_flags():
    text = (
        "now=1000\n"
        "## 1-2-3\nid=1-2-3\nstate=running\nlock=1\npid=42\nstarted=900\nwt=/w\ncmd=pytest -q\nalive=1\n"
        "## 4-5-6\nid=4-5-6\nstate=queued\nlock=1\npid=43\nqueued=950\nwt=/w2\ncmd=uv run x\nalive=0\n"
        "garbage line without equals\n"
    )
    now, jobs = g.parse_status(text)
    assert now == 1000
    assert [j.name for j in jobs] == ["1-2-3", "4-5-6"]
    assert jobs[0].alive is True and jobs[0].has_lock and jobs[0].fields["pid"] == "42"
    assert jobs[1].alive is False and jobs[1].state == "queued"


def test_parse_status_without_now_reports_no_status():
    now, jobs = g.parse_status("")
    assert now is None and jobs == []
    assert "no status" in g.render_status("")


def test_render_status_shows_holder_queue_and_stale_records_in_order():
    text = (
        "now=1000\n"
        "## run\nid=run\nstate=running\nlock=1\npid=42\nstarted=700\nwt=/a/wt\ncmd=python -m pytest -q x\nalive=1\n"
        "## q-late\nid=q-late\nstate=queued\nlock=1\npid=51\nqueued=980\nwt=/c\ncmd=late\nalive=1\n"
        "## q-early\nid=q-early\nstate=queued\nlock=1\npid=50\nqueued=900\nwt=/b\ncmd=early\nalive=1\n"
        "## nolock\nid=nolock\nstate=running\nlock=0\npid=60\nstarted=990\nwt=/d\ncmd=probe\nalive=1\n"
        "## dead\nid=dead\nstate=running\nlock=1\npid=7\nstarted=1\nwt=/e\ncmd=gone\nalive=0\n"
    )
    report = g.render_status(text)
    lines = report.splitlines()
    assert lines[0] == "lock: held by pid 42, running 5m00s"
    assert "worktree: /a/wt" in report and "command: python -m pytest -q x" in report
    assert lines[lines.index("queued: 2") + 1].startswith("  1. waiting 1m40s")
    assert "early" in lines[lines.index("queued: 2") + 2]
    assert "no-lock jobs running: 1" in report and "pid 60" in report
    assert "stale records (process gone): 1" in report
    assert "gone" not in report.split("stale records")[0]


def test_render_status_with_free_lock_and_long_command_truncates():
    long_cmd = "x" * 400
    text = (
        f"now=5\n## q\nstate=queued\nlock=1\nqueued=1\nwt=/w\ncmd={long_cmd}\nalive=1\n"
    )
    report = g.render_status(text)
    assert report.splitlines()[0] == "lock: free"
    assert "..." in report and long_cmd not in report
    assert len(max(report.splitlines(), key=len)) < g.CMD_CHARS + 40


def test_age_formats_minutes_and_hours():
    assert g._age(0) == "0m00s"
    assert g._age(125) == "2m05s"
    assert g._age(3725) == "1h02m"


PYTEST = ["python", "-m", "pytest", "-q"]
NOT_FOUND = "ERROR: file or directory not found: scripts/dev/a.py scripts/dev/b.py\n"


def test_space_in_one_argument_is_refused_before_shipping():
    assert g.several_paths_in_one_arg(PYTEST + ["a.py b.py"])
    assert not g.several_paths_in_one_arg(PYTEST + ["a.py", "b.py"])
    assert not g.several_paths_in_one_arg(["echo", "a b"])


def test_quoted_file_list_is_a_loud_error_even_with_exit_zero():
    assert g.nothing_ran_error(PYTEST + ["a.py b.py"], 0, "") == g.ONE_ARG_MESSAGE


def test_pytest_exit_4_is_nothing_ran_and_names_the_pytest_error():
    msg = g.nothing_ran_error(PYTEST + ["a.py"], 4, "junk\n" + NOT_FOUND)
    assert msg.startswith("m3run: NOTHING RAN (pytest exit 4) — this is not a pass")
    assert "not found" in msg


def test_pytest_exit_5_is_nothing_ran():
    msg = g.nothing_ran_error(["python3", "-m", "pytest"], 5, "")
    assert msg == "m3run: NOTHING RAN (pytest exit 5) — this is not a pass"


def test_normal_pytest_exits_are_untouched():
    assert g.nothing_ran_error(PYTEST + ["a.py"], 0, "1 passed\n") is None
    assert g.nothing_ran_error(PYTEST + ["a.py"], 1, "1 failed\n") is None


def test_exit_4_from_a_non_pytest_command_is_not_flagged():
    assert g.nothing_ran_error(["ls", "nope"], 4, NOT_FOUND) is None


def test_check_args_subcommand_refuses_with_exit_2(capsys):
    assert g.main(["check-args", "--", *PYTEST, "a.py b.py"]) == 2
    assert capsys.readouterr().err.strip() == g.ONE_ARG_MESSAGE
    assert g.main(["check-args", "--", *PYTEST, "a.py", "b.py"]) == 0


def test_nothing_ran_subcommand_prints_the_message_and_returns_4(tmp_path, capsys):
    tail = tmp_path / "tail"
    tail.write_text(NOT_FOUND)
    rc = g.main(
        ["nothing-ran", "--rc", "4", "--tail-file", str(tail), "--", *PYTEST, "a.py"]
    )
    assert rc == 4  # never exit 0 when nothing ran
    assert "NOTHING RAN (pytest exit 4)" in capsys.readouterr().err
    tail.write_text("1 passed\n")
    assert (
        g.main(["nothing-ran", "--rc", "0", "--tail-file", str(tail), "--", *PYTEST])
        == 0
    )
    assert capsys.readouterr().err == ""


def test_a_shell_string_is_not_refused_and_its_pytest_exit_4_still_counts():
    shell = ["bash", "-c", "cd sub && python -m pytest -q a.py b.py"]
    assert not g.several_paths_in_one_arg(shell)
    assert not g.several_paths_in_one_arg(
        ["bash", "-c", "cd x && python tool.py --out y.py"]
    )
    assert g.nothing_ran_error(shell, 0, "5 passed in 1s\n") is None
    assert "NOTHING RAN" in g.nothing_ran_error(
        shell, 4, "ERROR: file or directory not found: a.py b.py"
    )


def test_client_gone_when_the_parent_was_reparented_to_pid_1():
    # the session died: the queued shell is an orphan now, its ppid is launchd (1)
    assert g.client_gone(recorded_ppid=900, current_ppid=1) is True


def test_client_gone_when_the_ppid_changed_to_something_else():
    assert g.client_gone(recorded_ppid=900, current_ppid=77) is True


def test_client_alive_when_the_ppid_still_matches():
    assert g.client_gone(recorded_ppid=900, current_ppid=900) is False


def test_client_gone_is_false_when_either_side_is_unknown():
    assert g.client_gone(None, 900) is False
    assert g.client_gone(900, None) is False
    assert g.client_gone(None, None) is False


def test_client_recorded_as_pid_1_is_gone_even_if_it_never_changes():
    assert g.client_gone(recorded_ppid=1, current_ppid=1) is True


def test_render_status_flags_only_queued_jobs_whose_client_is_gone():
    text = (
        "now=2000\n"
        "## q-orphan\nid=q-orphan\nstate=queued\nlock=1\npid=15399\nclient=1500\nqueued=1000\n"
        "wt=/a\ncmd=orphaned\nalive=1\nppid=1\n"
        "## q-live\nid=q-live\nstate=queued\nlock=1\npid=15589\nclient=1600\nqueued=1100\n"
        "wt=/b\ncmd=live\nalive=1\nppid=1600\n"
    )
    report = g.render_status(text)
    lines = report.splitlines()
    orphan_line = next(
        line for line in lines if "orphaned" not in line and "waiting 16" in line
    )
    assert "ORPHAN" in orphan_line and "/a" in orphan_line
    live_line = next(line for line in lines if "waiting 15" in line)
    assert "ORPHAN" not in live_line and "/b" in live_line


def test_render_status_running_jobs_are_never_marked_orphan():
    text = (
        "now=2000\n"
        "## run\nid=run\nstate=running\nlock=1\npid=42\nclient=1500\nstarted=1000\nwt=/a\ncmd=x\n"
        "alive=1\nppid=1\n"
    )
    assert "ORPHAN" not in g.render_status(text)


def test_client_gone_subcommand_exits_0_when_reparented_and_1_when_alive():
    assert g.main(["client-gone", "--recorded", "500", "--current", "1"]) == 0
    assert g.main(["client-gone", "--recorded", "500", "--current", "501"]) == 0
    assert g.main(["client-gone", "--recorded", "500", "--current", "500"]) == 1


def test_client_gone_subcommand_treats_unknown_pids_as_not_gone():
    assert g.main(["client-gone", "--recorded", "", "--current", "1"]) == 1
    assert g.main(["client-gone", "--recorded", "500", "--current", ""]) == 1


def test_running_orphan_exit_code_is_distinct_from_every_other_m3run_exit():
    others = {0, 2, 4, 5, g.STALL_EXIT, 75}
    assert g.CLIENT_GONE_EXIT not in others


def test_render_status_shows_the_head_each_job_tests():
    text = (
        "now=1000\n"
        "## run\nid=run\nstate=running\nlock=1\npid=42\nstarted=700\nwt=/a/wt\nsha=abc123def\ncmd=x\nalive=1\n"
        "## q\nid=q\nstate=queued\nlock=1\npid=50\nqueued=900\nwt=/b\nsha=fedcba987\ncmd=y\nalive=1\n"
    )
    report = g.render_status(text)
    assert "worktree: /a/wt  head abc123def" in report
    assert "worktree: /b  head fedcba987" in report


def test_exit_0_without_a_pytest_summary_is_nothing_ran():
    # `pytest ... | tail` style wrappers turn pytest's 4/5 into exit 0; only a passed count proves tests ran
    msg = g.nothing_ran_error(
        ["bash", "-c", "python -m pytest x.py | tail"],
        0,
        "ERROR: file or directory not found: x.py\n",
    )
    assert msg and "NOTHING RAN" in msg
    assert g.nothing_ran_error(PYTEST + ["a.py"], 0, "") is not None
    assert (
        g.nothing_ran_error(PYTEST + ["a.py"], 0, "21494 passed, 3 skipped in 200.1s\n")
        is None
    )
    assert (
        g.nothing_ran_error(
            PYTEST + ["--collect-only", "-q"], 0, "12 tests collected\n"
        )
        is None
    )


# ---- a pipe or a wrapper hides pytest's own exit status (R2-TRUST T9, R3-TOOLING T3-02) ----

PIPED = ["sh", "-c", "python -m pytest tests/unit | tail"]


def _by_position():
    """Ids without the case's text: a test named "3 failed" in the durations list reads as a failure to m3run itself."""
    n = itertools.count()
    return lambda _tail: f"case{next(n)}"


@pytest.mark.parametrize(
    "tail",
    [
        "=== 3 failed, 27100 passed in 201.30s (0:03:21) ===\n",
        "3 failed, 27100 passed, 4 xfailed in 201.30s\n",
        "27100 passed, 2 errors in 201.30s\n",
        "FAILED tests/unit/test_a.py::test_b - assert 1 == 2\n5 passed in 1.0s\n",
        "ERROR tests/unit/test_a.py::test_b\n5 passed in 1.0s\n",
        "5 passed in 3s\nSKIP BUDGET EXCEEDED: 400 > 369\n",
        "1 failed, 5 passed in 1s\n==== 7 passed in 2s ====\n",
    ],
    ids=_by_position(),
)
def test_failures_behind_a_zero_exit_are_not_a_pass(tail, tmp_path, capsys):
    msg = g.nothing_ran_error(PIPED, 0, tail)
    assert msg and "HIDDEN" in msg
    f = tmp_path / "tail"
    f.write_text(tail)
    rc = g.main(["nothing-ran", "--rc", "0", "--tail-file", str(f), "--", *PIPED])
    assert rc != 0 and "HIDDEN" in capsys.readouterr().err


@pytest.mark.parametrize(
    "tail",
    [
        "5 passed in 1s\n",
        "=== 5 passed, 1 xfailed, 2 xpassed, 3 skipped in 1.20s ===\n",
        "captured: job 7 failed twice, then retried\n5 passed in 1s\n",
        "0 failed, 5 passed in 1s\n",
    ],
    ids=_by_position(),
)
def test_a_real_pass_stays_a_pass(tail):
    assert g.nothing_ran_error(PIPED, 0, tail) is None


def test_a_nonzero_exit_is_reported_as_it_is():
    assert g.nothing_ran_error(PIPED, 1, "3 failed, 5 passed in 1s\n") is None


@pytest.mark.parametrize(
    "tail",
    [
        "ERROR: file or directory not found: missing\n\nno tests collected in 0.00s\n",
        "ERROR tests/unit/test_a.py - ImportError\n12 tests collected, 1 error in 2.10s\n",
        "",
        "tests/unit/test_a.py::test_b\n",
        "Interrupted: 1 error during collection\n",
    ],
    ids=_by_position(),
)
def test_a_wrapped_collect_only_needs_a_clean_collection_summary(tail):
    argv = ["sh", "-c", "pytest --collect-only tests/unit | cat"]
    assert g.nothing_ran_error(argv, 0, tail)


def test_a_clean_collect_only_passes_wrapped_or_not():
    argv = ["sh", "-c", "pytest --collect-only -q tests/unit | cat"]
    for tail in (
        "a::b\n\n12 tests collected in 0.10s\n",
        "=== 1 test collected in 0.10s ===\n",
        "3/12 tests collected (9 deselected) in 0.1s\n",
    ):
        assert g.nothing_ran_error(argv, 0, tail) is None, tail
    # -qq prints no summary: pytest's own exit status is trusted only when nothing stands between
    assert (
        g.nothing_ran_error(PYTEST + ["--collect-only", "-qq"], 0, "a.py: 3\n") is None
    )


def _verdict(tmp_path, argv, text):
    f = tmp_path / "tail"
    f.write_text(text)
    return g.main(["nothing-ran", "--rc", "0", "--tail-file", str(f), "--", *argv])


def test_a_script_that_runs_pytest_inside_cannot_hide_failures(tmp_path, capsys):
    """12-22, m3_l-batch.out: two pytest runs in one job, 8 and 14 failed, RESULT exit=0 (PASS)."""
    out = "14 failed, 22 passed, 4 skipped, 14 warnings in 14.78s\nPRE_RC=1\n"
    assert _verdict(tmp_path, ["bash", "run_tests.sh"], out) != 0
    assert "HIDDEN" in capsys.readouterr().err
    # a command that is no test run is not held to words in its output
    other = "ERROR retrying once\nFAILED jobs so far: 0\n"
    assert _verdict(tmp_path, ["bash", "sync.sh"], other) == 0


def test_a_failure_far_above_the_end_of_the_output_is_seen(tmp_path):
    out = (
        "8 failed, 40 passed in 247.56s\n" + "log line\n" * 5000 + "9 passed in 1.0s\n"
    )
    assert _verdict(tmp_path, PIPED, out) != 0
