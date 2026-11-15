"""m3run's stall guard and status parser, with a fake queue and clock (no ssh, no helper, no real waiting)."""

import io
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
