"""Leases of jobs outside the server, against real processes that only sleep and hold plain memory."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace

import psutil
import pytest

from yunshu_engine.external_jobs import (
    ENDED,
    GRANTED,
    ExternalJobs,
    Host,
    Processes,
    Row,
)

MB = 1 << 20
GB = 1 << 30
IDLE = Host(room=lambda: 100 * GB, interactive=False)
CHAT = Host(room=lambda: 100 * GB, interactive=True, any_request=True)

SLEEP = "import time; print('up', flush=True); time.sleep(120)"
HOLD = (
    "import os, time; b = bytearray(os.urandom(1 << 20) * 64); print('up', flush=True); "
    "time.sleep(120)"
)
STUBBORN = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); " + SLEEP
PARENT = (
    "import subprocess, sys, time; "
    f"p = subprocess.Popen([sys.executable, '-c', {SLEEP!r}], start_new_session=%s); "
    "print(p.pid, flush=True); time.sleep(120)"
)


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def book(tmp_path, clock):
    return ExternalJobs(tmp_path / "leases.json", clock=clock)


@pytest.fixture
def start():
    started: list[subprocess.Popen] = []

    def run(code: str) -> tuple[subprocess.Popen, str]:
        p = subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        started.append(p)
        return p, p.stdout.readline().strip()  # type: ignore[union-attr]

    yield run
    for p in started:
        for child in psutil.Process(p.pid).children(recursive=True) if alive(p) else []:
            child.kill()
        if alive(p):
            os.killpg(p.pid, signal.SIGKILL)
        p.wait(10)


def alive(p: subprocess.Popen) -> bool:
    return p.poll() is None


def stopped(pid: int) -> bool:
    return psutil.Process(pid).status() == psutil.STATUS_STOPPED


def until(check, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def test_a_job_that_fits_is_granted_and_its_unused_grant_is_a_promise(book, start):
    p, _ = start(HOLD)
    lease = book.ask("capture", 200 * MB, p.pid, gpu=False)
    assert lease.state == "queued" and book.promised_bytes() == 0
    book.tick(IDLE)
    book.tick(IDLE)
    assert lease.state == GRANTED
    assert 64 * MB <= lease.used < 200 * MB
    assert book.promised_bytes() == 200 * MB - lease.used


def test_a_job_that_does_not_fit_waits_with_the_reason_and_blocks_nobody(book, start):
    (big, _), (small, _) = start(SLEEP), start(SLEEP)
    first = book.ask("big", 80 * GB, big.pid, gpu=False)
    second = book.ask("small", 1 * GB, small.pid, gpu=False)
    book.tick(Host(room=lambda: 10 * GB, interactive=False))
    assert first.state == "queued" and "needs 80.0 GiB, 10.0 GiB" in first.reason
    assert second.state == GRANTED


def test_two_grants_of_one_tick_do_not_share_the_same_room(book, start):
    leases = [
        book.ask(str(i), 6 * GB, start(SLEEP)[0].pid, gpu=False) for i in range(2)
    ]
    book.tick(Host(room=lambda: 10 * GB, interactive=False))
    assert [x.state for x in leases] == [GRANTED, "queued"]


def test_an_overrun_raises_the_grant_to_the_measurement(book, start):
    p, _ = start(HOLD)
    lease = book.ask("overrun", 1 * MB, p.pid, gpu=False)
    book.tick(IDLE)
    book.tick(IDLE)
    assert lease.grant >= 64 * MB and lease.peak >= 64 * MB
    assert lease.promise < 1 * MB
    assert lease.public()["peak_bytes"] == lease.peak


def test_a_job_that_takes_memory_is_looked_at_sooner(book, start):
    p, _ = start(SLEEP)
    lease = book.ask("loads", 1 * GB, p.pid, gpu=False)
    book.tick(IDLE)
    book.tick(IDLE)
    assert not book.growing()
    seen = book._look()
    now = {lease.id: replace(seen[lease.id], footprint=600 * MB)}
    book._look = lambda: now
    book.tick(IDLE)
    assert book.growing()
    book.tick(IDLE)  # as large as before
    assert not book.growing()


def test_chat_stops_a_gpu_job_and_its_grant_still_counts(book, start, clock):
    p, child = start(PARENT % True)  # the child leads a session of its own
    lease = book.ask("eval", 1 * GB, p.pid, gpu=True)
    book.tick(IDLE)
    book.tick(CHAT)
    until(lambda: stopped(p.pid) and stopped(int(child)))
    assert lease.stopped and lease.state == GRANTED
    assert lease.used + book.promised_bytes() == 1 * GB
    clock.now += 29
    book.tick(IDLE)
    assert lease.stopped
    clock.now += 1
    book.tick(IDLE)
    until(lambda: not stopped(p.pid) and not stopped(int(child)))
    assert not lease.stopped


def test_chat_does_not_stop_a_job_without_gpu(book, start):
    p, _ = start(SLEEP)
    lease = book.ask("convert", 1 * GB, p.pid, gpu=False)
    book.tick(IDLE)
    book.tick(CHAT)
    assert not lease.stopped and not stopped(p.pid)


def test_a_gpu_job_is_not_started_into_a_conversation(book, start, clock):
    p, _ = start(SLEEP)
    lease = book.ask("eval", 1 * GB, p.pid, gpu=True)
    book.tick(CHAT)
    clock.now += 10
    book.tick(IDLE)
    assert lease.state == "queued"
    clock.now += 20
    book.tick(IDLE)
    assert lease.state == GRANTED


def test_pages_in_swap_are_still_promised(tmp_path, clock, start):
    class HalfSwapped(Processes):
        def footprint(self, pid):
            return 4 * GB

        def swapped(self, pid):
            return 2 * GB

    book = ExternalJobs(None, processes=HalfSwapped(), clock=clock)
    lease = book.ask("replay", 4 * GB, start(SLEEP)[0].pid, gpu=False)
    book.tick(IDLE)
    book.tick(IDLE)
    assert lease.used == 2 * GB and book.promised_bytes() == 2 * GB
    assert lease.peak == 4 * GB


def test_revoke_takes_the_newest_and_ends_a_stopped_job_without_the_grace(
    book, start, clock
):
    (a, _), (b, _) = start(SLEEP), start(SLEEP)
    old = book.ask("old", 1 * GB, a.pid, gpu=True)
    book.tick(IDLE)
    new = book.ask("new", 1 * GB, b.pid, gpu=True)
    book.tick(IDLE)
    book.tick(CHAT)
    until(lambda: stopped(b.pid))
    assert book.revoke_newest("a conversation needs its memory") is new
    b.wait(5)  # SIGTERM reached it: the clock has not moved
    assert new.state == "revoking"
    book.tick(CHAT)
    assert (new.state, new.reason) == (ENDED, "revoked")
    assert alive(a) and old.state == GRANTED


def test_a_job_that_ignores_sigterm_is_killed_after_the_grace(book, start, clock):
    p, _ = start(STUBBORN)
    lease = book.ask("stubborn", 1 * GB, p.pid, gpu=False)
    book.tick(IDLE)
    book.revoke_newest("memory")
    clock.now += 9
    book.tick(CHAT)
    assert alive(p) and book.promised_bytes() == lease.promise > 0
    clock.now += 1
    book.tick(CHAT)
    p.wait(5)
    book.tick(CHAT)
    assert lease.state == ENDED and book.promised_bytes() == 0


def test_after_a_revoke_nothing_starts_until_the_user_was_away_a_minute(
    book, start, clock
):
    a, _ = start(SLEEP)
    book.ask("first", 1 * GB, a.pid, gpu=False)
    book.tick(IDLE)
    book.tick(CHAT)
    book.revoke_newest("memory")
    a.wait(5)
    again = book.ask("again", 1 * GB, start(SLEEP)[0].pid, gpu=False)
    clock.now += 59
    book.tick(IDLE)
    assert again.state == "queued"
    clock.now += 1
    book.tick(IDLE)
    assert again.state == GRANTED


def test_a_quiet_lease_needs_a_quiet_server_and_is_marked_when_a_request_comes(
    book, start, clock
):
    timing = book.ask("timing", 1 * GB, start(SLEEP)[0].pid, gpu=True, quiet=True)
    other = book.ask("other", 1 * GB, start(SLEEP)[0].pid, gpu=True)
    background = Host(room=lambda: 100 * GB, interactive=False, any_request=True)
    clock.now += 100
    book.tick(background)
    assert timing.state == "queued" and other.state == GRANTED
    book.release(other.id)
    clock.now += 60
    book.tick(IDLE)
    assert timing.state == GRANTED and timing.contended_at is None
    late = book.ask("late", 1 * GB, start(SLEEP)[0].pid, gpu=True)
    book.tick(IDLE)
    assert late.state == "queued" and "timing" in late.reason
    book.tick(background)
    assert timing.contended_at is not None


def test_a_dead_job_drops_its_lease(book, start):
    p, _ = start(SLEEP)
    lease = book.ask("short", 1 * GB, p.pid, gpu=False)
    book.tick(IDLE)
    p.kill()
    p.wait(5)
    book.tick(IDLE)
    assert (lease.state, lease.reason) == (ENDED, "exited")
    assert book.promised_bytes() == 0


@pytest.mark.parametrize("own_session", [True, False])
def test_a_child_that_outlives_its_client_is_still_counted_and_ended(
    book, start, own_session
):
    p, child = start(PARENT % own_session)
    lease = book.ask("server", 1 * GB, p.pid, gpu=False)
    book.tick(IDLE)
    p.kill()
    p.wait(5)
    book.tick(IDLE)
    assert lease.state == GRANTED and set(lease.members) == {int(child)}
    book.revoke_newest("memory")
    until(lambda: not psutil.pid_exists(int(child)))


def test_a_restarted_server_keeps_the_running_job_and_its_grant(
    tmp_path, start, clock, book
):
    p, _ = start(HOLD)
    lease = book.ask("night eval", 1 * GB, p.pid, gpu=True)
    book.tick(IDLE)
    book.tick(CHAT)
    until(lambda: stopped(p.pid))

    after = ExternalJobs(tmp_path / "leases.json", clock=clock)  # no close(): a crash
    assert 0 < after.promised_bytes() < 1 * GB  # measured before the first tick
    after.tick(IDLE)
    kept = after.get(lease.id)
    assert kept.state == GRANTED and kept.stopped and kept.used >= 64 * MB
    clock.now += 30
    after.tick(IDLE)
    until(lambda: not stopped(p.pid))


def test_a_reused_pid_is_never_signalled(tmp_path, start, clock, book):
    p, _ = start(SLEEP)
    book.ask("gone", 1 * GB, p.pid, gpu=True)
    book.tick(IDLE)
    path = tmp_path / "leases.json"
    started = Processes().started(p.pid)
    path.write_text(path.read_text().replace(str(started), str(started - 1)))
    after = ExternalJobs(path, clock=clock)
    after.revoke_newest("memory")
    after.tick(CHAT)
    clock.now += 60
    after.tick(CHAT)
    assert after.leases()[0].state == ENDED
    assert alive(p) and not stopped(p.pid)


def test_a_stopping_server_leaves_no_job_stopped(book, start):
    p, _ = start(SLEEP)
    book.ask("eval", 1 * GB, p.pid, gpu=True)
    book.tick(IDLE)
    book.tick(CHAT)
    until(lambda: stopped(p.pid))
    book.close()
    until(lambda: not stopped(p.pid))


def test_release_continues_a_stopped_job(book, start):
    p, _ = start(SLEEP)
    lease = book.ask("eval", 1 * GB, p.pid, gpu=True)
    book.tick(IDLE)
    book.tick(CHAT)
    until(lambda: stopped(p.pid))
    assert book.release(lease.id)
    until(lambda: not stopped(p.pid))
    assert lease.state == ENDED and not book.release(lease.id)


def test_processes_the_server_must_not_signal_are_refused(book, start):
    for pid in (0, 1, os.getpid(), os.getppid()):
        with pytest.raises(ValueError):
            book.ask("x", 1, pid, gpu=False)
    p, _ = start(SLEEP)
    book.ask("one", 1, p.pid, gpu=False)
    with pytest.raises(ValueError, match="already belongs"):
        book.ask("two", 1, p.pid, gpu=False)
    p.kill()
    p.wait(5)
    with pytest.raises(ValueError, match="not running"):
        book.ask("dead", 1, p.pid, gpu=False)


def test_a_group_shared_with_others_is_signalled_process_by_process(book, start):
    """A job started without its own group: the rest of that group is not the job's."""
    p, child = start(PARENT % False)
    other = int(child)
    lease = book.ask("the child only", 1 * GB, other, gpu=False)
    book.tick(IDLE)
    assert set(lease.members) == {other}
    book.revoke_newest("memory")
    until(lambda: psutil.Process(other).status() == psutil.STATUS_ZOMBIE)
    assert alive(p)


def test_an_unreadable_lease_file_starts_empty(tmp_path, clock):
    path = tmp_path / "leases.json"
    path.write_text("{")
    assert ExternalJobs(path, clock=clock).leases() == []


@pytest.mark.parametrize("change", ["added", "missing", "wrong type", "no row"])
def test_a_lease_file_of_another_version_never_stops_the_start(
    tmp_path, clock, start, book, change
):
    """One field more or less and the server did not come up (review H68 C1)."""
    held, _ = start(SLEEP)
    kept, _ = start(SLEEP)
    lease = book.ask("held", 1 * GB, held.pid, gpu=True)
    other = book.ask("kept", 1 * GB, kept.pid, gpu=False)
    book.tick(IDLE)
    book.tick(CHAT)
    until(lambda: stopped(held.pid))
    saved = json.loads(book.path.read_text())
    row = next(r for r in saved["leases"] if r["id"] == lease.id)
    if change == "added":
        row["colour"] = "red"
    elif change == "missing":
        del row["label"]
    elif change == "wrong type":
        row["grant"] = "much"
    else:
        saved["leases"][saved["leases"].index(row)] = 7
    book.path.write_text(json.dumps(saved))
    again = ExternalJobs(book.path, clock=clock)
    found = {x.id for x in again.leases()}
    assert found == ({lease.id, other.id} if change == "added" else {other.id})
    if change in ("missing", "wrong type"):  # nobody else would continue it
        until(lambda: not stopped(held.pid))
    os.kill(held.pid, signal.SIGCONT)


def test_readers_do_not_wait_for_a_look_at_the_processes(tmp_path, clock, start):
    """Every admission and the event loop stood still while ``ps`` ran (review H68 C2)."""

    class Slow(Processes):
        gate, looking = threading.Event(), threading.Event()

        def table(self):
            if threading.current_thread() is not threading.main_thread():
                self.looking.set()
                assert self.gate.wait(10)
            return super().table()

    jobs = ExternalJobs(tmp_path / "l.json", processes=Slow(), clock=clock)
    lease = jobs.ask("job", 1 * GB, start(SLEEP)[0].pid, gpu=False)
    assert jobs.active() and not jobs.holding()
    tick = threading.Thread(target=jobs.tick, args=(IDLE,))
    tick.start()
    assert jobs.processes.looking.wait(5)
    began = time.monotonic()
    jobs.promised_bytes(), jobs.holding(), jobs.active(), jobs.leases()
    jobs.release(lease.id)
    assert time.monotonic() - began < 1
    jobs.processes.gate.set()
    tick.join(10)
    assert lease.state == ENDED and not jobs.holding() and jobs.promised_bytes() == 0


def test_a_restarted_server_knows_what_its_jobs_use_before_the_first_tick(
    book, start, clock
):
    lease = book.ask("job", 1 * GB, start(HOLD)[0].pid, gpu=False)
    book.tick(IDLE)
    again = ExternalJobs(book.path, clock=clock)
    assert again.holding()
    assert abs(again.promised_bytes() - lease.promise) < 32 * MB
    assert again.promised_bytes() < 1 * GB - 60 * MB


def test_a_small_job_is_not_ended_for_memory_it_does_not_hold(book, start):
    (a, _), (b, _) = start(SLEEP), start(SLEEP)
    big = book.ask("big", 60 * GB, a.pid, gpu=False)
    book.tick(IDLE)
    book.ask("small", 1 * MB, b.pid, gpu=False)
    book.tick(IDLE)
    assert book.revoke_newest("memory") is big
    assert alive(b)


@pytest.mark.parametrize("first", ["parent", "child"])
def test_parent_and_child_do_not_get_two_leases(book, start, first):
    p, child = start(PARENT % True)
    pids = [p.pid, int(child)]
    one, two = pids if first == "parent" else reversed(pids)
    book.ask("one", 1, one, gpu=False)
    with pytest.raises(ValueError, match="already belongs"):
        book.ask("two", 1, two, gpu=False)


def test_the_clients_hold_and_a_request_do_not_undo_each_other(book, start, clock):
    p, _ = start(SLEEP)
    lease = book.ask("job", 1 * GB, p.pid, gpu=True)
    assert not book.hold(lease.id, True)  # not granted yet
    book.tick(IDLE)
    assert book.hold(lease.id, True)
    until(lambda: stopped(p.pid))
    book.tick(CHAT)
    clock.now += 100
    book.tick(IDLE)
    assert stopped(p.pid)  # the request is over, the client still holds it
    book.tick(CHAT)
    book.hold(lease.id, False)
    assert stopped(p.pid)  # the client is done, a request is served
    clock.now += 100
    book.tick(IDLE)
    until(lambda: not stopped(p.pid))


def test_a_measurement_may_run_over_a_held_job(book, start, clock):
    held = book.ask("low", 1 * GB, start(SLEEP)[0].pid, gpu=True)
    book.tick(IDLE)
    assert book.check(1, gpu=True, quiet=True, host=IDLE) == "waits for low"
    book.hold(held.id, True)
    assert book.check(1, gpu=True, quiet=True, host=IDLE) is None


def test_the_first_job_knows_when_the_last_request_was(book, start, clock):
    """Nothing was noted while there was no job: it started into the pause between two turns."""
    book.note(True, True)
    clock.now += 5
    assert "last moments" in book.check(1, gpu=True, quiet=False, host=IDLE)
    assert book.check(1, gpu=False, quiet=False, host=IDLE) is None
    clock.now += 30
    assert book.check(1, gpu=True, quiet=False, host=IDLE) is None
    assert "GiB" in book.check(200 * GB, gpu=True, quiet=False, host=IDLE)


def test_the_grant_continues_a_process_that_stopped_itself(book, start):
    p = subprocess.Popen(
        ["/bin/sh", "-c", "kill -STOP $$; echo ran"],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    until(lambda: stopped(p.pid))
    book.ask("job", 1 * GB, p.pid, gpu=False, waits=True)
    book.tick(Host(room=lambda: 0, interactive=False))
    assert stopped(p.pid)
    book.tick(IDLE)
    assert p.communicate(timeout=5)[0] == b"ran\n"


def test_the_room_is_read_after_the_look_at_the_processes(tmp_path, clock, start):
    """A request admitted while ``ps`` ran was not seen: 40 GiB were granted with 20 free (review H77 C3)."""
    free = [60 * GB]

    class Slow(Processes):
        def table(self):
            free[0] = 20 * GB  # the server admits a request of 40 GiB meanwhile
            return super().table()

    jobs = ExternalJobs(tmp_path / "l.json", processes=Slow(), clock=clock)
    lease = jobs.ask("job", 40 * GB, start(SLEEP)[0].pid, gpu=False)
    free[0] = 60 * GB
    jobs.tick(Host(room=lambda: free[0], interactive=False))
    assert lease.state == "queued" and "20.0 GiB" in lease.reason
    assert jobs.promised_bytes() == 0


class Mac:
    """100 GiB, 6 of them kept for macOS, and jobs that are only numbers; the room is counted as the ledger does it."""

    def __init__(self) -> None:
        self.size: dict[int, int] = {}
        self.other = 0  # what the user's programs hold
        self.promised_to_requests = 0
        self.sent: list[tuple[int, int]] = []

    # what ``Processes`` answers
    def table(self) -> dict[int, Row]:
        return {pid: Row(1, pid, os.getuid()) for pid in self.size}

    def started(self, pid: int) -> int | None:
        return 1 if pid in self.size else None

    def footprint(self, pid: int) -> int:
        return self.size.get(pid, 0)

    def swapped(self, pid: int) -> int:
        return 0

    def signal(self, pid: int, sig: int) -> None:
        self.sent.append((pid, sig))
        if sig == signal.SIGTERM:
            self.size.pop(pid, None)

    signal_group = signal

    def free(self) -> int:
        return 100 * GB - self.other - sum(self.size.values())

    def host(self, book) -> Host:
        return Host(
            room=lambda: max(
                0,
                self.free()
                - 6 * GB
                - self.promised_to_requests
                - sum(x.promise for x in book._active()),
            ),
            interactive=False,
            reserve_left=lambda: min(1.0, self.free() / (6 * GB)),
        )


@pytest.fixture
def mac(clock):
    m = Mac()
    m.book = ExternalJobs(None, processes=m, clock=clock)

    def job(label: str, declared: int, size: int):
        pid = 5000 + len(m.sent) + len(m.book.leases())
        m.size[pid] = 1 * MB
        lease = m.book.ask(label, declared, pid, gpu=False)
        m.look()
        assert lease.state == GRANTED, lease.reason
        m.size[pid] = size
        m.look()
        time.sleep(0.002)  # the next one is newer
        return lease, pid

    def look(times: int = 1, every: float = 2.0) -> None:
        for _ in range(times):
            m.book.tick(m.host(m.book))
            clock.now += every

    m.job, m.look = job, look
    return m


def test_a_job_over_its_declaration_goes_when_the_mac_runs_out(mac):
    """Nobody has asked for anything: before this rule nothing ended it, and macOS swapped."""
    greedy, pid = mac.job("greedy", 20 * GB, 20 * GB)
    honest, _ = mac.job("honest", 40 * GB, 40 * GB)
    mac.size[pid] = 33 * GB  # 27 are free, 7 of the 34 beside the reserve are gone
    mac.look(10)
    assert greedy.state == GRANTED
    mac.size[pid] = 56 * GB
    mac.look()
    assert greedy.state == "revoking" and honest.state == GRANTED
    assert "56.0 GiB, 20.0 declared" in greedy.reason
    mac.look(10)
    assert greedy.state == ENDED and greedy.revoked_for and honest.state == GRANTED


def test_no_job_goes_while_memory_is_free_whatever_is_promised(mac):
    """A room of nothing is only promises: a large grant, a request that has allocated nothing yet (review H120, R1)."""
    undeclared, _ = mac.job("tests, nothing declared", 0, 700 * MB)
    before, pid = mac.job("was over once", 20 * GB, 24 * GB)
    mac.size[pid] = 5 * GB
    over, _ = mac.job("over", 10 * GB, 13 * GB)
    mac.look()
    big, _ = mac.job("big", mac.host(mac.book).room() - 1 * MB, 1 * GB)
    mac.promised_to_requests = 30 * GB
    assert mac.host(mac.book).room() == 0 and mac.free() > 70 * GB
    mac.look(20)
    assert {x.state for x in (undeclared, before, over, big)} == {GRANTED}


def test_a_small_miss_of_the_declaration_is_no_reason_to_go_first(mac):
    small, _ = mac.job("0.7 GiB, nothing declared", 0, 700 * MB)
    near, _ = mac.job("10.9 of 10", 10 * GB, int(10.9 * GB))
    assert small.excess == near.excess == 0
    over, _ = mac.job("5 GiB, nothing declared", 0, 5 * GB)
    assert over.excess == 1 * GB


def test_a_shortage_that_lasts_ends_one_job_after_the_other(mac):
    """A program of the user took the memory; no job is at fault. Each gets its time (review H120, R2)."""
    leases = [mac.job(str(i), 6 * GB, 5 * GB)[0] for i in range(4)]
    mac.other = 78 * GB  # 2 GiB are free
    mac.look(3)
    mac.other = 60 * GB  # it was over
    mac.look()
    mac.other = 78 * GB
    mac.look(5)  # 0 to 8 s
    assert [x.state for x in leases] == [GRANTED] * 4
    mac.look()
    assert [x.state == GRANTED for x in leases] == [True, True, True, False]
    mac.other = 83 * GB  # it takes what the job gave back
    mac.look(5)
    assert [x.state == GRANTED for x in leases] == [True, True, True, False]
    mac.look(1)
    assert [x.state == GRANTED for x in leases] == [True, True, False, False]


def test_the_list_of_processes_starts_no_program(monkeypatch, start):
    """``ps`` forked the server, with all it has mapped: 20 ms on the first token of every chat beside a job (12-25)."""
    p, child = start(PARENT % True)

    def refused(*a, **k):
        raise AssertionError("a program was started")

    monkeypatch.setattr("subprocess.Popen", refused)
    table = Processes().table()
    me = table[os.getpid()]
    assert (me.ppid, me.pgid, me.uid) == (os.getppid(), os.getpgrp(), os.getuid())
    assert table[int(child)].ppid == p.pid
    assert table[int(child)].pgid == int(child)  # it leads a session of its own
    assert len(table) > 20 and 1 in table
