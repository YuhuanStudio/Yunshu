"""MS-019: the slice loop is a path-agnostic host (``slice_host.SliceHost``) that BatchRunner (the AR runner) builds on.

mlx-free: the host is driven by a toy subclass and a fake executor; BatchRunner's side is pinned from its source.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from yunshu_engine import slice_host
from yunshu_engine.slice_host import SliceHost

ENGINE = pathlib.Path(slice_host.__file__).parent


class _Exec:
    """Runs submitted slices only when told to (the MLX thread's queue)."""

    def __init__(self, fail: bool = False):
        self.queue: list = []
        self.fail = fail

    def submit(self, fn):
        if self.fail:
            raise RuntimeError("executor is gone")
        self.queue.append(fn)

    def run_all(self):
        while self.queue:
            self.queue.pop(0)()


class _Toy(SliceHost):
    """A non-AR host: a list of work items, one consumed per slice."""

    def __init__(self, executor, work=()):
        super().__init__(executor)
        self.work = list(work)
        self.failed: BaseException | None = None
        self.drained_calls = 0
        self.crash = False

    def submit(self, item):
        with self._lock:
            self.work.append(item)
            if not self._claim_slice_locked():
                return
        self._schedule()

    def _has_work(self):
        return bool(self.work)

    def _fail_all(self, exc):
        with self._lock:
            self.work.clear()
            self._driving = False
        self.failed = exc

    def _drive_slice_body(self, resubmit):
        if self.crash:
            raise RuntimeError("slice body escaped")
        if self.work:
            self.work.pop(0)
        self._after_slice(resubmit)

    def _drained(self):
        self.drained_calls += 1


@pytest.fixture(autouse=True)
def _no_wired(monkeypatch):
    monkeypatch.setattr(SliceHost, "_hold_wired_limit", lambda self: None)


def test_one_slice_is_queued_at_a_time_and_each_slice_resubmits_until_drained():
    ex = _Exec()
    host = _Toy(ex)
    host.submit("a")
    host.submit("b")
    # the second submit joined the queued slice
    assert len(ex.queue) == 1 and host.busy()
    ex.run_all()  # slice 1 takes "a" and re-queues, slice 2 takes "b" and drains
    assert host.work == [] and host.drained_calls == 1
    assert not host.busy() and host._driving is False
    assert host.busy_meter is not None


def test_no_executor_leaves_driving_to_the_caller():
    host = _Toy(None)
    host.submit("a")
    assert host._driving is False and host.work == ["a"]
    host._drive_slice(resubmit=False)  # inline slice: no re-queue, no drained
    assert host.work == [] and host.drained_calls == 0


def test_a_crash_outside_the_body_fails_every_consumer_instead_of_dying_silently():
    ex = _Exec()
    host = _Toy(ex)
    host.submit("a")
    host.crash = True
    ex.run_all()  # does not raise on the executor thread (resubmit=True)
    assert (
        isinstance(host.failed, RuntimeError)
        and host._driving is False
        and not host.busy()
    )
    host.crash = True
    with pytest.raises(RuntimeError):
        host._drive_slice(resubmit=False)


def test_a_failing_executor_fails_the_queued_work():
    host = _Toy(_Exec(fail=True))
    host.submit("a")
    assert (
        isinstance(host.failed, RuntimeError)
        and host.work == []
        and host._driving is False
    )


def test_the_host_names_its_three_hooks():
    with pytest.raises(NotImplementedError):
        SliceHost(None)._has_work()
    with pytest.raises(NotImplementedError):
        SliceHost(None)._fail_all(RuntimeError())
    with pytest.raises(NotImplementedError):
        SliceHost(None)._drive_slice_body(True)


def _class(path: str, name: str) -> ast.ClassDef:
    tree = ast.parse((ENGINE / path).read_text())
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def test_batch_runner_is_a_host_subclass_and_does_not_redefine_the_loop():
    cls = _class("batch_runner.py", "BatchRunner")
    assert [ast.unparse(b) for b in cls.bases] == ["SliceHost"]
    own = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    loop = {
        "_schedule",
        "busy",
        "_drive_slice",
        "_after_slice",
        "_hold_wired_limit",
        "_drained",
        "_claim_slice_locked",
    }
    assert not own & loop, f"the slice loop lives in slice_host: {sorted(own & loop)}"
    assert {"_has_work", "_fail_all", "_drive_slice_body"} <= own


def test_the_host_imports_no_ar_concern():
    tree = ast.parse((ENGINE / "slice_host.py").read_text())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            mods.add(n.module or "")
            mods.update(a.name for a in n.names)
    banned = (
        "apc",
        "round_driver",
        "batch_runner",
        "token_prefix",
        "media",
        "sampling",
        "constraint",
    )
    assert not [m for m in mods if any(b in m for b in banned)], sorted(mods)
