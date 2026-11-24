"""refequiv worker: a captured window must not retain the buffers it bound (11-24: a streamed GLM-5.3 prefill bound every
expert read buffer, the interposer kept them all, the worker reached 194-224 GB and was killed)."""

from types import SimpleNamespace

from yunshu_verify.refequiv import worker


class _Fn:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def __call__(self, *a):
        self.log.append((self.name, a))
        return 0


def _fake_cdll(log, with_retain=True):
    ns = SimpleNamespace(
        metalrt_cap_dump=_Fn(log, "dump"),
        metalrt_cap_end=_Fn(log, "end"),
    )
    if with_retain:
        ns.metalrt_cap_retain = _Fn(log, "retain")
    return ns


def test_load_lib_turns_retention_off(monkeypatch):
    log = []
    monkeypatch.setenv("DYLD_INSERT_LIBRARIES", "/x/libmetalrt_trace6.dylib")
    monkeypatch.setattr(worker.ctypes, "CDLL", lambda path: _fake_cdll(log))
    worker.load_lib()
    assert ("retain", (0,)) in log


def test_an_interposer_without_the_export_still_loads(monkeypatch):
    log = []
    monkeypatch.setenv("DYLD_INSERT_LIBRARIES", "/x/libmetalrt_trace6.dylib")
    monkeypatch.setattr(worker.ctypes, "CDLL", lambda path: _fake_cdll(log, False))
    worker.load_lib()
    assert not log
