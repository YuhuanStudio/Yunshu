"""Container create / list / gc do not walk every live container's files on each call."""

import pytest

from yunshu_gateway.sandbox import containers as cont
from yunshu_gateway.sandbox import files as cfiles


@pytest.fixture
def walks(monkeypatch):
    calls = []
    real = cont._dir_size

    def counting(path):
        calls.append(path)
        return real(path)

    monkeypatch.setattr(cont, "_dir_size", counting)
    return calls


def mk(tmp_path):
    m = cont.ContainerManager(tmp_path / "root", ttl_s=10_000)
    m.rescan_s = 10**9  # no background walk inside the test
    return m


@pytest.mark.parametrize("n", [10, 40, 160])
def test_create_and_list_walk_no_tree(tmp_path, walks, n):
    m = mk(tmp_path)
    for _ in range(n):
        c = m.create()
        cfiles.write_file(c, "a.bin", b"x" * 100)
    walks.clear()
    for _ in range(5):
        m.create()
        m.list()
    assert walks == []  # old: every live container's tree, 10 times


def test_file_api_writes_move_the_counter(tmp_path, walks):
    m = mk(tmp_path)
    cont._mgr = m
    try:
        c = m.create()
        cfiles.write_file(c, "a.bin", b"x" * 1000)
        cfiles.write_file(c, "a.bin", b"x" * 400)  # overwrite: delta, not sum
        assert m._sizes[c.id] == 400
        cfiles.delete_file(c, "a.bin")
        assert m._sizes[c.id] == 0
    finally:
        cont._mgr = None


def test_direct_writes_are_caught_before_a_delete_decision(tmp_path):
    m = mk(tmp_path)
    a, b = m.create(), m.create()
    m.max_total_bytes = 6000
    m.gc()
    (a.work / "big").write_bytes(b"x" * 5000)  # a running process, behind the file APIs
    (b.work / "big").write_bytes(b"x" * 5000)
    assert m.gc() == 0  # counters are behind: bounded-rate rescan has not run
    m.note_delta(
        a.id, 5000
    )  # a file API write on a reaches the counter -> still under with b stale
    m.note_delta(
        b.id, 5000
    )  # ... both known: over the cap -> fresh walk confirms -> delete the oldest
    assert m.gc() == 1
    assert [x.id for x in m.list()] == [b.id] or [x.id for x in m.list()] == [a.id]


def test_rescan_corrects_the_counters(tmp_path):
    m = mk(tmp_path)
    c = m.create()
    (c.work / "f").write_bytes(b"x" * 300)
    assert m._sizes[c.id] == 0
    m.rescan()
    assert m._sizes[c.id] == 300
