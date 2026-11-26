"""The code executor keeps one lock per container only while the container exists."""

from yunshu_gateway.sandbox import containers, executor
from yunshu_gateway.sandbox.containers import ContainerManager


def test_locks_do_not_outlive_their_containers(tmp_path, monkeypatch):
    mgr = ContainerManager(tmp_path / "sbx", ttl_s=600)
    monkeypatch.setattr(executor, "_executor", None)
    monkeypatch.setattr(containers, "_delete_hooks", [])
    ex = executor.get_executor()
    for n in (20, 80, 320):  # n / 4n / 16n containers over the process lifetime
        ids = [mgr.create().id for _ in range(n)]
        for cid in ids:
            ex._lock(cid)
        assert len(ex._locks) >= n
        for cid in ids:
            mgr.delete(cid)
        assert len(ex._locks) == 0  # old: one lock per container ever used
