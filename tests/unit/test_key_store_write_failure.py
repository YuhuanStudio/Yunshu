"""A key change that cannot be saved must not take effect: the live table, the counters and the file stay as they were."""

import pytest

from yunshu_gateway.security import key_store
from yunshu_gateway.security.principal import AuthFailureError


@pytest.fixture
def store(tmp_path):
    s = key_store.configure(tmp_path / "keys.json")
    yield s
    key_store._store = None


def _break_writes(monkeypatch, exc):
    def boom(*a, **kw):
        raise exc

    monkeypatch.setattr(key_store, "atomic_write_json", boom)


@pytest.mark.parametrize(
    "exc", [OSError(28, "No space left"), PermissionError(13, "no")]
)
@pytest.mark.parametrize("op", ["create", "update", "rotate", "delete"])
def test_failed_save_changes_nothing(store, monkeypatch, op, exc):
    rec, secret = store.create("only", ["infer"])
    store.admit(store.authenticate(secret))
    before_file = store.path.read_bytes()
    before = store.list_keys()
    _break_writes(monkeypatch, exc)
    with pytest.raises(OSError):
        if op == "create":
            store.create("second")
        elif op == "update":
            store.update(rec.id, {"enabled": False})
        elif op == "rotate":
            store.rotate(rec.id)
        else:
            store.delete(rec.id)
    assert store.has_keys()
    assert store.list_keys() == before
    assert store.authenticate(secret).key_id == rec.id
    with pytest.raises(AuthFailureError):
        store.authenticate("sk-not-a-key")
    assert store.path.read_bytes() == before_file


def test_a_key_made_by_another_process_works_at_once(tmp_path):
    """`yunshu keys create` and then the first request: refused for up to a second before."""
    server = key_store.KeyStore(tmp_path / "keys.json")
    server.create("first", ["infer"])
    assert server.has_keys()  # it has just looked at the file
    _rec, secret = key_store.KeyStore(tmp_path / "keys.json").create(
        "second", ["infer"]
    )
    assert server.authenticate(secret).name == "second"
