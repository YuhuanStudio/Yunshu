"""A key file that cannot be read, or vanished after keys were set up, must not read as "no keys"; this Mac's own
console can still recover, and a machine that never had keys stays open."""

import pytest
from fastapi.testclient import TestClient

from tests.support.api_keys_support import H, make_app
from yunshu_common.keys import KeyFileReader
from yunshu_gateway.security import key_store


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    yield
    key_store._store = None


def _restart(path):
    return key_store.configure(path)


def _local():
    return TestClient(
        make_app(), client=("127.0.0.1", 50000), base_url="http://127.0.0.1:8000"
    )


def _remote():
    return TestClient(
        make_app(), client=("192.168.1.9", 50000), base_url="http://192.168.1.2:8000"
    )


def _damage(path, how):
    if how == "garbage":
        path.write_text("{ not json")
    elif how == "empty":
        path.write_bytes(b"")
    elif how == "shape":
        path.write_text("[]")
    elif how == "unreadable":
        path.unlink()
        path.mkdir()  # reading it raises an OSError other than "not found"
    else:
        path.unlink()


@pytest.fixture
def path(tmp_path):
    return tmp_path / "keys.json"


@pytest.mark.parametrize("how", ["garbage", "empty", "shape", "unreadable", "missing"])
def test_damaged_store_refuses_after_restart(path, how):
    _rec, secret = key_store.configure(path).create("a", ["admin"])
    _damage(path, how)
    store = _restart(path)
    assert store.has_keys()  # auth stays on
    for c in (_local(), _remote()):
        assert c.post("/v1/chat/completions").status_code == 401
        r = c.post("/v1/chat/completions", headers=H(secret))
        assert r.status_code == 401
        assert "key file" in r.text
        assert str(path.parent) not in r.text  # no local paths to callers
    assert _remote().get("/v1/yunshu/keys").status_code == 401
    assert _remote().get("/v1/yunshu/keys", headers=H(secret)).status_code == 401
    reader = KeyFileReader(path)
    assert reader.has_keys() and not reader.has_scope(secret, "admin")


@pytest.mark.parametrize("how", ["garbage", "missing"])
def test_this_mac_recovers(path, how):
    key_store.configure(path).create("a", ["admin"])
    _damage(path, how)
    _restart(path)
    c = _local()
    listed = c.get("/v1/yunshu/keys")
    assert listed.status_code == 200
    assert listed.json()["problem"]["reason"] in ("unreadable", "missing")
    # the console may still send its old, now unverifiable, credential
    assert c.get("/v1/yunshu/keys", headers=H("ysk-old")).status_code == 200
    new = c.post("/v1/yunshu/keys", json={"name": "b", "scopes": ["admin"]})
    assert new.status_code == 201
    assert _local().get("/v1/yunshu/keys").json()["problem"] is None
    assert (
        _remote().get("/v1/yunshu/keys", headers=H(new.json()["secret"])).status_code
        == 200
    )
    if how == "garbage":
        kept = list(path.parent.glob("keys.json.unreadable-*"))
        assert [p.read_text() for p in kept] == ["{ not json"]


def test_never_configured_stays_open(path):
    _restart(path)
    assert _local().post("/v1/chat/completions").status_code == 200
    assert _remote().post("/v1/chat/completions").status_code == 200
    assert not KeyFileReader(path).has_keys()


def test_deleting_every_key_turns_auth_off_on_purpose(path):
    store = key_store.configure(path)
    rec, _ = store.create("a")
    store.delete(rec.id)
    assert not _restart(path).has_keys()
    path.unlink()
    assert not _restart(path).has_keys()


def test_upgrade_keeps_working_and_records_that_keys_exist(path):
    _rec, secret = key_store.configure(path).create("a", ["admin"])
    path.with_name("keys.configured").unlink()  # a key file from an older version
    store = _restart(path)
    assert store.authenticate(secret)
    assert path.with_name("keys.configured").exists()


def test_running_engine_keeps_its_keys_when_the_file_vanishes(path):
    store = key_store.configure(path)
    _rec, secret = store.create("a")
    path.unlink()
    store._next_check = 0.0
    assert store.authenticate(secret)


def test_repaired_permissions_are_noticed(path):
    _rec, secret = key_store.configure(path).create("a")
    good = path.read_bytes()
    path.write_text("x")
    store = _restart(path)
    path.write_bytes(good)
    store._next_check = 0.0
    assert store.authenticate(secret)


def test_console_service_does_not_overwrite_a_damaged_store(path, monkeypatch):
    from yunshu_cli.service import ensure_console_token

    key_store.configure(path).create("a")
    path.write_text("{ not json")
    monkeypatch.setattr("yunshu_common.keys.default_path", lambda: path)
    assert ensure_console_token() is None
    assert path.read_text() == "{ not json"
