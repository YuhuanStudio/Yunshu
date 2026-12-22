"""The console's collector key has the admin scope, goes only to the engine of this state directory and is never
lent; what a browser or the agent gets cannot administer anything, and the console's own pages need no key."""

import pytest
from starlette.requests import Request

from yunshu_common import engine_record
from yunshu_common.keys import KeyFileReader
from yunshu_console import app as console
from yunshu_console import credentials
from yunshu_gateway.local_operator import local_console_route
from yunshu_gateway.security.key_store import KeyStore

URL = "http://127.0.0.1:8000"


@pytest.fixture
def keys(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(console, "_KEYS", None)
    path = tmp_path / "state" / "keys.json"
    return KeyStore(path), path


def _conn(path: str, method="GET", peer="127.0.0.1", headers=()):
    host = b"127.0.0.1:8100" if peer == "127.0.0.1" else b"192.0.2.2:8100"
    return Request(
        {
            "type": "http",
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": [(b"host", host), *headers],
            "client": (peer, 5000),
        }
    )


def test_the_collector_is_made_for_the_engine_of_this_state_directory_only(keys):
    store, path = keys
    _rec, infer = store.create("console", ["infer"])
    creds = credentials.Credentials(infer, None)
    before = path.read_bytes()
    assert creds.collector(URL) == infer  # no engine has recorded itself yet
    engine_record.write(8000)
    assert creds.collector("http://127.0.0.1:18990") == infer  # another port
    assert creds.collector("http://192.0.2.7:8000") == infer
    assert path.read_bytes() == before  # none of that wrote a key
    collector = creds.collector(URL)
    reader = KeyFileReader(path)
    assert collector != infer and reader.has_scope(collector, "admin")
    assert creds.collector(URL) == collector and creds.lent(URL) == infer
    token = path.with_name(credentials.COLLECTOR_FILE)
    assert token.stat().st_mode & 0o777 == 0o600


def test_a_revoked_collector_key_is_replaced_while_running(keys):
    store, path = keys
    _rec, infer = store.create("console", ["infer"])
    engine_record.write(8000)
    creds = credentials.Credentials(infer, None)
    first = creds.collector(URL)
    admin = KeyStore(path)
    admin.delete(
        next(k["id"] for k in admin.list_keys() if k["name"] == "console-collector")
    )
    creds._reader._next_check = 0.0
    second = creds.collector(URL)
    assert second != first and KeyFileReader(path).has_scope(second, "admin")


def test_an_admin_console_key_is_never_lent(keys):
    store, path = keys
    _rec, admin = store.create("console", ["admin"])
    engine_record.write(8000)
    creds = credentials.Credentials(admin, None)
    lent = creds.lent(URL)
    assert lent not in (admin, creds.collector(URL))
    assert not KeyFileReader(path).has_scope(lent, "admin")


def test_without_keys_or_with_a_static_token_nothing_changes(keys):
    assert credentials.Credentials("t", "t").collector(URL) == "t"
    assert credentials.Credentials(None, None).lent(URL) is None


def test_what_a_caller_without_a_key_may_reach_on_this_mac(keys):
    store, _path = keys
    store.create("a", ["infer"])
    assert console._lend_token(_conn("/v1/chat/completions", "POST"), "secret")
    for method, path in (
        ("GET", "/v1/yunshu/keys"),
        ("GET", "/debug/system"),
        ("DELETE", "/v1/requests/x"),
    ):
        assert not console._lend_token(_conn(path, method), "secret"), path
        assert local_console_route(_conn(path, method), ""), path
        assert not local_console_route(_conn(path, method, peer="192.0.2.9"), ""), path
    # model files and metrics ask for the caller's own key
    for method, path in (
        ("DELETE", "/api/delete"),
        ("POST", "/api/copy"),
        ("POST", "/api/pull"),
        ("GET", "/metrics"),
        ("POST", "/debug/memory-guard"),
    ):
        assert not local_console_route(_conn(path, method), ""), path
        if not path.startswith("/debug"):
            assert not console._lend_token(_conn(path, method), "secret"), path
