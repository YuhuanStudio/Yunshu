"""The console's collector key has the admin scope and is never lent; what a browser or the agent gets cannot
administer anything, and the console's own pages on this Mac need no key."""

import pytest
from starlette.requests import Request

from yunshu_common.keys import KeyFileReader
from yunshu_console import app as console
from yunshu_console import credentials
from yunshu_gateway.local_operator import local_console_route
from yunshu_gateway.security.key_store import KeyStore


@pytest.fixture
def keys(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    path = tmp_path / "keys.json"
    monkeypatch.setattr("yunshu_common.keys.default_path", lambda: path)
    monkeypatch.setattr(credentials, "default_path", lambda: path)
    monkeypatch.setattr(console, "_KEYS", None)
    return KeyStore(path), path


def _conn(path: str, peer="127.0.0.1", headers=()):
    host = b"127.0.0.1:8100" if peer == "127.0.0.1" else b"192.0.2.2:8100"
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": path,
            "query_string": b"",
            "headers": [(b"host", host), *headers],
            "client": (peer, 5000),
        }
    )


def test_an_existing_infer_console_key_keeps_working_and_a_collector_is_made(keys):
    store, path = keys
    _rec, old = store.create("console", ["infer"])
    lent, collector = credentials.resolve(old, None)
    reader = KeyFileReader(path)
    assert lent == old and reader.has_scope(collector, "admin") and collector != old
    assert (
        oct(path.with_name(credentials.COLLECTOR_FILE).stat().st_mode & 0o777)
        == "0o600"
    )
    assert credentials.resolve(old, None) == (lent, collector)  # made once


def test_an_admin_console_key_is_no_longer_lent(keys):
    store, path = keys
    _rec, admin = store.create("console", ["admin"])
    lent, collector = credentials.resolve(admin, None)
    reader = KeyFileReader(path)
    assert lent not in (admin, collector) and reader.has_scope(lent, "infer")
    assert not reader.has_scope(lent, "admin")


def test_without_keys_or_with_a_static_token_nothing_changes(keys):
    assert credentials.resolve("t", "t") == ("t", "t")
    assert credentials.resolve(None, None) == (None, None)


def test_nothing_is_lent_on_the_console_pages_or_to_anyone_else(keys):
    store, _path = keys
    store.create("a", ["infer"])
    assert console._lend_token(_conn("/v1/chat/completions"), "secret")
    for path in ("/v1/yunshu/keys", "/debug/system", "/metrics", "/v1/requests/x"):
        assert not console._lend_token(_conn(path), "secret"), path
        assert local_console_route(_conn(path), ""), path
        assert not local_console_route(_conn(path, peer="192.0.2.9"), ""), path
    assert not console._lend_token(_conn("/v1/chat/completions", "192.0.2.9"), "s")
