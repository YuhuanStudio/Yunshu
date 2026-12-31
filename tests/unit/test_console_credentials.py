"""The console's recorder needs no key on a keyed engine of this Mac and writes none; what a browser or the agent
gets cannot administer anything, and the console's own pages need no key."""

import pytest
from starlette.requests import Request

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


def _conn(path: str, method="GET", peer="127.0.0.1"):
    host = b"127.0.0.1:8100" if peer == "127.0.0.1" else b"192.0.2.2:8100"
    return Request(
        {
            "type": "http",
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": [(b"host", host)],
            "client": (peer, 5000),
        }
    )


@pytest.mark.parametrize("scope", ["infer", "admin"])
def test_the_recorder_sends_no_key_on_the_console_routes_and_writes_none(keys, scope):
    store, path = keys
    _rec, configured = store.create("console", [scope])
    creds = credentials.Credentials(configured, None)
    before = path.read_bytes()
    for route in ("/v1/yunshu/status", "/v1/yunshu/requests/recent"):
        assert creds.recorder(URL, route) is None, route
    # elsewhere the configured key, unless it is an admin key
    expected = configured if scope == "infer" else None
    assert creds.recorder(URL, "/v1/models") == expected
    assert path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == [
        "keys.configured",
        "keys.json",
        "keys.json.lock",
    ]


def test_an_admin_console_key_is_never_lent(keys):
    store, path = keys
    _rec, admin = store.create("console", ["admin"])
    creds = credentials.Credentials(admin, None)
    lent = creds.lent()
    reader = KeyFileReader(path)
    assert lent != admin and reader.has_scope(lent, "infer")
    assert not reader.has_scope(lent, "admin") and creds.lent() == lent


def test_a_browser_key_given_admin_scope_is_replaced_before_lending(keys):
    store, path = keys
    store.create("phone", ["infer"])
    creds = credentials.Credentials(None, None)
    original = creds.lent()
    browser = next(k for k in store.list_keys() if k["name"] == "console-browser")
    store.update(browser["id"], {"scopes": ["infer", "admin"]})
    creds = credentials.Credentials(None, None)  # also happens after a console restart
    lent = creds.lent()
    reader = KeyFileReader(path)
    assert lent != original
    assert reader.has_scope(lent, "infer") and not reader.has_scope(lent, "admin")


def test_the_console_goes_on_after_the_first_key_of_a_server_started_by_hand(keys):
    """Nothing configured, then `yunshu keys create phone`: every chat of the console was refused with 401."""
    store, path = keys
    creds = credentials.Credentials(None, None)
    assert creds.lent() is None  # open server: nothing to lend, and no key made
    assert not path.exists() or not KeyFileReader(path).has_keys()
    _rec, phone = store.create("phone", ["infer"])
    creds = credentials.Credentials(None, None)
    here, lan = (
        _conn("/v1/chat/completions"),
        _conn("/v1/chat/completions", peer="192.0.2.7"),
    )
    assert console._lend_token(here, creds.lent)
    lent = creds.lent()
    assert lent != phone and KeyFileReader(path).has_scope(lent, "infer")
    assert not KeyFileReader(path).has_scope(lent, "admin")
    assert not console._lend_token(lan, creds.lent)


def test_without_keys_or_with_a_static_token_nothing_changes(keys):
    assert credentials.Credentials("t", "t").recorder(URL, "/v1/yunshu/status") == "t"
    assert credentials.Credentials(None, None).lent() is None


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


def test_the_recorder_says_when_it_sees_only_a_part(tmp_path):
    from yunshu_console.poller import Poller

    events = []

    class Store:
        def add_event(self, t, kind, detail=None):
            events.append(kind)

    poller = Poller("http://127.0.0.1:1", Store())
    poller._note_view(1.0, {"pid": 42})
    assert not poller.limited and not events
    poller._note_view(2.0, {"pid": None})
    poller._note_view(3.0, {"pid": None})
    assert poller.limited and events == ["history_limited"]
    assert poller.state()["history_limited"] is True


def test_a_token_set_after_the_console_started_is_used(keys):
    """B-039: the tokens are looked up on every use, so setting one needs no console restart."""
    now: dict[str, str | None] = {"token": None}
    creds = credentials.Credentials(lambda: now["token"], lambda: now["token"])
    assert creds.recorder(URL, "/v1/yunshu/status") is None and creds.lent() is None
    now["token"] = "s3cret"
    assert creds.recorder(URL, "/v1/yunshu/status") == "s3cret"
    assert creds.lent() == "s3cret"
