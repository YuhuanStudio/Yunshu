"""`yunshu service install` on a keyed engine leaves the console a working, private credential."""

from __future__ import annotations

import stat

from yunshu_cli import service
from yunshu_common.keys import KeyFileReader, console_token_path, read_console_token
from yunshu_gateway.security.key_store import KeyStore


def _home(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    (tmp_path / ".yunshu").mkdir()
    return tmp_path / ".yunshu" / "keys.json"


def test_no_keys_means_no_console_credential(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    assert service.ensure_console_token() is None
    assert read_console_token() is None


def test_keyed_engine_gets_a_private_infer_credential_for_the_console(
    tmp_path, monkeypatch
):
    keys = _home(tmp_path, monkeypatch)
    KeyStore(keys).create("user", scopes=["infer"])
    dest = service.ensure_console_token()
    assert dest == console_token_path(keys)
    assert stat.S_IMODE(dest.stat().st_mode) == 0o600
    secret = read_console_token(keys)
    assert KeyFileReader(keys).has_scope(secret, "infer")
    assert not KeyFileReader(keys).has_scope(secret, "admin")
    # a second install keeps the working credential; a dead one is replaced
    assert service.ensure_console_token() is None
    assert read_console_token(keys) == secret
    dest.write_text("ysk-stale")
    assert service.ensure_console_token() == dest
    assert KeyFileReader(keys).has_scope(read_console_token(keys), "infer")


def test_the_secret_is_never_in_the_plist(tmp_path, monkeypatch):
    keys = _home(tmp_path, monkeypatch)
    KeyStore(keys).create("user")
    service.ensure_console_token()
    secret = read_console_token(keys)
    plist = service.build_plist(service.console_args("127.0.0.1", 8000, 8100, None))
    assert secret not in repr(plist)


def test_console_reads_the_credential_when_no_token_is_configured(
    tmp_path, monkeypatch
):
    keys = _home(tmp_path, monkeypatch)
    KeyStore(keys).create("user")
    service.ensure_console_token()
    from yunshu_console import app as console_app

    seen = {}
    monkeypatch.setattr(
        console_app, "Poller", lambda *a, **kw: seen.update(kw) or object()
    )
    monkeypatch.setattr(console_app, "open_store", lambda: None)
    from yunshu_common import engine_record

    engine_record.write(8000)
    monkeypatch.setattr(console_app, "create_app", lambda *a, **kw: None)
    console_app.build_from_settings("http://127.0.0.1:8000")
    # the recorder reads with an admin key of its own, not the one a browser is lent
    collector = seen["token"]("http://127.0.0.1:8000")
    assert collector != read_console_token(keys)
    assert KeyFileReader(keys).has_scope(collector, "admin")
