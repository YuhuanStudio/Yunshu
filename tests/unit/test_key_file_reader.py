"""yunshu_common.keys.KeyFileReader: the console process decides key validity from the key file the gateway writes."""

import time

from yunshu_common.keys import KeyFileReader, read_key_file
from yunshu_gateway.security import key_store


def test_reader_agrees_with_the_store_on_valid_disabled_and_expired(
    tmp_path, monkeypatch
):
    path = tmp_path / "keys.json"
    store = key_store.KeyStore(path)
    ok, ok_secret = store.create("ok")
    off, off_secret = store.create("off")
    old, old_secret = store.create("old", expires=time.time() + 3600)
    store.update(off.id, {"enabled": False})
    reader = KeyFileReader(path)
    assert reader.has_keys()
    assert reader.is_valid(ok_secret)
    assert not reader.is_valid(off_secret)
    assert not reader.is_valid("ysk-not-a-key")
    assert reader.is_valid(old_secret)
    assert not reader.is_valid(old_secret, now=time.time() + 7200)


def test_reader_follows_a_changed_file_and_keeps_the_last_good_table_on_a_bad_edit(
    tmp_path, monkeypatch
):
    path = tmp_path / "keys.json"
    store = key_store.KeyStore(path)
    reader = KeyFileReader(path)
    assert not reader.has_keys()
    _rec, secret = store.create("late")
    reader._next_check = 0.0
    assert reader.is_valid(secret)
    path.write_text("{ not json")
    reader._next_check = 0.0
    assert reader.is_valid(secret)  # unreadable now: keep what it had
    assert read_key_file(path) is None
    path.unlink()
    assert read_key_file(path) is None  # keys were set up: gone is not "no keys"
    path.with_name("keys.configured").unlink()
    assert read_key_file(path) == {}
