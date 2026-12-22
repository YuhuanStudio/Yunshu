"""A damaged history database is set aside and recording starts again; other failures leave the file alone."""

import sqlite3

import pytest

from yunshu_console import app as console_app


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_CONSOLE_HISTORY", "1")
    return tmp_path / "console-history.sqlite"


@pytest.mark.parametrize(
    "junk", [b"not a database at all " * 200, b"SQLite format 3\x00" + b"\xff" * 4000]
)
def test_a_damaged_history_is_set_aside(db, junk):
    db.write_bytes(junk)
    store = console_app.open_store(db)
    assert store is not None
    store.close()
    aside = list(db.parent.glob("console-history.sqlite.damaged-*"))
    assert [p.read_bytes() for p in aside] == [junk]


def test_a_busy_or_unwritable_history_is_not_moved(db, monkeypatch):
    def locked(*a, **kw):
        raise sqlite3.OperationalError("database is locked")

    db.write_bytes(b"")
    monkeypatch.setattr(console_app, "HistoryStore", locked)
    assert console_app.open_store(db) is None
    assert [p.name for p in db.parent.iterdir()] == [db.name]
