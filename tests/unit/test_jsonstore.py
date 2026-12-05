"""The shared store helpers keep the on-disk format and the error contract of the four stores."""

from __future__ import annotations

import json
import re

import pytest

from yunshu_gateway import chat_store, conversations_store, evals_store, files_store
from yunshu_gateway.stores._jsonstore import (
    StoreError,
    atomic_write,
    atomic_write_json,
    check_metadata,
    new_id,
)

BAD = [
    ("x", "invalid_type"),
    ({str(i): "v" for i in range(17)}, "metadata_too_large"),
    ({"k": 1}, "invalid_type"),
    ({1: "v"}, "invalid_type"),
    ({"k" * 65: "v"}, "metadata_too_large"),
    ({"k": "v" * 513}, "metadata_too_large"),
]


@pytest.mark.parametrize(
    ("check", "error"),
    [
        (chat_store.check_metadata, chat_store.ChatStoreError),
        (conversations_store.check_metadata, conversations_store.ConversationError),
    ],
)
def test_each_store_raises_its_own_error_with_the_same_code(check, error):
    assert check(None) == {}
    assert check({"a": "b"}) == {"a": "b"}
    for value, code in BAD:
        with pytest.raises(error) as exc:
            check(value)
        assert (exc.value.status, exc.value.code, exc.value.param) == (
            400,
            code,
            "metadata",
        )


def test_store_errors_share_one_base():
    for cls in (
        chat_store.ChatStoreError,
        conversations_store.ConversationError,
        files_store.FileStoreError,
    ):
        assert issubclass(cls, StoreError)
    err = files_store.FileStoreError(404, "gone", "not_found")
    assert (err.status, err.message, err.code, err.param) == (
        404,
        "gone",
        "not_found",
        None,
    )
    with pytest.raises(StoreError):
        check_metadata([1])


def test_json_is_written_as_before_utf8_unescaped(tmp_path):
    rec = {"id": "x", "text": "雲舒 é", "n": [1, 2.5, None]}
    p = tmp_path / "r.json"
    atomic_write_json(p, rec)
    assert p.read_bytes() == json.dumps(rec, ensure_ascii=False).encode("utf-8")
    assert json.loads(p.read_text()) == rec
    assert list(tmp_path.iterdir()) == [p]  # no temp file left


def test_failed_write_keeps_the_old_record_and_leaves_no_temp(tmp_path):
    p = tmp_path / "r.json"
    atomic_write_json(p, {"v": 1})
    with pytest.raises(ValueError):
        atomic_write_json(p, {"v": float("nan")}, allow_nan=False)
    assert json.loads(p.read_text()) == {"v": 1}
    assert list(tmp_path.iterdir()) == [p]
    atomic_write(p, b"raw")
    assert p.read_bytes() == b"raw"


def test_id_formats_are_unchanged():
    assert re.fullmatch(r"conv_[0-9a-f]{24}", conversations_store.new_id())
    assert re.fullmatch(r"eval_[0-9a-f]{24}", evals_store.new_id("eval"))
    assert re.fullmatch(r"evalrun_[0-9a-f]{24}", new_id("evalrun"))


def test_eval_store_round_trips_a_record_written_by_the_old_format(tmp_path):
    store = evals_store.EvalStore(tmp_path)
    rid = evals_store.new_id("eval")
    old = {"id": rid, "object": "eval", "name": "n", "metadata": {}}
    # what the old code wrote
    (tmp_path / f"{rid}.json").write_text(json.dumps(old, ensure_ascii=False))
    assert store.get(rid) == old
    store.save({**old, "name": "雲"})
    assert store.get(rid)["name"] == "雲"


def test_private_write_is_0600_in_a_0700_directory_and_keeps_the_old_bytes(tmp_path):
    import os
    import stat

    payload = {"version": 1, "keys": [{"id": "k", "name": "雲"}]}
    p = tmp_path / "keys" / "api_keys.json"
    atomic_write_json(p, payload, private=True, ensure_ascii=True, indent=1)
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(p.parent).st_mode) == 0o700
    assert p.read_text() == json.dumps(payload, indent=1)  # what api_keys wrote before
    assert [x.name for x in p.parent.iterdir()] == ["api_keys.json"]


def test_key_store_and_resident_activity_use_the_private_writer(tmp_path):
    import os
    import stat

    from yunshu_gateway import resident_activity

    f = tmp_path / "activity.json"
    resident_activity.atomic_json(f, {"a": 1})
    assert json.loads(f.read_text()) == {"a": 1}
    assert stat.S_IMODE(os.stat(f).st_mode) == 0o600
