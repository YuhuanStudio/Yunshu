"""A conversation turn costs O(1) store I/O: bytes written and files parsed do not grow with the item count."""

import json

import pytest

from yunshu_gateway import conversations_store as cs


def _msg(i):
    return {"type": "message", "role": "user", "content": "x" * 40}


def test_append_writes_only_the_new_lines(tmp_path, monkeypatch):
    sizes = {}
    for n in (50, 200, 800):  # n / 4n / 16n existing items
        store = cs.ConversationStore(tmp_path / str(n))
        conv = store.create([_msg(i) for i in range(20)], owner="o")
        for _ in range((n - 20) // 20):
            store.add_items(conv["id"], [_msg(0)] * 20)
        written = [0]
        real_w, real_wj = cs.atomic_write, cs.atomic_write_json
        monkeypatch.setattr(
            cs,
            "atomic_write",
            lambda p, d, **k: (
                written.__setitem__(0, written[0] + len(d)),
                real_w(p, d, **k),
            ),
        )
        monkeypatch.setattr(
            cs,
            "atomic_write_json",
            lambda p, r, **k: (
                written.__setitem__(0, written[0] + len(json.dumps(r))),
                real_wj(p, r, **k),
            ),
        )
        store.add_items(conv["id"], [_msg(0), _msg(1)])
        sizes[n] = written[0]
        monkeypatch.undo()
    assert sizes[800] <= sizes[50] * 1.5  # old: the whole record, ~16x larger


def test_access_check_reads_only_the_header(tmp_path):
    store = cs.ConversationStore(tmp_path)
    conv = store.create([_msg(i) for i in range(20)], owner="key:a")
    for _ in range(40):
        store.add_items(conv["id"], [_msg(0)] * 20)
    assert (tmp_path / f"{conv['id']}.json").stat().st_size < 400
    with pytest.raises(cs.ConversationNotFound):
        store.check_access(conv["id"], "key:b", False)
    store.check_access(conv["id"], "key:a", False)
    assert len(store.all_items(conv["id"])) == 820


def test_legacy_inline_record_still_reads_and_migrates(tmp_path):
    store = cs.ConversationStore(tmp_path)
    cid = cs.new_id()
    it = cs.normalize_item(_msg(0))
    (tmp_path / f"{cid}.json").write_text(
        json.dumps(
            {
                "id": cid,
                "object": "conversation",
                "created_at": 1,
                "metadata": {},
                "items": [it],
            }
        )
    )
    assert store.all_items(cid) == [it]
    store.add_items(cid, [_msg(1)])
    assert len(store.all_items(cid)) == 2 and "items" not in json.loads(
        (tmp_path / f"{cid}.json").read_text()
    )
    store.delete_item(cid, it["id"])
    assert len(store.all_items(cid)) == 1
    store.delete(cid)
    assert not any(tmp_path.iterdir())
