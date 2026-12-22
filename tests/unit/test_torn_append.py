"""A power loss mid-append leaves half a line. Later appends must not be glued to it, and reading
must not stop there: everything written afterwards stays readable."""

from __future__ import annotations

from yunshu_gateway import conversations_store as cs
from yunshu_gateway.files_store import FileStore


def _msg(t):
    return {"type": "message", "role": "user", "content": t}


def _texts(store, cid):
    return [i["content"][0]["text"] for i in store.all_items(cid)]


def test_conversation_items_after_a_torn_line_are_read(tmp_path):
    store = cs.ConversationStore(tmp_path)
    cid = store.create()["id"]
    store.add_items(cid, [_msg("one")])
    with open(store._items_path(cid), "ab") as fh:
        fh.write(b'{"id": "msg_torn", "ty')
    store.add_items(cid, [_msg("two")])
    store.add_items(cid, [_msg("three")])
    assert _texts(store, cid) == ["one", "two", "three"]


def test_a_bad_line_in_the_middle_hides_only_itself(tmp_path):
    store = cs.ConversationStore(tmp_path)
    cid = store.create()["id"]
    store.add_items(cid, [_msg("one")])
    with open(store._items_path(cid), "ab") as fh:
        fh.write(b"\x00\x00\x00\n")
    store.add_items(cid, [_msg("two")])
    assert _texts(store, cid) == ["one", "two"]


def test_batch_result_after_a_torn_line_is_read(tmp_path):
    store = FileStore(tmp_path, 1 << 20, 0)
    bid = "batch_" + "a" * 24
    store.save_batch({"id": bid})
    store.append_line(bid, "out", {"custom_id": "1"})
    with open(store.batch_file(bid, "out"), "ab") as fh:
        fh.write(b'{"custom_')
    store.append_line(bid, "out", {"custom_id": "2"})
    assert [x["custom_id"] for x in store.read_lines(bid, "out")] == ["1", "2"]


def test_a_whole_last_line_without_its_newline_is_kept(tmp_path):
    """A crash before the last byte: the line is read as written, so the next append keeps it."""
    store = FileStore(tmp_path, 1 << 20, 0)
    bid = "batch_" + "a" * 24
    store.save_batch({"id": bid})
    with open(store.batch_file(bid, "out"), "ab") as fh:
        fh.write(b'{"custom_id":"1"}')
    store.append_line(bid, "out", {"custom_id": "2"})
    assert [x["custom_id"] for x in store.read_lines(bid, "out")] == ["1", "2"]
