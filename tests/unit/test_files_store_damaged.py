"""A record overwritten with binary junk is skipped, not an error for the whole listing."""

from yunshu_gateway.files_store import FileStore


def test_a_binary_junk_record_does_not_break_listing_or_gc(tmp_path):
    store = FileStore(tmp_path, 1 << 20)
    good = store.put(b"hello", filename="a.txt", purpose="user_data")
    bad = store.put(b"world", filename="b.txt", purpose="user_data")
    store._meta(bad["id"]).write_bytes(b"\xff\xfe\x00junk")
    store._json_cache.clear()
    assert [f["id"] for f in store.list()] == [good["id"]]
    store.gc()
