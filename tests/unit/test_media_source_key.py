"""The processor's settings are part of every image key."""

from __future__ import annotations

from yunshu_engine.media_keys import image_key_ids


def test_the_processor_settings_and_the_content_are_in_the_key():
    ids, media = [1, 9, 9, 2], {9}

    def key(digest, processor):
        return image_key_ids(ids, media, [digest], None, 1, processor)

    base = key(b"a" * 32, b"cfg")
    assert base == key(b"a" * 32, b"cfg")
    assert base != key(b"a" * 32, b"cfg2")
    assert base != key(b"b" * 32, b"cfg")
