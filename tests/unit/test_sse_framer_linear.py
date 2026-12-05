"""SSEFramer.feed must be linear in the bytes fed (a whole stream in one feed used to cost O(frames * bytes))."""

import random

from yunshu_engine.sse_frames import SSEFramer


def _old_frames(data: bytes):
    buf, out = data, []
    while True:
        norm = buf.replace(b"\r\n", b"\n")
        if b"\n\n" not in norm:
            return out, norm
        raw, buf = norm.split(b"\n\n", 1)
        out.append(raw + b"\n\n")


def test_one_big_feed_copies_each_byte_once():
    data = b"".join(b'event: x\ndata: {"i": %d}\n\n' % i for i in range(8000))
    f = SSEFramer()
    frames = f.feed(data)
    assert len(frames) == 8000
    # the old per-frame buffer copy was ~ frames * bytes / 2
    assert f.copies <= len(data)
    assert f.pending() == b""


def test_matches_reference_under_random_chunking_and_crlf():
    rnd = random.Random(7)
    for _ in range(200):
        parts = [
            rnd.choice([b"data: a", b"\r\n", b"\n", b"\n\n", b"\r\n\r\n", b": c", b"x"])
            for _ in range(40)
        ]
        data = b"".join(parts)
        want, tail = _old_frames(data)
        f = SSEFramer()
        got, i = [], 0
        while i < len(data):
            n = rnd.randint(1, 9)
            got += [fr.raw for fr in f.feed(data[i : i + n])]
            i += n
        assert got == want
        assert f.pending() == tail


def test_one_frame_split_over_many_chunks_scans_each_byte_once():
    body = b"data: " + b"x" * (64 * 1024) + b"\n\n"
    for chunk in (64, 16, 4):  # n / 4n / 16n chunks of the same frame
        f = SSEFramer()
        frames = []
        for i in range(0, len(body), chunk):
            frames += f.feed(body[i : i + chunk])
        assert len(frames) == 1
        n = len(body) // chunk
        # one pass plus a one-byte seam per chunk, not chunks * frame size
        assert f.scanned <= len(body) + n + 1
