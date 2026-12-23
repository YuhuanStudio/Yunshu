"""Stop strings across every kind of split, multi-byte characters included (B-272)."""

from __future__ import annotations

import random

from yunshu_engine.text_utils import StopHoldbackBuffer

PARTS = ["a", "b", "STOP", "ST", "停", "止", "停止", "é", "\U0001f600", "\n", " "]
STOPS = ["STOP", "停止", "\U0001f600\n", "b a"]


def test_the_reply_is_the_text_before_the_first_stop_at_any_split():
    rng = random.Random(272)
    for _ in range(3000):
        text = "".join(rng.choice(PARTS) for _ in range(rng.randint(0, 14)))
        stops = rng.sample(STOPS, rng.randint(1, len(STOPS)))
        hold = StopHoldbackBuffer(stops)
        out, i = "", 0
        while i < len(text) and not hold.contains_stop():
            n = rng.randint(1, 3)  # a detokenizer hands out whole characters
            out += hold.feed(text[i : i + n])
            i += n
        out += hold.flush()
        hits = [text.find(s) for s in stops if s in text]
        want = text[: min(hits)] if hits else text
        assert out == want, (text, stops, out)
        assert hold.stop_hit == bool(hits), (text, stops)
