"""A transcript arrives in several ``.delta`` events as it is decoded, then ``.completed`` with the whole text."""

from __future__ import annotations

import asyncio

from yunshu_engine.stt_steps import TextPieces, tee_text
from yunshu_gateway.realtime.session import RealtimeSession, _asr_call


def _session():
    s = RealtimeSession.__new__(RealtimeSession)
    s._key_id = None
    sent: list[dict] = []

    async def send(event):
        sent.append(event)

    s.send_event = send
    return s, sent


def _run(transcribe, announce=None):
    s, sent = _session()

    async def go():
        return await s._transcribe_with_deltas(
            "item_1", _asr_call(transcribe, "x.wav", {}), 2.0, first=announce
        )

    return asyncio.run(go()), sent


def test_pieces_go_out_as_decoded_and_the_rest_at_the_end():
    order = []

    async def transcribe(path, on_text=None):
        for piece in (" Hello", " there"):
            on_text(piece)
            await asyncio.sleep(0.01)
        order.append("done")
        return {"text": "Hello there, friend."}

    async def announce():
        order.append("item")

    text, sent = _run(transcribe, announce)
    deltas = [e["delta"] for e in sent if e["type"].endswith(".delta")]
    assert text == "Hello there, friend." and "".join(deltas) == text
    assert deltas[:2] == ["Hello", " there"] and order == ["item", "done"]
    done = sent[-1]
    assert done["type"].endswith(".completed") and done["transcript"] == text
    assert done["usage"] == {"type": "duration", "seconds": 2.0}


def test_a_transcriber_without_pieces_sends_one_delta():
    async def transcribe(path):
        return "all at once"

    text, sent = _run(transcribe)
    assert [e.get("delta") for e in sent[:-1]] == ["all at once"]


def test_an_empty_transcript_sends_nothing_and_announces_nothing():
    async def transcribe(path, on_text=None):
        return {"text": ""}

    async def announce():
        raise AssertionError("no item for silence")

    assert _run(transcribe, announce)[1] == []


def test_pieces_hold_back_half_a_character():
    vocab = {1: "a", 2: "\ufffd", 3: "é"}

    def decode(tokens):
        # tokens 2 then 3 are the two bytes of one character
        s = "".join(vocab[t] for t in tokens)
        return s.replace("\ufffdé", "é")

    pieces = TextPieces(decode)
    got = [pieces.new([1]), pieces.new([1, 2]), pieces.new([1, 2, 3])]
    assert got == ["a", "", "é"]


def test_tee_hands_text_on_and_keeps_the_pauses():
    def steps():
        yield
        yield "a"
        yield "b"
        yield
        return 7

    said: list[str] = []
    gen = tee_text(steps(), said.append)
    pauses = 0
    while True:
        try:
            next(gen)
            pauses += 1
        except StopIteration as stop:
            assert stop.value == 7
            break
    assert pauses == 2 and said == ["a", "b"]
