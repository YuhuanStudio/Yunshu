"""Where a reply is cut for the voice, and what of it the voice says."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.support.engine_outputs import engine_out
from tests.support.gateway_registry import registry
from yunshu_gateway.realtime import session as realtime
from yunshu_gateway.realtime.speech_stream import SentenceFeed, boundary, speakable


def pieces(text, step=1):
    async def run():
        feed = SentenceFeed()
        out = []

        async def take():
            async for piece in feed.pieces():
                out.append(piece)

        task = asyncio.create_task(take())
        for i in range(0, len(text), step):
            feed.push(text[i : i + step])
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        feed.close()
        await task
        return out

    return asyncio.run(run())


@pytest.mark.parametrize(
    "text, first",
    [
        ("It is Thursday. Bring the report.", "It is Thursday."),
        ("Pi is 3.14 today, fine. Next.", "Pi is 3.14 today, fine."),
        ("Ask Dr. Smith about it. Then go.", "Ask Dr. Smith about it."),
        ("今天是星期四。请带上报告。", "今天是星期四。"),
        ("今日は木曜日です。報告書を持ってきてください。", "今日は木曜日です。"),
        ("「わかりました。」次に行きます。", "「わかりました。」"),
        (
            "If you are travelling in April with a friend, pack a light rain jacket.",
            "If you are travelling in April with a friend,",
        ),
    ],
)
def test_the_first_piece(text, first):
    got = pieces(text)
    assert got[0] == first and "".join(got) == text


def test_short_openers_wait_and_nothing_is_cut_inside_a_block():
    assert boundary("Yes. ", True) == 0
    assert boundary("Here: ```\nx = 1. \ny = 2!\n", True) == 0
    assert boundary("<think>Let me see. Hmm, ", True) == 0
    text = "Run this code:\n```\nprint(1)\n```\nDone now."
    assert "".join(pieces(text)) == text


def test_what_is_not_spoken():
    assert speakable("<think>plan it. </think>Sure thing.") == "Sure thing."
    assert speakable("```py\nprint('x')\n```") == ""
    assert (
        speakable("## **Plan**\n- see [the page](http://a.b/c)\n")
        == "Plan\nsee the page"
    )
    assert (
        speakable("Go to https://example.com/x now, run `ls`.") == "Go to now, run ls."
    )
    assert speakable("|---|---|") == ""


def test_pieces_waiting_for_a_slow_voice_are_handed_over_together():
    async def run():
        feed = SentenceFeed()
        feed.push("The first sentence. The second one. The third one. ")
        feed.close()
        return [p async for p in feed.pieces()]

    assert asyncio.run(run()) == [
        "The first sentence.",
        " The second one. The third one. ",
    ]


class _Voice:
    sample_rate = 24000

    def __init__(self):
        self.said: list[str] = []
        self.first = asyncio.Event()

    async def synthesize(self, *a, **k):
        raise AssertionError("streaming engine")

    async def synthesize_stream(self, text, **kw):
        self.said.append(text)
        self.first.set()
        yield {"audio": b"\x00\x00" * 480, "is_final": False}
        yield {"audio": b"", "is_final": True}


class _Writer:
    """Writes a second sentence only once the voice has started on the first."""

    def __init__(self, voice, then):
        self.voice, self.then = voice, then

    async def generate_stream(self, **kw):
        for piece in ("The first sentence", " is here.", " And"):
            yield engine_out(
                new_text=piece, error=None, finished=False, finish_reason=None
            )
        await asyncio.wait_for(self.voice.first.wait(), 5)
        await self.then()
        yield engine_out(
            new_text=" the rest.", error=None, finished=False, finish_reason=None
        )
        yield engine_out(new_text="", error=None, finished=True, finish_reason="stop")


def _session(then):
    voice = _Voice()
    ws = MagicMock()
    ws.send_json = AsyncMock()
    reg = registry()
    entry = MagicMock(is_loaded=True, engine=voice)
    reg.model_manager = MagicMock(list_entries=lambda: [entry])
    session = realtime.RealtimeSession(ws, reg)
    session._build_messages = lambda **k: [{"role": "user", "content": "hi"}]
    session._resolve_engine = lambda: _Writer(voice, then)
    sent = lambda: [c[0][0]["type"] for c in ws.send_json.call_args_list]
    return session, voice, sent


def test_the_voice_starts_while_the_reply_is_still_written():
    async def run():
        async def nothing():
            pass

        session, voice, sent = _session(nothing)
        await session._generate_response("r", "i", ["audio"], {})
        return voice, sent()

    voice, kinds = asyncio.run(run())
    assert voice.said == ["The first sentence is here.", "And the rest."]
    order = [
        k
        for k in kinds
        if k.endswith(("audio.done", "transcript.done", "content_part.done"))
        or k in ("response.output_item.done", "response.done")
    ]
    assert order == [
        "response.audio.done",
        "response.audio_transcript.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.done",
    ]
    assert kinds.index("response.audio.delta") < kinds.index("response.audio.done")


def test_a_cancel_stops_the_text_and_the_voice():
    async def run():
        async def hang():
            await asyncio.sleep(60)

        session, voice, sent = _session(hang)
        task = asyncio.create_task(session._generate_response("r", "i", ["audio"], {}))
        session._active_response = task
        await asyncio.wait_for(voice.first.wait(), 5)
        task._response_id, task._item_id = "r", "i"
        session._active_modalities = ["audio"]
        await session._handle_response_cancel({})
        left = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        return voice, sent(), left

    voice, kinds, left = asyncio.run(run())
    assert voice.said == ["The first sentence is here."] and not left
    for kind in ("response.audio.done", "response.content_part.done", "response.done"):
        assert kinds.count(kind) == 1
    assert kinds[-1] == "response.done"
