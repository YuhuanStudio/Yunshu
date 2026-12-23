"""Where a reply is cut for the voice, and what of it the voice says."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.support.engine_outputs import engine_out
from tests.support.gateway_registry import registry
from yunshu_engine.active_tracking import ActiveRequestMixin
from yunshu_gateway.realtime import session as realtime
from yunshu_gateway.realtime.speech_stream import SentenceFeed, heard, speakable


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


def released(text, **kw):
    """What the feed lets go of while the reply is still open."""
    feed = SentenceFeed(**kw)
    for c in text:
        feed.push(c)
    out = []
    while not feed._ready.empty():
        out.append(feed._ready.get_nowait())
    return out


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
    for text in ("Yes. ", "Here:\n```\nx = 1. \ny = 2!\n", "<think>Let me see. Hmm, "):
        assert released(text) == []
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


@pytest.mark.parametrize(
    "text",
    [
        "```python\n" + "x = 1.  # go. \n" * 7000,
        "<think>" + "Hmm. Or not! " * 8000,
        "word " * 20000,
        "字" * 100_000,
        "[" + "a. " * 30000,
    ],
)
def test_a_long_reply_is_scanned_once(text):
    assert len(text) >= 80_000
    start = time.perf_counter()
    released(text)
    assert time.perf_counter() - start < 1.0


@pytest.mark.parametrize(
    "text",
    [
        "See Fig. 3 for the whole plan here. ",
        "We meet at 5 p.m. in the main hall. ",
        "Wir sehen uns am 3. Oktober in Bonn. ",
        "Is that really what you wanted?! ",
        "Read [the guide. All of it](u) first please. ",
        "See https://example.com/a?b=1!c now. ",
    ],
)
def test_a_sentence_stays_whole(text):
    assert released(text + "Next") == [text.rstrip()]


def test_marks_that_are_not_markdown_and_chinese_without_punctuation():
    text = "Use the ~~~ sign here. And then more. "
    assert speakable(released(text + "X")[1]) == "And then more."
    assert speakable("2 * 3 * 4 is *not* small \U0001f600") == "2 * 3 * 4 is not small"
    assert len(released("今天天气很好" * 30)) >= 3


def test_thinking_the_template_opened_is_not_released():
    thought = "Let me see what they want. Fine. </think>Here you are. "
    assert released(thought + "X", thinking=True) == [thought.rstrip()]
    assert speakable(thought) == "Here you are."


def test_heard_until_counts_only_what_was_said():
    code = "```\n" + "print(1)\n" * 60 + "```\n"
    spoken = [
        ["Run this now. ", 1000, True],
        [code, 0, True],
        ["Then tell me. ", 1000, True],
    ]
    assert heard(spoken, 900).startswith("Run this")
    assert "print" not in heard(spoken, 1000)
    got = heard(spoken, 1500)
    assert got.startswith("Run this now. ```") and got.endswith(("Then te", "Then tel"))
    assert heard(spoken, 5000).endswith("Then tell me.")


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
    assert kinds.count("response.audio_transcript.done") == 1
    assert kinds[-1] == "response.done"


class _Cloning(_Voice):
    """A model without voices of its own: what each synthesis was given as reference."""

    has_named_voices = False

    def __init__(self):
        super().__init__()
        self.refs: list[str | None] = []

    def clone_blocker(self, kind):
        return None

    async def synthesize_stream(self, text, ref_audio=None, ref_text=None, **kw):
        self.refs.append(ref_text)
        self.said.append(text)
        yield {"audio": b"\x00\x00" * 12000, "is_final": False}  # half a second


def test_one_speaker_even_when_the_first_sentence_is_short():
    async def run():
        session, voice, _ = _session(None)
        voice = _Cloning()
        session.registry.model_manager.list_entries()[0].engine = voice
        feed = SentenceFeed()

        async def speak():
            await session._synthesize_audio_response(feed, "r", "i")

        task = asyncio.create_task(speak())
        for text in ("Sure thing. ", "The museum opens at nine. ", "Bring a coat. "):
            feed.push(text)
            await asyncio.sleep(0.05)
        feed.close()
        await task
        session._session_voice().close()
        return voice

    voice = asyncio.run(run())
    assert voice.refs[0] is None and len(voice.refs) > 2
    assert all(ref and ref.startswith("Sure thing.") for ref in voice.refs[1:])


@pytest.mark.parametrize("why", [RuntimeError("broken"), MemoryError()])
def test_a_writer_that_fails_ends_the_voice_first(why):
    async def run():
        async def fail():
            raise why

        session, _, sent = _session(fail)
        await session._generate_response("r", "i", ["audio"], {})
        return sent()

    kinds = asyncio.run(run())
    assert kinds[-1] == "response.done"
    for kind in ("response.audio.done", "response.audio_transcript.done"):
        assert kinds.count(kind) == 1


def test_a_voice_model_counts_as_in_use_between_two_sentences():
    class Held(ActiveRequestMixin, _Voice):
        def __init__(self):
            _Voice.__init__(self)

    async def run():
        session, _, _ = _session(None)
        voice = Held()
        session.registry.model_manager.list_entries()[0].engine = voice
        feed = SentenceFeed()
        task = asyncio.create_task(session._synthesize_audio_response(feed, "r", "i"))
        feed.push("The first sentence. Then ")
        await asyncio.wait_for(voice.first.wait(), 5)
        await asyncio.sleep(0.05)
        between = voice.has_active_requests()
        feed.close()
        await task
        return between, voice.has_active_requests()

    assert asyncio.run(run()) == (True, False)


def test_each_sentence_is_read_in_the_language_of_the_reply_so_far():
    class Reader(_Voice):
        def __init__(self):
            super().__init__()
            self.codes = []

        def text_language(self, text, voice, language, context=""):
            return f"after {len(context)}"

        async def synthesize_stream(self, text, lang_code=None, **kw):
            self.codes.append(lang_code)
            async for chunk in super().synthesize_stream(text):
                yield chunk

    async def run():
        session, _, _ = _session(None)
        voice = Reader()
        session.registry.model_manager.list_entries()[0].engine = voice
        feed = SentenceFeed()
        feed.push("The first sentence. And the second. ")
        feed.close()
        await session._synthesize_audio_response(feed, "r", "i")
        return voice.codes

    assert asyncio.run(run()) == ["after 0", "after 19"]


def test_a_short_first_reference_is_lengthened_by_the_next_reply():
    async def run():
        session, _, _ = _session(None)
        voice = _Cloning()
        session.registry.model_manager.list_entries()[0].engine = voice
        kept = session._session_voice()
        lengths = []
        for i, text in enumerate(
            ["Yes it is.", "The museum opens at nine. " * 2, "Bye now then."]
        ):
            feed = SentenceFeed()
            feed.push(text)
            feed.close()
            await session._synthesize_audio_response(feed, f"r{i}", f"i{i}")
            lengths.append((kept.seconds, kept.text))
        kept.close()
        return lengths

    one, two, three = asyncio.run(run())
    assert one == (0.5, "Yes it is.")
    assert two[0] >= one[0] and three[0] >= two[0]


def test_a_voice_that_cannot_be_given_a_speaker_says_the_reply_in_one_go():
    class Sampled(_Cloning):
        def clone_blocker(self, kind):
            return "cannot clone"

    async def run():
        session, _, _ = _session(None)
        voice = Sampled()
        session.registry.model_manager.list_entries()[0].engine = voice
        feed = SentenceFeed()
        feed.push("The first sentence. And the second one. ")
        feed.close()
        await session._synthesize_audio_response(feed, "r", "i")
        return voice.said

    assert asyncio.run(run()) == ["The first sentence. And the second one."]
