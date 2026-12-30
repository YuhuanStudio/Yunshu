"""MiniCPM-o's native speaker behind the single served turn path."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import mlx.core as mx

from ...omni_speaker import WAIT_FOR_TEXT
from ...round_driver.contracts import CommittedSpeechTap
from ...spoken_text import Clauses
from .voice_assets import VoiceAssets

# The release's words around the recording whose voice is to be spoken with, and how to talk.
_MANNER = {
    "zh": (
        "模仿音频样本的音色并生成新的内容。",
        "你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。",
    ),
    "en": (
        "Clone the voice in the provided audio prompt.",
        "Please assist users while maintaining this voice style. Please answer the user's questions seriously and in a"
        " high quality. Please chat with the user in a highly human-like and oral style.",
    ),
}


# a spoken turn names its media ``audio``; the prompt builder every chat request goes through reads the request's words
_REQUEST_WORD = {"audio": "input_audio", "image": "image_url", "video": "video_url"}


def _in_request_words(conversation: list[dict]) -> list[dict]:
    return [
        {
            **m,
            "content": [
                {**p, "type": _REQUEST_WORD.get(p.get("type"), p.get("type"))}
                for p in m["content"]
            ],
        }
        if isinstance(m.get("content"), list)
        else m
        for m in conversation
    ]


class NativeSpeaker:
    sample_rate = 24000
    allow_draft = True

    def __init__(self, model, processor, runner, checkpoint, prepare=None):
        if not checkpoint:
            raise ValueError("Native speech needs the served checkpoint's local path")
        self.checkpoint = Path(checkpoint)
        self.assets = VoiceAssets.read(self.checkpoint)
        self.processor, self.prepare_served = processor, prepare
        self._head = self._flow = self._vocoder = None
        self._prompts: dict[str, Any] = {}

    def voices(self):
        return sorted(self.assets.voices)

    def _in_voice(self, conversation, voice):
        """The conversation with the recording it is to be answered in at its head, in the release's words. Without it
        the model thinks as in a written chat: of eighteen sentences said from such thoughts six were misread, of the
        same with it none (12-31). A client's own system text follows it."""
        name = (voice or "").lower()
        if name not in self.assets.references:
            return conversation
        opening, manner = _MANNER["zh" if name.startswith("zh") else "en"]
        own = [m for m in conversation[:1] if m.get("role") == "system"]
        after = [{"type": "text", "text": manner}]
        for message in own:
            content = message.get("content")
            parts = (
                [{"type": "text", "text": content}]
                if isinstance(content, str)
                else list(content or ())
            )
            after += [{"type": "text", "text": "\n"}, *parts]
        head = {
            "role": "system",
            "content": [
                {"type": "text", "text": opening},
                {"type": "audio", "audio": str(self.assets.references[name])},
                *after,
            ],
        }
        return [head, *conversation[len(own) :]]

    def prepare(self, conversation, with_tap=True, voice=None):
        if self.prepare_served is None:
            raise ValueError(
                "Native speech needs the served engine's prompt preparation"
            )
        if with_tap:
            conversation = self._in_voice(conversation, voice)
        images, audio, videos = [], [], []
        for message in conversation:
            for part in (
                message.get("content", ())
                if isinstance(message.get("content"), list)
                else ()
            ):
                kind = part.get("type")
                if kind == "image":
                    images.append(part["image"])
                elif kind == "audio":
                    audio.append(part["audio"])
                elif kind == "video":
                    from ...video_input import load_video_file

                    videos.append(load_video_file(self.processor, part["video"]))
        ids, kwargs, salt = self.prepare_served(
            _in_request_words(conversation),
            images,
            audio,
            False,
            {"use_tts_template": True},
            videos=videos or None,
        )
        tap = CommittedSpeechTap() if with_tap else None
        return mx.array([ids], mx.int32), ids, kwargs, tap, salt

    def _load(self):
        if self._head is not None:
            return
        import json

        from mlx_audio.codec.models.stepaudio2.flow import CausalMaskedDiffWithXvec

        from .causal_hift import CausalHiFT
        from .speech import SpeechHead

        config = json.loads((self.checkpoint / "config.json").read_text())
        head = SpeechHead.load(self.checkpoint, config["tts_config"])
        flow, vocoder = CausalMaskedDiffWithXvec(), CausalHiFT()
        flow.load_weights(str(self.assets.flow))
        vocoder.load_weights(str(self.assets.vocoder))
        for part in (head, flow, vocoder):
            part.eval()  # batch norm and dropout as at inference
        mx.eval(flow.parameters(), vocoder.parameters())
        self._head, self._flow, self._vocoder = head, flow, vocoder

    def turn(self, prepared, voice, *, limit, temperature, chunk_size):
        self._load()
        name = voice.lower()
        if name not in self.assets.voices:
            raise ValueError(f"Unknown reference voice: {voice}")
        if name not in self._prompts:
            self._prompts[name] = mx.load(str(self.assets.voices[name]))
        from .voice_stream import VoiceStream

        decoder = VoiceStream(self._flow, self._vocoder, self._prompts[name])
        # the served engine may hand over the tokenizer itself
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        turn = NativeTurn(tokenizer, self._head, decoder, limit)
        prepared[3].feed = turn.feed
        turn.tap = prepared[3]
        return turn


class NativeTurn:
    """Each piece gets its original hidden rows and goes on from what was said; each sound piece advances this turn's decoder."""

    def __init__(self, tokenizer, head, decoder, limit):
        self.tokenizer, self.head, self.decoder = tokenizer, head, decoder
        self.clauses = Clauses(tokenizer)
        self.hidden: list[Any] = []
        self.ready: deque = deque()
        self.codes = None
        self.said = None  # what the voice said so far: every piece goes on from it
        self.waiting: list[int] = []
        self.limit = limit
        self.finished = self.spoke = False
        self.tap = None
        self.special = set(getattr(tokenizer, "all_special_ids", ()) or ())

    def feed(self, token, hidden=None):
        if hidden is None or token in self.special:
            return
        self.clauses.feed(token)
        self.hidden.append(hidden)
        while clause := self.clauses.take():
            self.ready.append(clause)

    def finish(self, generated):
        while clause := self.clauses.take(final=True):
            self.ready.append(clause)
        self.finished = True

    def audio(self):
        if self.codes is None and self.ready:
            from mlx_vlm.models.minicpmo.tts import TTSSamplingParams

            from .speech import sound_budget
            from .spoken import respell

            clause = self.ready.popleft()
            ids, places = respell(self.tokenizer, clause.ids)
            if self.said is None or not self.head.room(self.said, len(ids)):
                self.said = self.head.reply()  # a very long reply: a new breath
            hidden = (
                mx.stack([self.hidden[clause.places[p]] for p in places])
                if ids
                else None
            )
            self.codes = self.head.tokens(
                self.head.condition(mx.array(ids), hidden, last=clause.last),
                TTSSamplingParams(),  # the release's own; the turn's temperature is Qwen3-Omni's
                limit=min(self.limit, sound_budget(len(ids))),
                state=self.said,
            )
        if self.codes is not None:
            try:
                self.waiting.append(next(self.codes))
                self.spoke = True
            except StopIteration:
                self.codes = None
                return None
            if len(self.waiting) >= 25:
                tokens, self.waiting = self.waiting, []
                return self.decoder(tokens)
            return None
        if not self.finished:
            return WAIT_FOR_TEXT
        if self.spoke:
            self.spoke = False
            tokens, self.waiting = self.waiting, []
            return self.decoder(tokens, final=True)
        raise StopIteration

    def close(self):
        if self.codes is not None:
            self.codes.close()
        if self.tap is not None:
            self.tap.feed = None
            self.tap.clear()
        self.ready.clear()
        self.hidden.clear()
        self.waiting.clear()
