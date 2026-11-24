"""apc_media_hit_equals_cold: an image prompt's restored prefix equals a cold prefill, logprob for logprob (MODV2 gap prefill_stride_rule@image)."""

from __future__ import annotations

import pytest

from yunshu_verify.executors import _wire as w
from yunshu_verify.executors import identity
from yunshu_verify.executors.identity import Fail
from yunshu_verify.spec import Cell


def _cell(**p):
    return Cell(
        id="c",
        covers=(),
        level="L1",
        kind="identity",
        params={"mode": "apc_media", **p},
    )


class Engine:
    """A fake VLM: it stores the (image, text) prefix of every request; a stored prefix is a hit; ``differ`` makes a hit answer differently from cold."""

    def __init__(self, claims=True, differ=False, hits=True):
        self.stored, self.claims, self.differ, self.hits, self.sent = (
            set(),
            claims,
            differ,
            hits,
            [],
        )

    def chat(self, ctx, body):
        content = body["messages"][0]["content"]
        kind = content[0]["type"]
        assert kind in ("image_url", "video_url")
        url = content[0][kind]["url"]
        assert url.startswith(
            "data:image/png;base64,"
            if kind == "image_url"
            else "data:video/mp4;base64,"
        )
        self.sent.append(content)
        key = (url, content[-1]["text"].split("\n")[0])
        hit = key in self.stored and self.hits
        self.stored.add(key)
        diff = hit and self.differ
        return w.Gen(
            tokens=["b" if diff else "a"],
            content="x",
            logprobs=[-0.3 if diff else -0.1],
            usage={"prompt_tokens_details": {"cached_tokens": 3000 if hit else 0}},
        )

    def clear(self, ctx, tries=5):
        self.stored.clear()
        return True


def run(monkeypatch, eng, **cell):
    monkeypatch.setattr(identity.w, "chat", eng.chat)
    monkeypatch.setattr(identity, "clear_all_tiers", eng.clear)
    monkeypatch.setattr(
        identity.w,
        "card",
        lambda ctx: {"yunshu": {"prefix_cache": {"supported": eng.claims}}},
    )
    monkeypatch.setattr(identity.w, "thinking_off", lambda c: {})

    class Ctx:
        vars = {"nonce": "n1"}

    return identity._apc_media(_cell(**cell), Ctx())


def test_a_restored_image_prefix_that_equals_cold_passes_and_the_image_is_sent_every_time(
    monkeypatch,
):
    eng = Engine()
    out = run(monkeypatch, eng)
    assert (
        out.status == "PASS"
        and out.evidence["cached_tokens"] == {"repeat": 3000, "partial": 3000}
        and out.evidence["media"] == "image"
    )
    assert len(eng.sent) == 4 and len({c[0]["image_url"]["url"] for c in eng.sent}) == 1


def test_a_video_prompt_sends_the_same_clip_every_time_and_names_the_media(monkeypatch):
    eng = Engine()
    out = run(monkeypatch, eng, media="video")
    assert out.status == "PASS" and out.evidence["media"] == "video"
    assert len(eng.sent) == 4 and len({c[0]["video_url"]["url"] for c in eng.sent}) == 1


def test_the_frames_fallback_cell_sends_an_image_beside_the_clip(monkeypatch):
    eng = Engine()
    out = run(monkeypatch, eng, media="video_frames")
    assert out.status == "PASS" and out.evidence["media"] == "video_frames"
    assert [p["type"] for p in eng.sent[0]] == ["image_url", "video_url", "text"]


def test_a_hit_that_differs_from_cold_fails_with_the_position(monkeypatch):
    with pytest.raises(
        Fail, match=r"image repeat vs cold: tokens differ at position 0"
    ):
        run(monkeypatch, Engine(differ=True))


def test_a_card_that_claims_a_prefix_cache_which_never_hits_fails(monkeypatch):
    with pytest.raises(Fail, match="the image prefix never hit"):
        run(monkeypatch, Engine(hits=False))


def test_a_model_without_a_prefix_cache_is_inconclusive_never_a_vacuous_pass(
    monkeypatch,
):
    out = run(monkeypatch, Engine(claims=False, hits=False))
    assert out.status == "INCONCLUSIVE" and "claims no prefix cache" in out.reasons[0]


def test_the_session_image_is_new_for_every_nonce():
    assert identity.media_png("a") != identity.media_png("b")


def test_video_media_is_accepted_and_an_unknown_media_refused():
    identity.validate(_cell(media="video"))
    identity.validate(_cell())
    with pytest.raises(ValueError, match="media"):
        identity.validate(_cell(media="audio"))


def test_the_session_clip_is_new_for_every_nonce_and_is_an_mp4():
    a, b = identity.media_mp4("a"), identity.media_mp4("b")
    assert a != b and a.startswith("data:video/mp4;base64,")
