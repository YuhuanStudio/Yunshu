"""Omni video input: the content builder carries a video part and the route accepts and resolves a video reference."""

import asyncio
import base64

from yunshu_engine.omni_engine import _build_content
from yunshu_gateway.routers import omni


def test_the_content_builder_orders_audio_image_video_then_text():
    c = _build_content("hi", "i.png", "a.wav", "v.mp4")
    assert [p["type"] for p in c] == ["audio", "image", "video", "text"]
    assert c[2] == {"type": "video", "video": "v.mp4"}
    assert [p["type"] for p in _build_content("hi", None, None)] == ["text"]


def test_the_route_model_takes_a_video_and_writes_a_data_uri_as_mp4():
    req = omni.OmniSpeechRequest(text="x", video_path="clip.mp4")
    assert req.video_path == "clip.mp4"
    tmp: list[str] = []
    uri = (
        "data:video/mp4;base64,"
        + base64.b64encode(b"\x00\x00\x00\x18ftypmp42").decode()
    )
    path = asyncio.run(omni._resolve_media(uri, "video", tmp))
    try:
        assert path is not None and path.endswith(".mp4") and tmp == [path]
    finally:
        omni._cleanup_media(tmp)
    assert omni._media_ext("", "video") == ".mp4"


def test_a_video_path_is_read_into_frames_before_the_processor(monkeypatch):
    import mlx_vlm.utils as vu
    import numpy as np

    from yunshu_engine import omni_engine

    frames = np.zeros((4, 3, 16, 16), dtype=np.uint8)
    monkeypatch.setattr(vu, "load_video", lambda path, **kw: (frames, object()))
    conv = [{"role": "user", "content": _build_content("t", None, None, "v.mp4")}]
    out = omni_engine._load_videos(conv)
    video = next(p for p in out[0]["content"] if p["type"] == "video")
    assert video["video"] is frames
    # the caller's conversation is untouched
    assert conv[0]["content"][0]["video"] == "v.mp4"
    assert (
        omni_engine._load_videos([{"role": "user", "content": "plain"}])[0]["content"]
        == "plain"
    )


def test_the_speech_route_carries_history_and_the_thinker_sampler():
    req = omni.OmniSpeechRequest(
        text="and then?",
        history=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
        temperature=0.7,
        top_p=0.9,
        seed=3,
    )
    assert [t.role for t in req.history] == ["user", "assistant"]
    assert req.sampling() == {"temperature": 0.7, "top_p": 0.9, "seed": 3}
    # absent: the greedy Thinker, as before
    assert omni.OmniSpeechRequest(text="x").sampling() == {}
