"""Native video input: a model whose processor takes whole videos gets the video (placeholder in place,
frames + metadata decoded off the MLX thread), every other model keeps frames as images."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine import video_input
from yunshu_engine.engine import Engine


def _engine(*, video_processor=True, token=("video_token_id", 7)) -> Engine:
    eng = Engine.__new__(Engine)
    eng._processor = SimpleNamespace(
        video_processor=object() if video_processor else None
    )
    eng._model = SimpleNamespace(config=SimpleNamespace(**dict([token])))
    return eng


def _msgs(*kinds: str) -> list[dict]:
    parts: list[dict] = []
    for k in kinds:
        if k == "video":
            parts.append({"type": "video_url", "video_url": {"url": "file:///x.mp4"}})
        elif k == "image":
            parts.append({"type": "image_url", "image_url": {"url": "file:///x.png"}})
        else:
            parts.append({"type": "text", "text": "hi"})
    return [{"role": "user", "content": parts}]


def test_native_when_processor_and_token_present_and_only_a_video():
    assert _engine()._native_video_for(_msgs("text", "video"))
    assert _engine(token=("video_token_index", 7))._native_video_for(_msgs("video"))


def test_not_native_without_a_video_processor_or_token_or_with_images():
    assert not _engine(video_processor=False)._native_video_for(_msgs("video"))
    assert not _engine(token=("image_token_id", 7))._native_video_for(_msgs("video"))
    # one pixel stream per request: a video next to an image keeps the frames-as-images path
    assert not _engine()._native_video_for(_msgs("image", "video"))
    assert not _engine()._native_video_for(_msgs("text"))


def test_native_video_emits_a_video_part_in_place_not_image_placeholders():
    eng = _engine()
    out = eng._build_vlm_messages(_msgs("text", "video", "text"), max_images=None)
    assert [p["type"] for p in out[0]["content"]] == ["text", "video", "text"]


def test_frames_fallback_still_emits_image_placeholders_at_the_end():
    eng = _engine(video_processor=False)
    out = eng._build_vlm_messages(_msgs("video", "text"), max_images=3)
    assert [p["type"] for p in out[0]["content"]] == ["text", "image", "image", "image"]


def test_frame_cap_bounds_decoded_bytes():
    # 1080p RGB frame = 6.2 MB: 512 MiB holds 86
    assert video_input.frame_cap(1080, 1920, 512 << 20) == 86
    assert video_input.frame_cap(10_000, 10_000, 1) == 1


def test_resolve_videos_native_decodes_and_fallback_extends_images(monkeypatch):
    eng = _engine()
    calls = []

    async def paths(self, messages):
        return ["/a.mp4", "/b.mp4"]

    monkeypatch.setattr(Engine, "_video_file_paths", paths)
    monkeypatch.setattr(
        "yunshu_engine.engine_media.load_video_file",
        lambda proc, p: calls.append(p) or video_input.LoadedVideo(p, None),
    )
    images: list[str] = []
    got = asyncio.run(eng._resolve_videos(_msgs("video"), images))
    assert [v.frames for v in got] == ["/a.mp4", "/b.mp4"] and images == []

    async def groups(self, messages, fps=1.0, max_frames=8):
        return [["f1.jpg", "f2.jpg"]]

    monkeypatch.setattr(Engine, "_video_frame_groups", groups)
    # image, video, image: the frames land between the two images, in document order
    msgs = _msgs("image", "video", "image")
    images = ["i1.png", "i2.png"]
    got = asyncio.run(eng._resolve_videos(msgs, images))
    assert [g.count for g in got] == [2]
    assert images == ["i1.png", "f1.jpg", "f2.jpg", "i2.png"]


def test_frames_are_placed_where_their_video_part_stands():
    eng = _engine(video_processor=False)
    out = eng._build_vlm_messages(
        _msgs("text", "video", "text"), max_images=2, frame_counts=[2]
    )
    assert [p["type"] for p in out[0]["content"]] == ["text", "image", "image", "text"]


def test_load_video_file_samples_with_the_budget(tmp_path):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("mlx_vlm")
    path = str(tmp_path / "c.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(40):
        w.write(np.full((48, 64, 3), i * 6, np.uint8))
    w.release()
    proc = SimpleNamespace(
        video_processor=SimpleNamespace(fps=2.0, min_frames=4, max_frames=768)
    )
    v = video_input.load_video_file(proc, path)
    # 4 s at 2 fps = 8 frames
    assert v.frames.shape == (8, 3, 48, 64)
    assert len(v.metadata.frames_indices) == 8 and v.metadata.fps == pytest.approx(10.0)
