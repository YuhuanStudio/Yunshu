"""Native video input: a model whose processor takes whole videos gets the video (placeholder in place,
frames + metadata decoded off the MLX thread), every other model keeps frames as images."""

from __future__ import annotations

import asyncio
import pathlib
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine import video_input
from yunshu_engine.engine import Engine


def _engine(
    *,
    video_processor=True,
    token=("video_token_id", 7),
    model_type="qwen3_vl",
) -> Engine:
    eng = Engine.__new__(Engine)
    eng._processor = SimpleNamespace(
        video_processor=object() if video_processor else None
    )
    eng._model = SimpleNamespace(config=SimpleNamespace(**dict([token])))
    eng._config = {"model_type": model_type}
    eng._model_path = "/models/some-checkpoint"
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
        lambda proc, p, **kw: calls.append(p) or video_input.LoadedVideo(p, None),
    )
    images: list[str] = []
    got = asyncio.run(eng._resolve_videos(_msgs("video"), images))
    assert [v.frames for v in got] == ["/a.mp4", "/b.mp4"] and images == []

    async def groups(self, messages, fps=1.0, max_frames=8):
        return [
            video_input.FrameGroup(
                count=2, times=(0.0, 1.0), paths=("f1.jpg", "f2.jpg")
            )
        ]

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
        _msgs("text", "video", "text"),
        max_images=2,
        frame_groups=[
            video_input.FrameGroup(count=2, times=(0.0, 2.0), paths=("f1", "f2"))
        ],
    )
    assert [p["type"] for p in out[0]["content"]] == [
        "text",  # the text before the clip
        "text",  # when the first frame was
        "image",
        "text",  # when the second was
        "image",
        "text",  # the text after the clip
    ]


def _marks(eng, groups) -> list[tuple[str, str | None]]:
    out = eng._build_vlm_messages(_msgs("video"), max_images=None, frame_groups=groups)
    return [(p["type"], p.get("text")) for p in out[0]["content"]]


GROUPS = [video_input.FrameGroup(count=2, times=(0.0, 2.0), paths=("f1", "f2"))]


def test_each_frame_is_said_with_the_family_s_own_words_for_when_it_was():
    """The frames-as-images path used to hand the model pictures with no times at all, so "at what point in the
    clip" could not be answered. Each frame now stands beside the family's own wording for its time, as its
    processor says it (SPEC-144 round 2 item 1)."""
    qwen = _marks(_engine(video_processor=False), GROUPS)
    assert qwen == [
        ("text", "<0.0 seconds>"),
        ("image", None),
        ("text", "<2.0 seconds>"),
        ("image", None),
    ], qwen
    # Qwen4 and Qwen3.5 load the same Qwen3-VL processor, so they say it the same way
    assert (
        _marks(_engine(video_processor=False, model_type="qwen4_moe"), GROUPS) == qwen
    )
    assert _marks(_engine(video_processor=False, model_type="qwen3_5"), GROUPS) == qwen


def test_a_family_with_its_own_wording_is_said_that_way(monkeypatch):
    """Gemma 4 writes ``mm:ss `` before the frame and GLM-5 writes the seconds after the picture; a family with no
    declaration of its own keeps the default."""
    eng = _engine(video_processor=False)
    gemma = _marks(_engine(video_processor=False, model_type="gemma4"), GROUPS)
    assert gemma == [
        ("text", "00:00 "),
        ("image", None),
        ("text", "00:02 "),
        ("image", None),
    ], gemma
    glm = _marks(_engine(video_processor=False, model_type="glm5_next"), GROUPS)
    assert glm == [
        ("image", None),
        ("text", "0.0 seconds"),
        ("image", None),
        ("text", "2.0 seconds"),
    ], glm
    # no declaration: the default wording, and a shorter clip time says the same thing
    from yunshu_engine.arch import registry

    monkeypatch.setattr(registry, "traits", lambda *a, **kw: registry.Traits())
    plain = _marks(eng, GROUPS)
    assert plain == [
        ("text", "00:00 "),
        ("image", None),
        ("text", "00:02 "),
        ("image", None),
    ], plain


def test_a_frame_with_no_time_of_its_own_gets_a_picture_and_no_words():
    """A clip whose times could not be read still shows its frames; only the times are missing."""
    no_times = [video_input.FrameGroup(count=2, paths=("f1", "f2"))]
    got = _marks(_engine(video_processor=False), no_times)
    assert got == [("image", None), ("image", None)], got


def _clip(tmp_path, name: str, seconds: float, src_fps: float, w=32, h=24) -> str:
    """A clip whose frame ``i`` is grey at ``4 + i``: every frame says which source frame it is. Grey, not colour —
    a saturated colour does not survive the JPEG the frames-as-images path writes."""
    cv2 = pytest.importorskip("cv2")
    path = str(tmp_path / name)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
    for i in range(int(seconds * src_fps)):
        frame = np.full((h, w, 3), 4 + i, np.uint8)
        writer.write(frame)
    writer.release()
    return path


def _grey(path: str) -> int:
    cv2 = pytest.importorskip("cv2")
    return int(cv2.imread(path)[:, :, 0].mean()) - 4


def test_the_frames_of_a_long_clip_reach_across_it(tmp_path):
    """B-420 / SPEC-144: a clip is answered from its whole length, not from its first seconds. The rule this
    replaced took every ``src_fps / fps``-th frame from the start and stopped, so 20 s at 10 fps with 8 frames
    gave source frames 0-7 — the first 0.7 s of the clip."""
    path = _clip(tmp_path, "long.mp4", 20, 10.0)
    proc = SimpleNamespace(
        video_processor=SimpleNamespace(fps=2.0, min_frames=4, max_frames=768)
    )
    v = video_input.load_video_file(proc, path, fps=1.0, max_frames=8)
    assert v.frames.shape[0] == 8
    assert v.metadata.timestamps[0] == pytest.approx(0.0)
    assert v.metadata.timestamps[-1] == pytest.approx(19.9, abs=0.15)
    assert list(v.metadata.frames_indices) == [0, 28, 57, 85, 114, 142, 171, 199]


def test_the_frame_images_of_a_long_clip_are_the_ones_across_it(tmp_path, monkeypatch):
    """The same rule through the frames-as-images path a request actually takes: the files it writes are the
    frames from across the clip, in order."""
    eng = _engine(video_processor=False)
    path = _clip(tmp_path, "long.mp4", 20, 10.0)
    monkeypatch.setattr(Engine, "_register_temp_file", lambda self, p: None)

    async def paths(self, messages):
        return [path]

    monkeypatch.setattr(Engine, "_video_file_paths", paths)
    groups = asyncio.run(eng._video_frame_groups(_msgs("video")))
    frames = [f for g in groups for f in g.paths]
    assert len(frames) == 8
    # and the time each of those frames was in the clip comes with it, from the container
    times = groups[0].times
    assert len(times) == len(frames) == 8, times
    assert times[0] == pytest.approx(0.0) and times[-1] == pytest.approx(19.9, abs=0.15)
    got = [_grey(f) for f in frames]
    # the JPEG a frame is written as shifts a flat grey by a few; the order and the spread are the point
    assert all(
        abs(a - b) <= 5
        for a, b in zip(got, [0, 28, 57, 85, 114, 142, 171, 199], strict=True)
    ), got
    assert got[-1] - got[0] > 190, got  # the first and the last second of a 20 s clip


def test_a_clip_shorter_than_the_temporal_factor_repeats_its_last_frame(tmp_path):
    """The official processor pads the final temporal group by repeating the last frame; mlx-vlm's loader refuses
    instead ("nframes must be in [2, 1], got 0"). A one-frame clip is a picture the model sees, not an error
    (SPEC-144 round 2 item 3). Only a file with no readable frame is refused."""
    path = _clip(tmp_path, "one.mp4", 0.1, 10.0)
    proc = SimpleNamespace(
        video_processor=SimpleNamespace(fps=2.0, min_frames=4, max_frames=768)
    )
    v = video_input.load_video_file(proc, path)
    assert v.frames.shape[0] == 2, "the last frame repeated up to the temporal factor"
    assert int(v.frames[0].max()) == int(v.frames[1].max())
    assert v.metadata.frames_indices == [0, 1]


def test_a_file_with_no_readable_frame_is_refused_by_name(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    proc = SimpleNamespace(
        video_processor=SimpleNamespace(fps=2.0, min_frames=4, max_frames=768)
    )
    with pytest.raises(ValueError) as caught:
        video_input.load_video_file(proc, str(bad))
    assert "bad.mp4" in str(caught.value)


def test_the_clips_of_one_request_divide_the_decoded_byte_bound(monkeypatch):
    """The bound is a request's, not a clip's: three clips each taking all of it would hold three times it."""
    from yunshu_engine import engine_media

    seen: list = []
    monkeypatch.setattr(
        engine_media,
        "load_video_file",
        lambda proc, p, **kw: (
            seen.append(kw.get("budget_bytes")) or video_input.LoadedVideo(p, None)
        ),
    )
    whole = engine_media.decode_budget_bytes()
    eng = _engine()
    for count, want in ((1, whole), (2, whole // 2), (3, whole // 3)):
        seen.clear()

        async def paths(self, messages, count=count):
            return [f"/v{i}.mp4" for i in range(count)]

        monkeypatch.setattr(Engine, "_video_file_paths", paths)
        asyncio.run(eng._resolve_videos(_msgs(*(["video"] * count)), []))
        assert seen == [want] * count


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


def _written_clip(tmp_path, name: str, picture, frames: int, fps: float = 10.0) -> str:
    """A clip of ``frames`` identical-size frames from ``picture(i)``, written by the encoder in the tree."""
    cv2 = pytest.importorskip("cv2")
    path = str(tmp_path / name)
    height, width = picture(0).shape[:2]
    writer = cv2.VideoWriter(
        path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    for i in range(frames):
        writer.write(picture(i))
    writer.release()
    return path


def _boxes(path: str) -> dict:
    """Every box of an MP4 by fourcc: offset, size, and the offsets of the boxes enclosing it."""
    blob = pathlib.Path(path).read_bytes()
    containers = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts"}
    found: dict = {}

    def walk(start, end, trail):
        i = start
        while i + 8 <= end:
            size = struct.unpack(">I", blob[i : i + 4])[0]
            kind = blob[i + 4 : i + 8]
            if size < 8 or i + size > end:
                return
            found.setdefault(kind, (i, size, list(trail)))
            if kind in containers:
                walk(i + 8, i + size, trail + [i])
            i += size

    walk(0, len(blob), [])
    return found


def _variable_rate_clip(tmp_path, milliseconds: list[int]) -> str:
    """A clip whose frame ``k`` lasts ``milliseconds[k]``, in pure struct.

    The encoder in the tree writes one constant rate and no way to vary it, so the file it wrote has its
    ``stts`` decoding time-to-sample table replaced and the movie, track and edit-list durations that still
    quote the old length restated. A phone clip recorded at a variable frame rate arrives looking like this.
    """
    path = _written_clip(
        tmp_path,
        "vfr.mp4",
        lambda i: np.full((24, 32, 3), 4 + i, np.uint8),
        len(milliseconds),
    )
    boxes = _boxes(path)
    blob = bytearray(pathlib.Path(path).read_bytes())
    stts_at, stts_size, trail = boxes[b"stts"]
    mdhd_at = boxes[b"mdhd"][0]
    timescale = struct.unpack(">I", blob[mdhd_at + 20 : mdhd_at + 24])[0]
    payload = b"\0\0\0\0" + struct.pack(">I", len(milliseconds))
    payload += b"".join(
        struct.pack(">II", 1, max(1, round(ms * timescale / 1000)))
        for ms in milliseconds
    )
    blob[stts_at + 8 : stts_at + stts_size] = payload
    for box in [stts_at, *trail]:  # the table's own size, then every box holding it
        struct.pack_into(
            ">I",
            blob,
            box,
            struct.unpack(">I", blob[box : box + 4])[0] + len(payload) - stts_size + 8,
        )
    total = sum(milliseconds)
    movie_scale = struct.unpack(
        ">I", blob[boxes[b"mvhd"][0] + 20 : boxes[b"mvhd"][0] + 24]
    )[0]
    for kind, own_scale in ((b"mvhd", False), (b"mdhd", True), (b"tkhd", False)):
        at = boxes[kind][0]
        scale = (
            struct.unpack(">I", blob[at + 20 : at + 24])[0]
            if own_scale
            else movie_scale
        )
        struct.pack_into(">I", blob, at + 24, round(total * scale / 1000))
    struct.pack_into(  # the edit list's one entry
        ">I", blob, boxes[b"elst"][0] + 16, total
    )
    pathlib.Path(path).write_bytes(bytes(blob))
    return path


IDENTITY = struct.pack(">9i", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
DISPLAY_90 = struct.pack(
    ">9i", 0, 0x00010000, 0, -0x00010000, 0, 0x00010000, 0, 0, 0x40000000
)


def _phone_clip(tmp_path) -> tuple[str, str]:
    """A clip whose frame is an L — unlike on both axes, so a turn cannot pass for a mirror — and the same clip
    with its ``tkhd`` display matrix turned a quarter, the way a phone records it: the pixels untouched."""

    def picture(i):
        img = np.full((32, 32, 3), 200, np.uint8)
        img[2:22, 2:6] = 0
        img[18:22, 2:28] = 0
        return img

    plain = _written_clip(tmp_path, "phone.mp4", picture, 4)
    blob = bytearray(pathlib.Path(plain).read_bytes())
    at = blob.find(IDENTITY)
    assert at >= 0, "no display matrix in tkhd"
    blob[at : at + 36] = DISPLAY_90
    turned = str(tmp_path / "phone-turned.mp4")
    pathlib.Path(turned).write_bytes(bytes(blob))
    return plain, turned


def test_a_variable_frame_rate_clip_is_told_the_times_its_container_gives(tmp_path):
    """A clip recorded at a variable frame rate is not evenly spaced, so source index over frame rate is not its
    time: with one frame held 400 ms and two held 100 ms, the frame at source index 3 stood at 0.6 s and the one
    at index 5 at 1.1 s, while index over rate says 0.6 and 1.0. The model is told the clip's own times
    (SPEC-144 round 2 item 4)."""
    pytest.importorskip("mlx_vlm")
    path = _variable_rate_clip(tmp_path, [400, 100, 100] * 3)  # 9 frames, 1.8 s
    proc = SimpleNamespace(
        video_processor=SimpleNamespace(fps=2.0, min_frames=4, max_frames=768)
    )
    v = video_input.load_video_file(proc, path, max_frames=6)
    assert list(v.metadata.frames_indices) == [0, 3, 5, 8]
    assert list(v.metadata.timestamps) == pytest.approx(
        [0.0, 0.6, 1.0, 1.6]
    )  # the rule that is wrong here
    assert video_input.frame_times(v) == pytest.approx([0.0, 0.6, 1.1, 1.7])


def test_cv2_turns_a_phone_clip_by_itself(tmp_path):
    """A phone writes its frames unturned and says in the ``tkhd`` display matrix how to hold them. OpenCV reads
    that matrix and turns them, so the frames that reach the model are already upright and there is nothing to
    repair; the test says so, and that the turn is a turn and not a mirror (SPEC-144 round 2 item 4)."""
    pytest.importorskip("mlx_vlm")
    plain, turned = _phone_clip(tmp_path)

    def first_frame(path):
        import cv2

        cap = cv2.VideoCapture(path)
        try:
            ok, frame = cap.read()
            assert ok, path
        finally:
            cap.release()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    upright, on_its_side = first_frame(plain), first_frame(turned)
    assert not np.array_equal(upright, on_its_side), "the display matrix was not read"
    assert np.array_equal(on_its_side, np.rot90(upright, k=-1)), "not a quarter turn"
    assert not np.array_equal(on_its_side, np.fliplr(upright))
    assert not np.array_equal(on_its_side, np.flipud(upright)), "a mirror is not a turn"


def test_the_repeated_copy_of_a_frame_stands_where_that_frame_stood(tmp_path):
    """A one-frame clip padded to the temporal factor by repeating that frame: both frames stand at 0.0 s, the one
    moment the clip has. A clip of one moment is not a decoder that cannot read a clock — the metadata's rule would
    have spread them over 0.0 and 0.7 s, which is why the count of distinct frames, not the repeated number, decides
    whether the container's times are believable."""
    pytest.importorskip("mlx_vlm")
    path = _variable_rate_clip(tmp_path, [700])
    proc = SimpleNamespace(
        video_processor=SimpleNamespace(fps=2.0, min_frames=4, max_frames=768)
    )
    v = video_input.load_video_file(proc, path)
    assert v.frames.shape[0] == 2
    assert v.times == (0.0, 0.0)
    assert video_input.frame_times(v) == pytest.approx([0.0, 0.0])


@pytest.mark.parametrize("answer", [0.0, -1.0])
def test_a_clip_whose_container_does_not_say_its_length_is_refused_by_name(
    monkeypatch, tmp_path, answer
):
    """Some containers do not know how many frames a clip holds and OpenCV answers 0 or -1 for one. Nothing can be
    sampled evenly out of a clip of unknown length — mlx-vlm's own loader refuses one with arithmetic ("nframes must
    be in [2, 0], got 0") — so the file is refused by the reason instead, and the reason names the file (SPEC-144
    round 3 item 4)."""
    pytest.importorskip("mlx_vlm")
    cv2 = pytest.importorskip("cv2")
    path = _written_clip(
        tmp_path, "nolength.mp4", lambda i: np.full((24, 32, 3), 4 + i, np.uint8), 9
    )
    proc = SimpleNamespace(
        video_processor=SimpleNamespace(fps=2.0, min_frames=4, max_frames=768)
    )

    real = cv2.VideoCapture

    class NoLength:
        """The same clip, with the container's frame count answering what a container that does not know says."""

        def __init__(self, path):
            self._cap = real(path)

        def isOpened(self):
            return self._cap.isOpened()

        def get(self, prop):
            return answer if prop == cv2.CAP_PROP_FRAME_COUNT else self._cap.get(prop)

        def read(self):
            return self._cap.read()

        def release(self):
            self._cap.release()

    monkeypatch.setattr(cv2, "VideoCapture", NoLength)
    with pytest.raises(ValueError) as caught:
        video_input.load_video_file(proc, path, max_frames=6)
    assert "how many frames" in str(caught.value), caught.value
    assert "nolength.mp4" in str(caught.value), caught.value


def test_the_second_pass_over_a_clip_is_paid_only_when_somebody_asks(
    monkeypatch, tmp_path
):
    """Asking the decoder when each sampled frame happened costs a second pass over the frames already decoded, so
    the load does not pay for it: a clip is timed by the path that uses the answer, once, however many times that
    path reads it (SPEC-144 round 3 items 1 and 3)."""
    pytest.importorskip("mlx_vlm")
    path = _written_clip(
        tmp_path, "clock.mp4", lambda i: np.full((24, 32, 3), 4 + i, np.uint8), 20
    )
    proc = SimpleNamespace(
        video_processor=SimpleNamespace(fps=2.0, min_frames=4, max_frames=768)
    )
    asked: list[tuple[int, ...]] = []
    real = video_input._container_times

    def counting(p, indices):
        asked.append(tuple(indices))
        return real(p, indices)

    monkeypatch.setattr(video_input, "_container_times", counting)
    v = video_input.load_video_file(proc, path, max_frames=6)
    assert asked == [], "the load paid for times nobody had asked for"
    assert v.times, "a clip the container timed answered nothing"
    assert len(v.times) == len(v.frames)
    assert v.times == v.times, "the second read paid again"
    assert len(asked) == 1, asked
    assert asked[0] == tuple(v.metadata.frames_indices)


def test_an_evenly_spaced_clip_is_handed_the_indices_it_was_given(tmp_path):
    """The clip's own times travel in the clip's own frames, so for a clip recorded at a constant rate they are the
    indices the loader already placed and every family's rule answers as before: the correction moves nothing where
    nothing was wrong (SPEC-144 round 3 item 2)."""
    pytest.importorskip("mlx_vlm")
    path = _written_clip(
        tmp_path, "cfr.mp4", lambda i: np.full((24, 32, 3), 4 + i, np.uint8), 30
    )
    proc = SimpleNamespace(
        video_processor=SimpleNamespace(fps=2.0, min_frames=4, max_frames=768)
    )
    v = video_input.load_video_file(proc, path, max_frames=8)
    handed = v.processor_metadata
    assert list(handed.frames_indices) == list(v.metadata.frames_indices)
    assert handed.fps == v.metadata.fps
    assert handed.sampled_fps == v.metadata.sampled_fps
    assert handed.total_num_frames == v.metadata.total_num_frames
    assert handed.timestamps == pytest.approx(v.metadata.timestamps)


def test_the_native_path_tells_the_processor_the_times_the_container_gave(tmp_path):
    """A processor that takes whole videos is handed the frames and the loader's even placement and nothing else, so
    it derives times a variable-frame-rate clip never had: with one frame held 400 ms and two held 100 ms it put the
    second group at 1.3 s where the clip stood at 1.4 s. The metadata handed over carries the container's own times
    in the clip's own frames, so the processor's own rule — called here, not copied — now answers right (SPEC-144
    round 3 item 2)."""
    pytest.importorskip("mlx_vlm")
    from mlx_vlm.models.qwen3_vl import processing_qwen3_vl

    path = _variable_rate_clip(tmp_path, [400, 100, 100] * 3)  # 9 frames, 1.8 s
    proc = SimpleNamespace(
        video_processor=SimpleNamespace(fps=2.0, min_frames=4, max_frames=768)
    )
    v = video_input.load_video_file(proc, path, max_frames=6)
    patch = 2  # the checkpoint's temporal_patch_size
    grid_t = (len(v.frames) + patch - 1) // patch

    def said(meta):
        return processing_qwen3_vl._video_group_timestamps(
            grid_t, patch, float(meta.fps), meta
        )

    assert [f"<{t:.1f} seconds>" for t in said(v.metadata)] == [
        "<0.3 seconds>",
        "<1.3 seconds>",
    ], "the rule that is wrong here"
    truth = list(video_input.frame_times(v))
    want = [(truth[i] + truth[i + patch - 1]) / 2 for i in range(0, len(truth), patch)]
    assert said(v.processor_metadata) == pytest.approx(want)
    assert [f"<{t:.1f} seconds>" for t in said(v.processor_metadata)] == [
        "<0.3 seconds>",
        "<1.4 seconds>",
    ]


def test_without_opencv_the_read_fails_loud_and_names_it(monkeypatch, tmp_path):
    """The old reader caught ImportError and returned with no frames, and the caller went on to its next way: the
    model answered about a video it never saw. A missing decoder is an error now, and it says what is missing
    (SPEC-144 round 2 item 5)."""
    import sys

    path = _clip(tmp_path, "v.mp4", 1, 10.0)
    monkeypatch.setitem(
        sys.modules, "cv2", None
    )  # after the clip exists: building one needs a decoder
    with pytest.raises(Exception) as caught:
        Engine._sampled_frames(path, str(tmp_path), None, 1.0, 4)
    assert "cv2" in str(caught.value), caught.value
