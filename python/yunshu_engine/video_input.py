"""Decoding a request's video into frames + metadata for a processor that takes whole videos.

Runs on a worker thread (not the MLX thread): OpenCV decode of a clip takes long enough to stall every
decode row. The sampling rule is mlx-vlm's own (``resolve_video_sampling``: the caller, then the processor's
declared fps / frame limits, then the library defaults), with Yunshu's two settings on top and a cap on the
decoded RGB bytes, because the processors' default of up to 768 frames would hold gigabytes of 8-bit frames
before the processor resizes them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Any, cast

from . import settings


def _never() -> tuple[float, ...]:
    """A clip nobody timed: the metadata's own rule answers."""
    return ()


@dataclass
class LoadedVideo:
    frames: Any  # (T, C, H, W) uint8 numpy array
    metadata: Any  # mlx_vlm.utils.VideoMetadata (source frame indices, fps, size)
    # the decoder's own times, read only when somebody asks for them
    clock: Callable[[], tuple[float, ...]] = _never
    _read: tuple[float, ...] | None = field(default=None, init=False, repr=False)

    @property
    def times(self) -> tuple[float, ...]:
        """Each frame's own time in the clip, asked of the decoder the first time it is asked for.

        Asking costs one more pass over the frames the loader already sampled, so a clip is only asked when a
        path is going to use the answer: the frames-as-images path writes the times into the prompt it builds,
        the native path hands them to the processor with the frames. An unreadable clock answers empty and the
        metadata's own rule below answers instead."""
        if self._read is None:
            self._read = self.clock()
        return self._read

    @property
    def processor_metadata(self) -> Any:
        """The metadata to hand a processor that takes whole videos, with the clip's own clock in it.

        mlx-vlm's loader places the frames it sampled evenly across the clip and gives no processor anything
        else to go on, so a clip recorded at a variable frame rate is told times its container never gave. The
        decoder's clock moves each frame to where it really happened, in the clip's own frames, which is the
        unit every processor converts back to seconds."""
        times = self.times
        rate = float(getattr(self.metadata, "fps", 0.0) or 0.0)
        if not times or rate <= 0.0 or not is_dataclass(self.metadata):
            return self.metadata
        return replace(
            cast(Any, self.metadata),
            frames_indices=[int(round(t * rate)) for t in times],
        )


def _from_the_container(times: list[float], distinct: int) -> tuple[float, ...]:
    """The times a decoder reported, or nothing when what it reported cannot be true.

    A backend that cannot say when a frame happened answers the same number for every frame, and for more than one
    distinct frame that cannot be true: it would tell the model the whole clip stood at one moment. Those times are
    dropped and the metadata's own rule answers instead. One distinct frame legitimately reports one time however
    many copies of it are shown, which is why the number of distinct frames is what decides.
    """
    if (
        not times
        or times[-1] < 0.0
        or any(b < a for a, b in zip(times, times[1:], strict=False))
    ):
        return ()
    if distinct > 1 and max(times) == min(times):
        return ()
    return tuple(times)


def _already(measured: tuple[float, ...]) -> Callable[[], tuple[float, ...]]:
    """A clock that has been read already: the frames were taken in order, so their times came with them."""

    def once() -> tuple[float, ...]:
        return measured

    return once


def _clip_clock(
    path: str, indices: tuple[int, ...], count: int
) -> Callable[[], tuple[float, ...]]:
    """A clock that asks the decoder when it is first read, and answers nothing unless it timed every frame."""

    def read() -> tuple[float, ...]:
        measured = _container_times(path, indices)
        return measured if len(measured) == count else ()

    return read


def _container_times(path: str, indices: tuple[int, ...]) -> tuple[float, ...]:
    """When each of the sampled frames happened, asked of the decoder itself.

    A clip recorded at a variable frame rate is not evenly spaced, so source index over frame rate — the rule
    mlx-vlm's metadata uses — is not its time: a phone clip that holds a frame for 400 ms and then two for
    100 ms puts its second frame at 0.4 s, not at 1 / fps. Each sampled frame is therefore sought and read
    again and the decoder's own clock read back, which costs one more pass over the frames already sampled.
    """
    import cv2

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return ()
        times: list[float] = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            if not cap.read()[0]:
                break
            times.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0)
    finally:
        cap.release()
    return _from_the_container(times, len(indices))


def frame_times(loaded: LoadedVideo) -> tuple[float, ...]:
    """Seconds into the clip of each frame that was read, one per frame.

    A clip the container timed frame by frame answers from those times; otherwise from the metadata's own rule
    (source frame index over frame rate), which is what a constant-rate clip's times are.
    """
    if loaded.times:
        return loaded.times
    meta = loaded.metadata
    stamps = getattr(meta, "timestamps", None)
    if stamps is not None:
        return tuple(float(t) for t in stamps)
    fps = float(getattr(meta, "fps", 0.0) or 0.0)
    if fps <= 0:
        return ()
    return tuple(float(i) / fps for i in getattr(meta, "frames_indices", ()) or ())


@dataclass
class FrameGroup:
    """A video whose frames travel as image placeholders (the model takes no whole videos).

    ``times`` is what the model is told when each of its frames was, and ``paths`` the JPEGs written for them."""

    count: int
    times: tuple[float, ...] = ()
    paths: tuple[str, ...] = ()


def time_marker(seconds: float, pattern: str) -> str:
    """One frame's time in the words of a family's own processor, rendered by that family's pattern.

    ``pattern`` is a ``str.format`` template over ``seconds``, ``mm`` and ``ss``: the Qwen3-VL processor writes
    ``<2.0 seconds>`` (``mlx_vlm/models/qwen3_vl/processing_qwen3_vl.py`` ``_timestamped_video_placeholder``),
    the Gemma 4 processor ``00:02 `` (transformers ``processing_gemma4.replace_video_token``). A family that
    declares no pattern keeps the ``mm:ss `` the Gemma rule gives."""
    return pattern.format(seconds=seconds, mm=int(seconds // 60), ss=int(seconds % 60))


def decode_budget_bytes() -> int:
    """The decoded-byte bound of a request's videos (``YUNSHU_VIDEO_DECODE_MB``). One request's, not one clip's:
    a caller with several clips divides it between them."""
    return int(settings.get("YUNSHU_VIDEO_DECODE_MB")) * 1024 * 1024


def frame_cap(height: int, width: int, budget_bytes: int) -> int:
    """Most 8-bit RGB frames of this size that fit ``budget_bytes``."""
    return max(1, budget_bytes // max(1, 3 * height * width))


def _repeated_last_frame(path: str, sampling: Any) -> LoadedVideo:
    """A clip shorter than the processor's temporal factor: its last frame repeated up to it, which is what the
    official processor does when it pads the final temporal group. Only a file with no readable frame is refused."""
    import cv2
    import numpy as np
    from mlx_vlm.utils import VideoMetadata

    cap = cv2.VideoCapture(path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 1.0)
        read = []
        times: list[float] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            read.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            times.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0)
    finally:
        cap.release()
    if not read:
        raise ValueError(f"{path}: this file holds no readable frames.")
    distinct = len(
        read
    )  # the frames the clip really holds; the copies below stand where they stood
    factor = max(2, int(getattr(sampling, "frame_factor", 2) or 2))
    while len(read) < factor:
        read.append(read[-1])
        times.append(
            times[-1]
        )  # the copy of the last frame stands where that frame stood
    stacked = np.transpose(np.stack(read, axis=0), (0, 3, 1, 2))
    meta = VideoMetadata(
        total_num_frames=len(read),
        fps=fps,
        frames_indices=list(range(len(read))),
        height=int(stacked.shape[2]),
        width=int(stacked.shape[3]),
        duration=len(read) / fps,
    )
    measured = _from_the_container(times, distinct)
    return LoadedVideo(
        frames=stacked,
        metadata=meta,
        clock=_already(measured if len(measured) == len(read) else ()),
    )


def load_video_file(
    processor: Any,
    path: str,
    *,
    max_frames: int | None = None,
    fps: float | None = None,
    budget_bytes: int | None = None,
) -> LoadedVideo:
    """One clip, sampled by mlx-vlm's own rule across its whole length.

    ``max_frames`` is what the caller is willing to spend on this clip (the frames-as-images path has a small
    budget of its own); ``budget_bytes`` is the share of the decoded-byte bound this clip may use, so several clips
    of one request divide ``YUNSHU_VIDEO_DECODE_MB`` between them instead of each taking all of it.
    """
    import cv2
    from mlx_vlm.utils import VideoSampling, load_video, resolve_video_sampling

    overrides: dict[str, Any] = {}
    setting = settings.get("YUNSHU_VIDEO_FPS")
    if fps:  # the caller's rate wins over the setting
        overrides["fps"] = float(fps)
    elif setting:
        overrides["fps"] = float(setting)
    limit = int(settings.get("YUNSHU_VIDEO_MAX_FRAMES") or 0)
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {path}")
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    sampling = resolve_video_sampling(processor, overrides)
    budget = decode_budget_bytes() if budget_bytes is None else budget_bytes
    ceiling = min(
        sampling.max_frames or 1 << 30,
        limit or 1 << 30,
        frame_cap(height, width, budget),
    )
    if max_frames:
        ceiling = min(ceiling, int(max_frames))
    ceiling = max(ceiling, sampling.frame_factor or 2)
    if total <= 0:
        # Some containers do not say how many frames a clip holds and OpenCV answers 0 or -1 for one. Nothing can
        # be sampled evenly out of a clip whose length is unknown and mlx-vlm's loader refuses it with arithmetic
        # ("nframes must be in [2, 0], got 0"), so the file is refused by the reason instead.
        raise ValueError(
            f"{path}: the container does not say how many frames this clip holds."
        )
    if total < (sampling.frame_factor or 2):
        # The official processor pads the final temporal group by repeating the last frame; mlx-vlm's loader
        # refuses instead ("nframes must be in [2, 1], got 0"). Do what the processor does, so a one-frame
        # clip is a picture the model sees rather than an error (SPEC-144 round 2 item 3).
        return _repeated_last_frame(path, sampling)
    component = getattr(processor, "video_processor", None)
    sampler = (
        getattr(component, "sample_frames", None)
        if getattr(component, "sample_frames_in_loader", False)
        else None
    )
    frames, meta = load_video(
        path,
        VideoSampling(
            fps=sampling.fps,
            min_frames=min(sampling.min_frames or 1, ceiling),
            max_frames=ceiling,
            frame_factor=sampling.frame_factor,
        ),
        frame_sampler=sampler,
    )
    return LoadedVideo(
        frames=frames,
        metadata=meta,
        clock=_clip_clock(
            path, tuple(getattr(meta, "frames_indices", ()) or ()), len(frames)
        ),
    )
