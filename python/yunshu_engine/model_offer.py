"""Which model directories a picker offers: the one rule every list shares.

A registered directory stays registered whatever this says (a drafter, a LoRA or an encoder is used by its name as a
part of another model); only lists leave it out, and only for what is positively known not to be a model that answers:
an unfinished download, loose weights without a config, a part of a diffusion pipeline, a drafter, an encoder, or a
second copy of weights already listed. A directory of a kind nothing here knows is offered."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import struct
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from .arch.formats import engine_kind

logger = logging.getLogger(__name__)

#: kinds of a model card a chat picker shows
CHAT_KINDS = frozenset({"chat", "vlm", "omni"})

# classes a pipeline's own parts declare; none of them answers a request
_PART_ARCHITECTURES = frozenset(
    {
        "CLIPTextModel",
        "CLIPTextModelWithProjection",
        "CLIPVisionModel",
        "CLIPVisionModelWithProjection",
        "T5EncoderModel",
        "UMT5EncoderModel",
        "AutoencoderKL",
    }
)

REASONS = {
    "missing": "the directory is gone",
    "incomplete": "the download is not finished",
    "weights_only": "weights without a config (a LoRA, a ControlNet or another part)",
    "part": "a part of a diffusion pipeline",
    "drafter": "a drafter: it runs inside its target model",
    "encoder": "an encoder: it writes no text",
    "alias": "the same weights as a model already listed",
    "former_packing": "a packed Z-Image copy no engine reads any more: use Z-Image-Turbo-mflux-4bit (filipstrand/Z-Image-Turbo-mflux-4bit)",
    "undeclared_picture": "an image family or variant with no declared mflux driver",
}

#: the name a former packing was served under -> the folder that replaces it
REPLACED = {"z-image-turbo-mlx-4bit": "Z-Image-Turbo-mflux-4bit"}


def packed_by_yunshu(model_path: str | Path) -> bool:
    """Whether the folder holds the 4-bit packing of Yunshu's own former Z-Image port, which mflux cannot read."""
    root = Path(model_path)
    if (
        not (root / "quantize_config.json").is_file()
        or not (root / "transformer").is_dir()
    ):
        return False
    for file in sorted((root / "transformer").glob("*.safetensors"))[:1]:
        try:
            with file.open("rb") as f:
                header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        except (OSError, ValueError, struct.error):
            return False
        return "mflux_version" not in (header.get("__metadata__") or {})
    return True


def _mtime(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def _config(path: Path) -> dict[str, Any]:
    try:
        value = json.loads((path / "config.json").read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def reason_left_out(path: str | Path, model_type_name: str) -> str | None:
    """A key of ``REASONS``, or None when the directory is offered."""
    p = Path(path)
    from .arch.formats.picture_families import family_for_path

    try:
        declared = family_for_path(p)
    except ValueError:
        return "undeclared_picture"
    if p.is_dir() and model_type_name == "IMAGE_GEN" and declared is None:
        return "undeclared_picture"
    if p.is_dir() and declared is not None and declared.driver == "native":
        # A part can finish downloading without changing the root directory's mtime.
        # Check these layouts before the old root-mtime cache or the pipeline shortcut.
        return None if declared.complete(p)[0] else "incomplete"
    return _reason(str(p), model_type_name, _mtime(p), _mtime(p / "config.json"))


@lru_cache(maxsize=512)
def _reason(path: str, type_name: str, _dir_mtime: int, _cfg_mtime: int) -> str | None:
    from .model_discovery import weights_complete

    p = Path(path)
    if not p.is_dir():
        # a repository id (not yet downloaded) is not a directory that went away
        return "missing" if p.is_absolute() else None
    if packed_by_yunshu(p):
        return "former_packing"
    if type_name == "DRAFTER":
        return "drafter"
    config = _config(p)
    if engine_kind.is_assistant_vlm(str(config.get("model_type") or "")):
        return "drafter"
    pipeline = (p / "model_index.json").exists() or all(
        (p / d).is_dir() for d in ("transformer", "vae", "text_encoder")
    )
    if pipeline:
        return None
    if type_name != "VIDEO" and (
        ("_class_name" in config and not config.get("model_type"))
        or _PART_ARCHITECTURES.intersection(map(str, config.get("architectures") or []))
    ):
        return "part"
    if type_name == "ENCODER":
        return "encoder"
    complete, why = weights_complete(p)
    if not complete:
        if why == "no config.json":
            # a partial download without its config yet is still a download
            partial = p / ".cache" / "huggingface" / "download"
            downloading = partial.is_dir() and any(partial.rglob("*.incomplete"))
            return "incomplete" if downloading else "weights_only"
        return "incomplete"
    return None


@lru_cache(maxsize=512)
def _layout(path: str, files: tuple) -> tuple[str, list] | None:
    """(digest of config + tensor names/types/shapes, where each tensor's bytes start) of a safetensors directory."""
    tensors: dict[str, tuple] = {}
    where: list[tuple[str, str, int, int]] = []
    try:
        for name, _size, _m in files:
            with open(Path(path) / name, "rb") as handle:
                length = struct.unpack("<Q", handle.read(8))[0]
                head = json.loads(handle.read(length))
            for key, info in head.items():
                if key == "__metadata__":
                    continue
                begin, end = info["data_offsets"]
                tensors[key] = (info["dtype"], tuple(info["shape"]))
                where.append((key, name, 8 + length + begin, end - begin))
        side: list[Any] = [_config(Path(path))]
        tok = Path(path) / "tokenizer.json"
        side.append(tok.stat().st_size if tok.exists() else 0)
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        return None
    if not tensors:
        return None
    text = json.dumps([sorted(tensors.items()), side], sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest(), sorted(where)


@lru_cache(maxsize=512)
def _content(path: str, files: tuple) -> str | None:
    """A sample of every tensor's bytes: read only for directories whose layouts are equal."""
    layout = _layout(path, files)
    if layout is None:
        return None
    digest = hashlib.sha256()
    try:
        handles: dict[str, Any] = {}
        try:
            for key, name, start, size in layout[1]:
                handle = handles.get(name)
                if handle is None:
                    handle = handles[name] = open(Path(path) / name, "rb")  # noqa: SIM115
                handle.seek(start)
                digest.update(key.encode() + handle.read(min(size, 64)))
        finally:
            for handle in handles.values():
                handle.close()
    except OSError:
        return None
    return digest.hexdigest()


def _files(path: Path) -> tuple:
    try:
        return tuple(
            (f.name, f.stat().st_size, f.stat().st_mtime_ns)
            for f in sorted(path.glob("*.safetensors"))
        )
    except OSError:
        return ()


def aliases(models: Iterable[tuple[str, str]]) -> dict[str, str]:
    """``{name: listed name}`` for ``(name, path)`` pairs whose weights are a second copy of another's. A copy in the
    models directory is preferred over the Hugging Face cache, then the shorter name. Both names go on working."""
    groups: dict[str, list[tuple[str, str, tuple]]] = {}
    for name, path in models:
        files = _files(Path(path))
        layout = _layout(str(path), files) if files else None
        if layout is not None:
            groups.setdefault(layout[0], []).append((name, str(path), files))
    out: dict[str, str] = {}
    for same_layout in groups.values():
        if len(same_layout) < 2:
            continue
        same: dict[str, list[tuple[str, str]]] = {}
        for name, path, files in same_layout:
            content = _content(path, files)
            if content is not None:
                same.setdefault(content, []).append((name, path))
        for copies in same.values():
            copies.sort(key=lambda c: ("/snapshots/" in c[1], len(c[0]), c[0]))
            # two copies under one name are one model, not an alias of itself
            listed = copies[0][0]
            out.update({name: listed for name, _ in copies[1:] if name != listed})
    return out


def unrecognised(path: str | Path) -> bool:
    """A checkpoint of a type nothing here has a class for: offered, and said to be unknown."""
    model_type = str(_config(Path(path)).get("model_type") or "").lower()
    return bool(model_type) and not engine_kind.chat_library_loads(
        model_type.replace("-", "_")
    )


def left_out(entries: Iterable[Any]) -> dict[str, tuple[str, str]]:
    """``{model_id: (reason, detail)}`` for the registry entries no list shows. Loaded and loading ones always show."""
    out: dict[str, tuple[str, str]] = {}
    offered: list[tuple[str, str]] = []
    held: set[str] = set()
    for e in entries:
        if e.is_loaded or e.is_loading:
            held.add(e.model_id)
            offered.append((e.model_id, e.model_path))
            continue
        reason = reason_left_out(e.model_path, e.model_type.name)
        if reason:
            out[e.model_id] = (reason, REASONS[reason])
        else:
            offered.append((e.model_id, e.model_path))
    for name, listed in aliases(offered).items():
        if name not in held:
            out[name] = ("alias", f"the same weights as {listed}")
    return out


@dataclass(frozen=True)
class Lists:
    """What the lists say now: ``left_out`` as of ``left_out()``, and the names of unrecognised types."""

    left_out: dict[str, tuple[str, str]]
    unknown: frozenset[str]
    #: ``model_id`` -> the card's part that is read from disk (``model_card.static_card``)
    cards: dict[str, Any] = field(default_factory=dict)


def _cards(entries: list[Any]) -> dict[str, Any]:
    from .model_card import ModelCard, static_card

    cards: dict[str, Any] = {}
    for e in entries:
        try:
            cards[e.model_id] = static_card(
                e.model_path,
                model_id=e.model_id,
                model_type_name=e.model_type.name if e.model_type else None,
            )
        except Exception:  # noqa: BLE001 - one unreadable checkpoint never empties the list
            logger.debug("no card for %s", e.model_path, exc_info=True)
            cards[e.model_id] = ModelCard(
                id=e.model_id, display_name=e.model_id, kind="chat"
            )
    return cards


def _compute(entries: list[Any]) -> Lists:
    out = left_out(entries)
    return Lists(
        out,
        frozenset(
            e.model_id
            for e in entries
            if e.model_id not in out and unrecognised(e.model_path)
        ),
        _cards(entries),
    )


def _busy(entry: Any) -> bool:
    return bool(entry.is_loaded or entry.is_loading)


class _Kept:
    """One answer per model manager, worked out off the event loop: the disk may sleep or hang, and the status is
    asked every few seconds by everyone who watches."""

    #: how old the kept answer may get before it is worked out again, in the background
    keep_s = 30.0
    #: how long a list that asks for a fresh answer waits for the disk before it takes the kept one
    fresh_wait_s = 2.0

    def __init__(self) -> None:
        self.value: Lists | None = None
        self.key: tuple = ()
        self.at = 0.0
        self.task: asyncio.Task | None = None

    def refresh(self, entries: list[Any], key: tuple) -> asyncio.Task:
        """The computation in flight, or a new one: never two at once, so a hung disk holds one thread."""
        task = self.task
        if task is None or task.done() or task.get_loop().is_closed():

            async def run() -> None:
                value = await asyncio.to_thread(_compute, entries)
                self.value, self.key, self.at = value, key, time.monotonic()

            task = self.task = asyncio.get_running_loop().create_task(run())
            task.add_done_callback(_report)
        return task


def _report(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.warning(
            "the model list could not be worked out", exc_info=task.exception()
        )


async def lists(manager: Any, *, fresh: bool = False) -> Lists:
    """The kept answer for ``manager``'s registry. It is worked out again when the registry or a loaded state has
    changed or after ``_Kept.keep_s``, in the background, the old one served meanwhile; the first one is waited for.
    ``fresh`` waits (a bounded time) for a new one, so that a finished download shows at once. A model that is
    loaded or loading always shows, whatever the kept answer says."""
    kept: _Kept | None = getattr(manager, "_offer_lists", None)
    if kept is None:
        kept = manager._offer_lists = _Kept()
    entries = manager.list_entries()
    key = tuple((e.model_id, e.model_path, _busy(e)) for e in entries)
    if (
        fresh
        or kept.value is None
        or key != kept.key
        or time.monotonic() - kept.at >= kept.keep_s
    ):
        task = kept.refresh(entries, key)
        if kept.value is None:
            # a failure is logged by the task; the lists then leave nothing out instead of failing with it
            with contextlib.suppress(Exception):
                await asyncio.shield(task)
        elif fresh:
            await asyncio.wait({task}, timeout=kept.fresh_wait_s)
    if kept.value is not None and any(
        e.model_id not in kept.value.cards for e in entries
    ):  # a model registered since: its card is waited for, a bounded time
        await asyncio.wait({kept.refresh(entries, key)}, timeout=kept.fresh_wait_s)
    value = kept.value or Lists({}, frozenset())
    held = {e.model_id for e in entries if _busy(e)}
    if not held & value.left_out.keys():
        return value
    return Lists(
        {k: v for k, v in value.left_out.items() if k not in held},
        value.unknown,
        value.cards,
    )


def kept_card(manager: Any, model_id: str) -> Any:
    """The kept disk part of one model's card, or None; never reads anything."""
    kept: _Kept | None = getattr(manager, "_offer_lists", None)
    return (
        None if kept is None or kept.value is None else kept.value.cards.get(model_id)
    )
