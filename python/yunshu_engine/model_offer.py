"""Which model directories a picker offers: the one rule every list shares.

A registered directory stays registered whatever this says (a drafter, a LoRA or an encoder is used by its name as a
part of another model); only lists leave it out, and only for what is positively known not to be a model that answers:
an unfinished download, loose weights without a config, a part of a diffusion pipeline, a drafter, an encoder, or a
second copy of weights already listed. A directory of a kind nothing here knows is offered."""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

from .arch.formats import engine_kind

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
}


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
    return _reason(str(p), model_type_name, _mtime(p), _mtime(p / "config.json"))


@lru_cache(maxsize=512)
def _reason(path: str, type_name: str, _dir_mtime: int, _cfg_mtime: int) -> str | None:
    from .model_discovery import weights_complete

    p = Path(path)
    if not p.is_dir():
        # a repository id (not yet downloaded) is not a directory that went away
        return "missing" if p.is_absolute() else None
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
            out.update({name: copies[0][0] for name, _ in copies[1:]})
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
