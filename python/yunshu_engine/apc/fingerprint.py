"""Identity of a checkpoint for persisted KV / recurrent states.

A cached state is only valid for the exact model that produced it. Naming the
cache directory by model name or path is not enough: weights replaced in place
(re-quantized, fine-tuned, a new revision downloaded over the old one), an edited
``config.json``, a different tokenizer / chat template, a LoRA adapter, or a change
of the cache's own layout all yield different states under the same name.

``checkpoint_fingerprint`` folds all of those into one short hex digest used as (part
of) the on-disk namespace, so any change simply selects a new, empty namespace.
Nothing here reads weight tensors: files are identified by name, size and mtime
(``st_mtime_ns``); the small JSON / template files that define behaviour are hashed
by content.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

# Bump when the layout or meaning of persisted states changes: every older namespace
# stops matching and is never read back.
FORMAT_VERSION = 1

# Small files whose content (not mtime) defines behaviour.
_CONTENT_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "chat_template.json",
    "chat_template.jinja",
    "added_tokens.json",
    "model.safetensors.index.json",
)
# Larger files identified by name, size and mtime.
_STAT_GLOBS = (
    "*.safetensors",
    "tokenizer.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
)
_CONTENT_MAX_BYTES = 4 << 20


def _update_file(h: Any, tag: str, path: Path, *, content: bool) -> None:
    try:
        st = path.stat()
    except OSError:
        h.update(f"|{tag}:missing".encode())
        return
    if content and st.st_size <= _CONTENT_MAX_BYTES:
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        except OSError:
            digest = "unreadable"
        h.update(f"|{tag}:{st.st_size}:{digest}".encode())
    else:
        h.update(f"|{tag}:{st.st_size}:{st.st_mtime_ns}".encode())


def _update_tree(h: Any, label: str, root: Path) -> None:
    """Identity of a directory (an adapter): every regular file's name, size, mtime."""
    h.update(f"|{label}".encode())
    if root.is_file():
        _update_file(h, root.name, root, content=root.suffix == ".json")
        return
    try:
        files = sorted(p for p in root.rglob("*") if p.is_file())
    except OSError:
        files = []
    for p in files:
        _update_file(
            h, str(p.relative_to(root)), p, content=p.suffix in (".json", ".jinja")
        )


# The runtime whose kernels and model code computed a persisted K/V: a state written by another build may differ by rounding
# (or more), so it is never read back.
_RUNTIME_PACKAGES = ("mlx", "mlx-vlm")


def _installed(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def _int8_qmm_on(value: str | None) -> bool:
    """MLX reads MLX_ENABLE_INT8_QMM as an integer; unset is off (the default of the required MLX)."""
    try:
        return int(value or 0) != 0
    except ValueError:
        return False


def arithmetic_extra(
    setting: Callable[[str], Any], environ: Mapping[str, str]
) -> dict[str, Any]:
    """The runtime versions, always, and every option that changes K/V values without changing the checkpoint,
    only while it is on (the default key does not move for them). ``setting`` is ``settings.get``."""
    extra: dict[str, Any] = {
        name.replace("-", "_"): _installed(name) for name in _RUNTIME_PACKAGES
    }
    if _int8_qmm_on(environ.get("MLX_ENABLE_INT8_QMM")):
        extra["int8_qmm"] = 1
    quant = str(setting("YUNSHU_QUANT_MODE") or "")
    if quant:
        extra["quant_mode"] = quant
        extra["quant_config"] = str(setting("YUNSHU_QUANT_CONFIG") or "")
    decode_quant = str(setting("YUNSHU_DECODE_ATTN_QUANT") or "off")
    if decode_quant != "off":
        extra["decode_attn_quant"] = decode_quant
    warm = str(setting("YUNSHU_APC_WARM") or "off")
    if warm in ("int8", "int4"):
        # a lossy warm restore can be extended and written back to the SSD under the run's namespace
        extra["apc_warm"] = warm
    if float(setting("YUNSHU_ESTREAM_PRUNE_COVERAGE") or 0) > 0:
        extra["estream_prune_criterion"] = str(
            setting("YUNSHU_ESTREAM_PRUNE_CRITERION")
        )
    return extra


def checkpoint_fingerprint(
    model_path: str | Path,
    *,
    adapter_paths: tuple[str | Path, ...] = (),
    extra: Mapping[str, Any] | None = None,
    digest_size: int = 8,
) -> str:
    """Hex digest identifying the checkpoint at ``model_path`` and its cache layout.

    Covers: path, weight files (name, size, mtime), config / tokenizer / template /
    preprocessor contents, adapter files, ``extra`` (KV precision, cache layout tags,
    anything the caller's persisted format depends on) and ``FORMAT_VERSION``.
    A path that is not a local directory (a hub id) is identified by the string alone
    plus ``extra``.
    """
    h = hashlib.sha256(f"yunshu-kv-fingerprint:{FORMAT_VERSION}".encode())
    h.update(f"|path:{model_path}".encode())
    root = Path(str(model_path)).expanduser()
    if root.is_dir():
        seen: set[str] = set()
        for pattern in _STAT_GLOBS:
            for p in sorted(root.glob(pattern)):
                if p.name not in seen:
                    seen.add(p.name)
                    _update_file(h, p.name, p, content=False)
        for name in _CONTENT_FILES:
            if name not in seen and (root / name).exists():
                seen.add(name)
                _update_file(h, name, root / name, content=True)
    for adapter in adapter_paths:
        _update_tree(h, "adapter", Path(str(adapter)).expanduser())
    if extra:
        h.update(b"|extra:" + json.dumps(extra, sort_keys=True, default=str).encode())
    return h.hexdigest()[: 2 * digest_size]
