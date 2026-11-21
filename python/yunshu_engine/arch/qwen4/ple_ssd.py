"""Serve a Qwen3.8-Flash-Next (qwen4_exp) n-gram embedding (PLE) table from the checkpoint files.

The PLE table is ~30 GB (29.8 GiB on Jundot oQ2.5e), and a token touches only a few dozen of its
rows. Loaded like any weight, it sits in memory where macOS compresses the untouched pages (that
was the 30 GB "swap" every Flash-Next job showed), pushing the oQ3e pack against Metal's working set.
mlx-vlm can read the table row by row from the safetensors files instead
(``text_config.ple_storage``, ``QuantizedMMapNGramEmbedding``); until now that needed a hand-built
model view (``scripts/research/flashnext80_prepare_view.py``).

``external_ple`` does the same at load time without touching the model directory: it builds the row
manifest once under ``~/.yunshu/cache/ple/<key>/`` (byte offsets into the pack's own shards; no
payload is copied), points ``ple_storage`` at it and drops the table from the quantization map; the
loader then skips the table's tensors. The rows read are byte-identical, so output is unchanged.
A pack that already declares ``ple_storage`` (a prepared view) is used as it is.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

from yunshu_engine import paths, settings
from yunshu_engine.arch.qwen4.family import is_qwen4_family, qwen4_first_module
from yunshu_engine.arch.qwen4.ple_format import BF16, FP8, NONE, detect

logger = logging.getLogger(__name__)

# mlx_vlm.models.qwen4_exp.ple_storage.PLE_MARKER: the n-gram table shards
PLE_MARKER = ".ple.ple_embedding.ngram_embedding.shards."
# every tensor of the table, in any layout (affine shards, bf16 shards, FP8 shard_N and weight_scale)
PLE_GROUP = ".ple.ple_embedding.ngram_embedding."


def _cache_key(model_path: Path, index_path: Path) -> str:
    st = index_path.stat()
    raw = f"{model_path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def manifest_for(model_path: Path) -> Path:
    """Build (once) and return the row manifest for ``model_path``'s PLE table."""
    index_path = model_path / "model.safetensors.index.json"
    target = (
        paths.home()
        / "cache"
        / "ple"
        / _cache_key(model_path, index_path)
        / "ple-store.json"
    )
    if target.exists():
        return target
    ple_storage = qwen4_first_module("ple_storage")
    if ple_storage is None:
        raise ImportError("no Qwen4 ple_storage module")
    build_quantized_ple_manifest = ple_storage.build_quantized_ple_manifest

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"ple-store.{os.getpid()}.partial.json")
    build_quantized_ple_manifest(model_path, partial)
    os.replace(partial, target)  # an interrupted build never leaves a manifest behind
    return target


def rows_dir_for(model_path: Path) -> Path:
    """The directory holding the repacked PLE table for ``model_path`` (one per checkpoint)."""
    root = settings.get("YUNSHU_PLE_ROWS_DIR")
    base = Path(root) if root else paths.home() / "cache" / "ple"
    return base / _cache_key(model_path, model_path / "model.safetensors.index.json")


def prepared_manifest(model_path: Path) -> Path | None:
    """The manifest of a finished, matching repack of ``model_path``'s PLE table, else None.

    Matching: the directory key fingerprints the checkpoint (path, index size and mtime), the
    manifest must name this checkpoint as its source, and the data file must have exactly the
    size the manifest implies (a torn or foreign file is never used)."""
    model_path = Path(model_path)
    try:
        target = rows_dir_for(model_path) / "ple-rows.json"
        manifest = json.loads(target.read_text())
        if manifest.get("layout") != "interleaved_q4":
            return None
        source = (target.parent / manifest["source_root"]).resolve()
        if source != model_path.resolve():
            return None
        data = target.parent / manifest["data_file"]
        if data.stat().st_size != int(manifest["row_count"]) * int(
            manifest["row_stride"]
        ):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return target


def effective_storage(model_path: Path) -> tuple[str, str]:
    """``(storage, why)`` for a Flash-Next pack: ``YUNSHU_PLE_STORAGE`` when set, else
    ``ssd-rows`` when a matching repack exists (``yunshu prepare``) and ``ssd`` otherwise."""
    setting = settings.get("YUNSHU_PLE_STORAGE")
    if setting != "auto":
        return setting, "YUNSHU_PLE_STORAGE"
    if prepared_manifest(Path(model_path)) is not None:
        return "ssd-rows", "auto: prepared"
    return "ssd", "auto: not prepared"


def clear_partials(directory: Path) -> None:
    """Remove what an interrupted repack leaves: temp data files and temp manifests."""
    for stale in (
        *directory.glob(".ple-q4.rows.*.partial"),
        *directory.glob("*.partial.json"),
    ):
        stale.unlink(missing_ok=True)


def rows_manifest_for(model_path: Path) -> Path:
    """Build (once) and return the manifest of the repacked one-record-per-row PLE table
    (``interleaved_q4``) for ``model_path``; its data file sits beside it."""
    ready = prepared_manifest(model_path)
    if ready is not None:
        return ready
    target = rows_dir_for(model_path) / "ple-rows.json"
    ple_storage = qwen4_first_module("ple_storage")
    if ple_storage is None:
        raise ImportError("no Qwen4 ple_storage module")
    target.parent.mkdir(parents=True, exist_ok=True)
    clear_partials(target.parent)
    target.unlink(missing_ok=True)  # a manifest that failed validation
    partial = target.with_name(f"ple-rows.{os.getpid()}.partial.json")
    data = target.parent / "ple-q4.rows"
    if data.exists():
        data.unlink()  # a data file without its manifest is an interrupted build
    started = time.monotonic()
    logger.info("Qwen4 PLE: repacking the n-gram table into %s (one time)", data)
    ple_storage.materialize_interleaved_ple_store(
        model_path, partial, data_file=data.name
    )
    os.replace(partial, target)  # the manifest appears only after the data is complete
    logger.info(
        "Qwen4 PLE: repacked %.1f GB in %.0f s",
        data.stat().st_size / 1e9,
        time.monotonic() - started,
    )
    return target


def ple_layout(config: dict, model_path) -> str:
    """The n-gram table's layout (ple_format.detect) from the safetensors headers of the pack's PLE tensors.

    Header-only reads; raises ValueError for a layout that cannot be read exactly (checked on every
    Qwen4-family load, so a bad table never reaches the model)."""
    model_path = Path(model_path)
    index_path = model_path / "model.safetensors.index.json"
    if not index_path.exists():
        return NONE
    weight_map = json.loads(index_path.read_text()).get("weight_map") or {}
    relevant = {k: f for k, f in weight_map.items() if PLE_GROUP in k}
    dtypes: dict[str, str] = {}
    shapes: dict[str, list[int]] = {}
    for file_name in sorted(set(relevant.values())):
        with (model_path / file_name).open("rb") as fh:
            header = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        for key in relevant:
            if weight_map[key] == file_name and key in header:
                dtypes[key] = header[key]["dtype"]
                shapes[key] = header[key]["shape"]
    return detect(dtypes, config, shapes)


def external_ple(config: dict, model_path) -> bool:
    """Switch ``config`` to row-wise PLE reads from the pack's files when that applies.

    Returns True when the loader must skip the table's tensors (``is_ple_tensor``)."""
    if not is_qwen4_family(config):
        return False
    model_path = Path(model_path)
    layout = ple_layout(config, model_path)
    if layout == FP8:
        # FP8 shards are dequantized by mlx-vlm's sanitize (memory path). Row-wise reads of FP8 bytes are not
        # implemented: an explicit ssd / ssd-rows request is refused, while auto (the default) loads to memory.
        setting = settings.get("YUNSHU_PLE_STORAGE")
        if setting in ("ssd", "ssd-rows"):
            raise ValueError(
                f"Qwen4 PLE: the n-gram table is FP8 (shard_N uint8 + weight_scale); YUNSHU_PLE_STORAGE={setting} "
                "needs row-wise FP8 reads, which are not implemented. Use YUNSHU_PLE_STORAGE=auto or memory "
                "(dequantized to bf16 at load, resident in RAM)."
            )
        logger.info(
            "Qwen4 PLE: n-gram table is FP8 (shard_N uint8 + weight_scale): loaded to memory and dequantized to bf16 "
            "at load, because row-wise FP8 reads are not implemented (YUNSHU_PLE_STORAGE=%s)",
            setting,
        )
        return False
    quant_cfg = config.get("quantization") or config.get("quantization_config") or {}
    if layout == BF16 and not any(PLE_MARKER in str(k) for k in quant_cfg):
        # a bf16 table is an ordinary weight: the row-wise reader only knows the quantized layouts, so it loads to memory
        setting = settings.get("YUNSHU_PLE_STORAGE")
        if setting in ("ssd", "ssd-rows"):
            raise ValueError(
                f"Qwen4 PLE: the n-gram table is bf16; YUNSHU_PLE_STORAGE={setting} reads only the quantized (4-bit) "
                "layouts. Use YUNSHU_PLE_STORAGE=auto or memory."
            )
        logger.info(
            "Qwen4 PLE: n-gram table is bf16: loaded to memory (YUNSHU_PLE_STORAGE=%s)",
            setting,
        )
        return False
    text = config.get("text_config")
    if not isinstance(text, dict) or text.get("ple_storage"):
        return False
    if settings.get("YUNSHU_PLE_STORAGE") == "memory":
        return False
    index_path = model_path / "model.safetensors.index.json"
    if not index_path.exists():
        return False
    weight_map = json.loads(index_path.read_text()).get("weight_map") or {}
    if not any(PLE_MARKER in key for key in weight_map):
        return False
    storage, why = effective_storage(model_path)
    manifest = (
        rows_manifest_for(model_path)
        if storage == "ssd-rows"
        else manifest_for(model_path)
    )
    text["ple_storage"] = {"manifest": str(manifest), "cache_rows": 0}
    quantization = config.get("quantization")
    if isinstance(quantization, dict):
        config["quantization"] = {
            k: v for k, v in quantization.items() if PLE_MARKER not in k
        }
    logger.info(
        "Qwen4 PLE: n-gram table storage %s (%s), manifest %s; "
        "YUNSHU_PLE_STORAGE=memory loads it instead",
        storage,
        why,
        manifest,
    )
    if why == "auto: not prepared":
        logger.info(
            "Qwen4 PLE: `yunshu prepare %s` repacks the table once (about %.0f GB of disk, "
            "a few minutes) for 5-25%% faster cold first tokens; undo with --remove",
            model_path.name,
            ple_payload_bytes(model_path) / 1e9,
        )
    return True


def is_ple_tensor(key: str) -> bool:
    return PLE_MARKER in key


def is_ple_scale(key: str) -> bool:
    """The per-table scale tensor (``...ngram_embedding.weight_scale``, see ple_scale)."""
    return key.endswith(".ple.ple_embedding.ngram_embedding.weight_scale")


def has_ple_table(model_path) -> bool:
    """True for a Qwen4-family pack whose n-gram table is an ordinary weight (not a prepared view)."""
    model_path = Path(model_path)
    try:
        config = json.loads((model_path / "config.json").read_text())
        if not is_qwen4_family(config) or (config.get("text_config") or {}).get(
            "ple_storage"
        ):
            return False
        weight_map = json.loads(
            (model_path / "model.safetensors.index.json").read_text()
        )["weight_map"]
    except (OSError, ValueError, KeyError):
        return False
    return any(PLE_MARKER in key for key in weight_map)


def ple_payload_bytes(model_path) -> int:
    """Bytes of the PLE table in the pack's safetensors files, from the headers alone."""
    model_path = Path(model_path)
    try:
        weight_map = json.loads(
            (model_path / "model.safetensors.index.json").read_text()
        )["weight_map"]
        total = 0
        for file_name in sorted({f for k, f in weight_map.items() if PLE_MARKER in k}):
            with (model_path / file_name).open("rb") as fh:
                header = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
            for key, entry in header.items():
                if key != "__metadata__" and PLE_MARKER in key:
                    start, end = entry["data_offsets"]
                    total += end - start
    except (OSError, ValueError, KeyError):
        return 0
    return total


def bytes_read_from_files(model_path) -> int:
    """Bytes of the PLE table ``external_ple`` will leave on disk for this pack (0 when it does not
    apply), from the safetensors headers alone, so the load-time memory plan does not count them."""
    if settings.get("YUNSHU_PLE_STORAGE") == "memory" or not has_ple_table(model_path):
        return 0
    return ple_payload_bytes(model_path)
