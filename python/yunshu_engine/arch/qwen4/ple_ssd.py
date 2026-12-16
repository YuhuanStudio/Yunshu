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

import contextlib
import hashlib
import json
import logging
import os
import time
from pathlib import Path

from yunshu_engine import paths, settings
from yunshu_engine.arch.qwen4.family import is_qwen4_family, qwen4_first_module
from yunshu_engine.arch.qwen4.ple_format import BF16, FP8, NONE, detect
from yunshu_engine.model_card import _safetensors_header

logger = logging.getLogger(__name__)

# mlx_vlm.models.qwen4_exp.ple_storage.PLE_MARKER: the n-gram table shards
PLE_MARKER = ".ple.ple_embedding.ngram_embedding.shards."
# every tensor of the table, in any layout (affine shards, bf16 shards, FP8 shard_N and weight_scale)
PLE_GROUP = ".ple.ple_embedding.ngram_embedding."


def _weight_map(model_path: Path) -> dict:
    """The checkpoint's key→file map: the index when it exists, else the single
    file's header — a one-file Qwen4-Exp pack has no index (omlx f0861689).
    The header read is bounded (model_card._safetensors_header): a malformed
    single file stays unsupported instead of raising MemoryError. Raises
    FileNotFoundError when the pack has neither file."""
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        return json.loads(index_path.read_text()).get("weight_map") or {}
    single = model_path / "model.safetensors"
    if single.is_file():
        header = _safetensors_header(single)
        return {k: single.name for k in header if k != "__metadata__"}
    raise FileNotFoundError(f"no safetensors index or single file in {model_path}")


def _fingerprint_file(model_path: Path) -> Path:
    """The file the cache key fingerprints: the index when it exists, else the
    single weights file (a one-file pack's identity is that file)."""
    index_path = model_path / "model.safetensors.index.json"
    return index_path if index_path.is_file() else model_path / "model.safetensors"


def _cache_key(model_path: Path) -> str:
    st = _fingerprint_file(model_path).stat()
    raw = f"{model_path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _builder_target(model_path: Path, key: str) -> Path:
    """The directory the upstream manifest builders read.

    build_quantized_ple_manifest / materialize_interleaved_ple_store read
    model.safetensors.index.json unconditionally (mlx-vlm ple_storage); a
    one-file checkpoint gets an indexed VIEW under the cache key — symlinked
    config.json + model.safetensors and a synthesized weight_map of the single
    file's header — so no payload is copied and the checkpoint directory stays
    untouched (omlx f0861689). The manifest's source_root then points back
    into the cache; rows_manifest_for retargets it at the real checkpoint."""
    if (model_path / "model.safetensors.index.json").is_file():
        return model_path
    view = paths.home() / "cache" / "ple" / key / "view"
    view.mkdir(parents=True, exist_ok=True)
    index = view / "model.safetensors.index.json"
    if not index.exists():
        partial_index = index.with_name(f"{index.name}.{os.getpid()}.partial")
        partial_index.write_text(json.dumps({"weight_map": _weight_map(model_path)}))
        os.replace(partial_index, index)
    for name in ("config.json", "model.safetensors"):
        link = view / name
        if link.is_symlink() and not link.exists():
            link.unlink()  # a broken link from a build whose source moved
        if not link.exists():
            # a concurrent build may win the race; the link is identical
            with contextlib.suppress(FileExistsError):
                link.symlink_to(model_path / name)
    return view


def manifest_for(model_path: Path) -> Path:
    """Build (once) and return the row manifest for ``model_path``'s PLE table."""
    model_path = Path(model_path)
    key = _cache_key(model_path)
    target = paths.home() / "cache" / "ple" / key / "ple-store.json"
    if target.exists():
        return target
    ple_storage = qwen4_first_module("ple_storage")
    if ple_storage is None:
        raise ImportError("no Qwen4 ple_storage module")
    build_quantized_ple_manifest = ple_storage.build_quantized_ple_manifest

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"ple-store.{os.getpid()}.partial.json")
    build_quantized_ple_manifest(_builder_target(model_path, key), partial)
    os.replace(partial, target)  # an interrupted build never leaves a manifest behind
    return target


def rows_dir_for(model_path: Path) -> Path:
    """The directory holding the repacked PLE table for ``model_path`` (one per checkpoint)."""
    root = settings.get("YUNSHU_PLE_ROWS_DIR")
    base = Path(root) if root else paths.home() / "cache" / "ple"
    return base / _cache_key(model_path)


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


# What the host holds without paging other apps out. Measured 2026-12-05 on Flash-Next oQ2.5e (77 GiB checkpoint, M5 Max 128 GiB,
# macOS footprint sampled once a second): the resident table peaks at 88 GiB (69 % of RAM: the load-time prefill workspace probe
# adds about 8 GiB over the 81 GiB steady set) and the host pages 26-38 GiB out; the table read from SSD peaks near 51 GiB, and
# oMLX at 80 GiB (63 %) pages nothing. Speed: SSD rows -1.3 % (3 interleaved rounds).
class Tune:
    RESIDENT_PEAK_SHARE = 0.65
    PROBE_PEAK_BYTES = (
        8 << 30
    )  # the load-time prefill workspace probe's transient above the steady set


def paging_free(weights: int, total: int) -> bool:
    """Whether a resident set of ``weights`` bytes (the table included) peaks at no more than ``Tune.RESIDENT_PEAK_SHARE`` of ``total``."""
    return weights + Tune.PROBE_PEAK_BYTES <= Tune.RESIDENT_PEAK_SHARE * total


def resident_fit(model_path: Path, config: dict | None) -> tuple[bool, str]:
    """Whether the n-gram table can load resident with room to spare: the checkpoint's weights (the table included), the
    stacked-table load peak, one prompt of the planned context, the working set and the OS reserve fit the memory gate's limit
    with every routed expert resident (``plan_resident`` share 0), and the host has that much free right now."""
    if not settings.get("YUNSHU_MEMORY_ADMISSION"):
        return False, "memory admission is off"
    try:
        import mlx.core as mx

        from yunshu_engine.apc_manager import auto_memory_gb
        from yunshu_engine.arch.qwen4.ple_device import GROUPS
        from yunshu_engine.expert_stream import experts_total, layer_expert_bytes
        from yunshu_engine.memory_admission import (
            GIB,
            MIN_CONTEXT_TOKENS,
            available_bytes,
            default_reserve_bytes,
            outside_metal_bytes,
            plan_resident,
            total_memory_bytes,
            weights_bytes_on_disk,
        )

        model_path = Path(model_path)
        total = total_memory_bytes()
        table = ple_payload_bytes(model_path)
        if not table:
            return False, "no PLE table in the checkpoint's headers"
        peak = (
            table // GROUPS
        )  # the stacked table's load peak: one group above its own size
        # the table is external while the choice is still open (registry.external_bytes_read asks for the SSD choice), so the
        # resident set is the rest of the weights plus the table
        weights = weights_bytes_on_disk(model_path) + table
        if not paging_free(weights, total):
            return False, (
                f"the resident set would peak at {(weights + Tune.PROBE_PEAK_BYTES) / GIB:.1f} GiB of {total / GIB:.0f} GiB RAM "
                f"(above {Tune.RESIDENT_PEAK_SHARE:.0%}: the host pages other apps out)"
            )
        reserve_gb = settings.get("YUNSHU_MEMORY_RESERVE_GB")
        reserve = (
            int(float(reserve_gb) * GIB)
            if reserve_gb is not None
            else default_reserve_bytes(total)
        )
        apc = settings.get("YUNSHU_APC_MEMORY_GB")
        apc_gb = float(apc) if apc is not None else auto_memory_gb(total, weights)
        experts = experts_total(model_path)
        plan = plan_resident(
            config or {},
            weights_bytes=weights + peak,
            apc_bytes=int(apc_gb * GIB),
            experts_bytes=experts,
            total_bytes=total,
            working_set=int(
                mx.device_info().get("max_recommended_working_set_size") or 0
            )
            or None,
            ceiling_gb=settings.get("YUNSHU_MAX_MEMORY_GB"),
            reserve_bytes=reserve,
            context_tokens=int(settings.get("YUNSHU_ESTREAM_CONTEXT_TOKENS"))
            or MIN_CONTEXT_TOKENS,
            outside_bytes=outside_metal_bytes(
                weights, experts, layer_expert_bytes(model_path)
            ),
        )
        if plan.share > 0:
            return (
                False,
                f"the budget does not hold the resident table: {plan.describe()}",
            )
        free = available_bytes()
        if free is not None and free < table + peak + reserve:
            return False, (
                f"the host has {free / GIB:.1f} GiB free, the table needs {(table + peak) / GIB:.1f} GiB "
                f"and the reserve {reserve / GIB:.1f} GiB"
            )
        return True, f"{(table + peak) / GIB:.1f} GiB fit the memory budget"
    except Exception as exc:  # noqa: BLE001 - an unknown budget keeps the SSD table
        return False, f"memory budget unreadable ({type(exc).__name__})"


def effective_storage(model_path: Path, config: dict | None = None) -> tuple[str, str]:
    """``(storage, why)`` for a Flash-Next pack: ``YUNSHU_PLE_STORAGE`` when set, else ``memory`` when the resident table
    fits the memory budget with room to spare (lossless, trades RAM for speed: the lookup needs no host read, see
    ``ple_device``), else ``ssd-rows`` when a matching repack exists (``yunshu prepare``) and ``ssd`` otherwise."""
    setting = settings.get("YUNSHU_PLE_STORAGE")
    if setting != "auto":
        return setting, "YUNSHU_PLE_STORAGE"
    if (
        config is not None
    ):  # the load decision: `yunshu prepare` and the tests ask without a config and get the SSD choice
        fits, reason = resident_fit(Path(model_path), config)
        if fits:
            return "memory", f"auto: resident, {reason}"
        logger.info("Qwen4 PLE: the table stays off the resident set (%s)", reason)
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


def _retarget_rows_source(partial: Path, model_path: Path, target: Path) -> None:
    """Point the rows manifest's source_root at the real checkpoint.

    materialize records the directory it was given — for a one-file pack that is
    the indexed VIEW under the cache key — and prepared_manifest rejects a
    manifest whose source is not this pack. The interleaved loader reads only
    the data file beside the manifest, so the field is provenance: name the
    checkpoint the rows were built from. For an indexed pack the value is
    unchanged (materialize was given the checkpoint itself)."""
    manifest = json.loads(partial.read_text())
    manifest["source_root"] = os.path.relpath(model_path.resolve(), target.parent)
    partial.write_text(json.dumps(manifest, indent=2) + "\n")


def rows_manifest_for(model_path: Path) -> Path:
    """Build (once) and return the manifest of the repacked one-record-per-row PLE table
    (``interleaved_q4``) for ``model_path``; its data file sits beside it."""
    model_path = Path(model_path)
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
        _builder_target(model_path, _cache_key(model_path)),
        partial,
        data_file=data.name,
    )
    _retarget_rows_source(partial, model_path, target)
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
    try:
        weight_map = _weight_map(model_path)
    except FileNotFoundError:
        return NONE
    relevant = {k: f for k, f in weight_map.items() if PLE_GROUP in k}
    dtypes: dict[str, str] = {}
    shapes: dict[str, list[int]] = {}
    for file_name in sorted(set(relevant.values())):
        header = _safetensors_header(model_path / file_name)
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
    try:
        weight_map = _weight_map(model_path)
    except FileNotFoundError:
        return False
    if not any(PLE_MARKER in key for key in weight_map):
        return False
    storage, why = effective_storage(model_path, config)
    if storage == "memory":
        logger.info(
            "Qwen4 PLE: n-gram table storage memory (%s); YUNSHU_PLE_STORAGE=ssd reads it from the checkpoint's files instead",
            why,
        )
        return False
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
        weight_map = _weight_map(model_path)
    except (OSError, ValueError, KeyError):
        return False
    return any(PLE_MARKER in key for key in weight_map)


def ple_payload_bytes(model_path) -> int:
    """Bytes of the PLE table in the pack's safetensors files, from the headers alone."""
    model_path = Path(model_path)
    try:
        weight_map = _weight_map(model_path)
        total = 0
        for file_name in sorted({f for k, f in weight_map.items() if PLE_MARKER in k}):
            header = _safetensors_header(model_path / file_name)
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
