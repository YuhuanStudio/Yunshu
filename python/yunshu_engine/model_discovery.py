"""Model discovery — auto-discovers models from disk with modality detection.

scans model directories, detects modality from config.json,
estimates memory usage, and returns structured DiscoveredModel entries.

Uses dynamic detection: delegates to model_manager._detect_model_type()
which uses mlx-lm importlib probing for 0-day support.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

logger = logging.getLogger(__name__)

ModelType = Literal[
    "llm", "vlm", "audio_tts", "audio_stt", "image_gen", "ocr", "sts", "video"
]
EngineType = Literal["batched", "vlm", "audio", "image", "decision"]


@dataclass
class DiscoveredModel:
    model_id: str
    model_path: str
    model_type: ModelType
    engine_type: EngineType
    estimated_size: int
    config_model_type: str = ""


def detect_model_type(model_path: Path) -> ModelType:
    """Detect model type using model_manager's dynamic detection."""
    from .arch.formats import engine_kind

    return cast(
        "ModelType",
        engine_kind.DISCOVERY_KIND_FOR_TYPE.get(model_type_of(model_path).name, "llm"),
    )


def model_type_of(model_path: str | Path):  # -> model_manager.ModelType
    """The server's own detection as the ``ModelType`` enum (the one classification every caller shares)."""
    from .model_manager import _detect_model_type

    return _detect_model_type(str(model_path))


def model_type_name(model_path: Path) -> str:
    """The server's own detection as a ModelType name ("LLM", "VLM", ...), "UNKNOWN" when it fails on an odd folder."""
    try:
        return cast("str", model_type_of(model_path).name)
    except Exception:  # noqa: BLE001 - listing must not fail on one odd folder
        logger.debug("type detection failed for %s", model_path, exc_info=True)
        return "UNKNOWN"


def _weights_missing(path: Path) -> bool:
    """A sharded checkpoint whose index lists shards none of which are on disk: a config-only (metadata) download, not
    a model. Listed as one it showed in the console as a 0 GB model that cannot load (12-15: Qwen4-35B-A3B-meta)."""
    index = path / "model.safetensors.index.json"
    if not index.exists():
        return False
    try:
        shards = set(json.loads(index.read_text()).get("weight_map", {}).values())
    except (OSError, ValueError, AttributeError):
        return False
    return bool(shards) and not any((path / s).exists() for s in shards)


#: the folders of a picture model that ``mflux-save`` writes with nothing at its root
_PICTURE_PARTS = ("text_encoder", "transformer", "vae")


def _is_picture_folder(path: Path) -> bool:
    """Whether ``path`` is such a folder, finished or not: discovery and the completeness check both ask here, so
    its parts are never listed as models of their own."""
    if (path / "config.json").exists() or (path / "model_index.json").exists():
        return False
    return any(
        any((path / part).glob("*.safetensors"))
        or (path / part / "model.safetensors.index.json").exists()
        for part in _PICTURE_PARTS
    )


def _picture_folder_complete(path: Path) -> tuple[bool, str]:
    """Every part with all the shards its index names, a tokenizer, and nothing half downloaded."""
    from .arch.formats.picture_families import family_for_path

    declared = family_for_path(path)
    if declared is not None and declared.driver == "native":
        return declared.complete(path)
    partial = path / ".cache" / "huggingface" / "download"
    if partial.is_dir() and any(partial.rglob("*.incomplete")):
        return False, "interrupted download"
    for part in _PICTURE_PARTS:
        folder = path / part
        index = folder / "model.safetensors.index.json"
        if index.exists():
            try:
                shards = set(json.loads(index.read_text())["weight_map"].values())
            except (OSError, ValueError, KeyError, AttributeError):
                return False, f"unreadable {part}/model.safetensors.index.json"
            missing = [n for n in shards if not (folder / n).exists()]
            if missing:
                return False, f"{len(missing)} weight shard(s) missing in {part}/"
        elif not any(folder.glob("*.safetensors")):
            return False, f"no weights in {part}/"
    if not any((path / "tokenizer").glob("*")):
        return False, "no tokenizer/"
    return True, "complete"


def is_model_dir(path: Path) -> bool:
    return (
        (path / "config.json").exists()
        or (path / "model_index.json").exists()
        or any(path.glob("*.safetensors"))
        or (_is_picture_folder(path) and _picture_folder_complete(path)[0])
    )


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def scan_models_dir(
    base: Path, *, detect_types: bool = True, detect=None
) -> list[dict]:
    """Model folders directly under ``base`` or one level down (``org/name``), the layout multi-model discovery reads.

    ``detect`` (path -> type name) is the type probe; default ``model_type_name``."""
    detect = detect or model_type_name
    found: list[Path] = []
    if base.is_dir():
        for sub in sorted(base.iterdir()):
            if not sub.is_dir() or sub.name.startswith("."):
                continue
            if is_model_dir(sub):
                found.append(sub)
                continue
            if _is_picture_folder(sub):  # unfinished: not its parts either
                continue
            found.extend(
                c
                for c in sorted(sub.iterdir())
                if c.is_dir() and not c.name.startswith(".") and is_model_dir(c)
            )
    return [
        {
            "name": str(p.relative_to(base)),
            "path": str(p),
            "type": detect(p) if detect_types else "UNKNOWN",
            "size": dir_size(p),
            "source": "models-dir",
        }
        for p in found
    ]


def scan_hf_cache(detect=None) -> list[dict]:
    """Model repos in the Hugging Face cache that have a config and weights (what ``yunshu serve -m <repo id>``
    loads without downloading)."""
    detect = detect or model_type_name
    return [
        {
            "name": repo_id,
            "path": str(snapshot),
            "type": detect(snapshot),
            "size": size,
            "source": "hf-cache",
        }
        for repo_id, snapshot, size in hf_cache_snapshots()
    ]


def scan_local(models_dir: Path, *, hf_cache: bool = True) -> list[dict]:
    """What is on this machine, one row for each name: the models directory's copy stands for the name when the
    Hugging Face cache holds it too."""
    rows = scan_models_dir(models_dir) + (scan_hf_cache() if hf_cache else [])
    by_name: dict[str, dict] = {}
    for row in rows:
        by_name.setdefault(row["name"], row)
    return list(by_name.values())


def hf_cached_snapshot(repo_id: str) -> Path | None:
    """The Hugging Face cache snapshot directory of ``repo_id``, or None when it is not cached."""
    for m in scan_hf_cache():
        if m["name"] == repo_id:
            return Path(m["path"])
    return None


def weights_complete(path: Path) -> tuple[bool, str]:
    """Is the model folder a finished download? Returns (complete, reason)."""
    if not path.is_dir():
        return False, "missing"
    from .arch.formats.picture_families import family_for_path

    declared = family_for_path(path)
    if declared is not None and declared.driver == "native":
        return declared.complete(path)
    if (path / "model_index.json").exists():
        partial = path / ".cache" / "huggingface" / "download"
        if partial.is_dir() and any(partial.rglob("*.incomplete")):
            return False, "interrupted download"
        return True, "diffusers pipeline"
    if _is_picture_folder(path):
        return _picture_folder_complete(path)
    if not (path / "config.json").exists():
        return False, "no config.json"
    partial = path / ".cache" / "huggingface" / "download"
    if partial.is_dir() and any(partial.rglob("*.incomplete")):
        return False, "interrupted download"
    index = path / "model.safetensors.index.json"
    if index.exists():
        try:
            shards = set(json.loads(index.read_text())["weight_map"].values())
        except (OSError, ValueError, KeyError):
            return False, "unreadable model.safetensors.index.json"
        missing = sorted(s for s in shards if not (path / s).exists())
        if missing:
            return False, f"{len(missing)} weight shard(s) missing"
        return True, "complete"
    if any(path.glob("*.safetensors")) or any(path.glob("*.npz")):
        return True, "complete"
    return False, "no *.safetensors weights"


def estimate_model_size(model_path: Path) -> int:
    total = 0
    for f in model_path.glob("*.safetensors"):
        total += f.stat().st_size
    if total == 0:  # mlx-audio checkpoints (whisper) ship one weights.npz
        for f in model_path.glob("*.npz"):
            total += f.stat().st_size
    if total == 0:
        for f in model_path.glob("*.bin"):
            total += f.stat().st_size
    if total == 0:
        for f in model_path.glob("**/*.safetensors"):
            total += f.stat().st_size
    # 1.10x covers MLX module overhead + activation scratch at moderate seq
    # lengths. KV-cache headroom is added separately by ModelManager via
    # kv_reserve_ratio. The old 1.8x double-counted KV and rejected loads
    # that actually fit (e.g. 20GB 4-bit model needs ~22GB, not 36GB).
    return int(total * 1.10)


def _is_model_dir(path: Path) -> bool:
    if _weights_missing(path):
        return False
    return (
        (path / "config.json").exists()
        or any(path.glob("*.safetensors"))
        or (path / "model_index.json").exists()
        or (_is_picture_folder(path) and _picture_folder_complete(path)[0])
    )


def _engine_for_type(mt: ModelType) -> EngineType:
    table: dict[str, EngineType] = {
        "llm": "batched",
        "vlm": "vlm",
        "audio_tts": "audio",
        "audio_stt": "audio",
        "image_gen": "image",
        "ocr": "vlm",
        "sts": "audio",
        "video": "vlm",
        "decision": "decision",
    }
    return table.get(mt, "batched")


def discover_models(model_dir: Path) -> dict[str, DiscoveredModel]:
    """Scan directory for models, auto-detecting modality type."""
    if not model_dir.exists():
        raise ValueError(f"Model directory does not exist: {model_dir}")

    models: dict[str, DiscoveredModel] = {}

    for subdir in sorted(model_dir.iterdir()):
        if not subdir.is_dir() or subdir.name.startswith("."):
            continue

        if _is_model_dir(subdir):
            _register(models, subdir)
        elif not ((subdir / "model_index.json").exists() or _is_picture_folder(subdir)):
            # Only recurse into non-diffusion directories
            for child in sorted(subdir.iterdir()):
                if (
                    child.is_dir()
                    and not child.name.startswith(".")
                    and _is_model_dir(child)
                ):
                    _register(models, child)

    if not models and _is_model_dir(model_dir):
        _register(models, model_dir)

    return models


def hf_cache_snapshots() -> list[tuple[str, Path, int]]:
    """Model repos in the Hugging Face cache that can load without a download:
    ``(repo_id, snapshot_path, size_on_disk)``, newest complete revision per
    repo (a ``config.json`` with weights, or a whole picture folder)."""
    try:
        from huggingface_hub import scan_cache_dir

        cache = scan_cache_dir()
    except Exception:  # noqa: BLE001 - no cache yet, or an unreadable one
        logger.debug("Hugging Face cache scan failed", exc_info=True)
        return []
    out = []
    for repo in sorted(cache.repos, key=lambda r: r.repo_id):
        if repo.repo_type != "model":
            continue
        picked = False
        for rev in sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True):
            names = {f.file_name for f in rev.files}
            weights = any(
                n.endswith(".safetensors") or n == "weights.npz" for n in names
            )
            snap = Path(rev.snapshot_path)
            # a picture model saved by mflux has nothing at its root: the folder rule of the models dir decides
            if weights and (
                "config.json" in names
                or (_is_picture_folder(snap) and _picture_folder_complete(snap)[0])
            ):
                if not snap.is_dir():
                    logger.log(
                        logging.INFO if "DFlash" in repo.repo_id else logging.DEBUG,
                        "Hugging Face cache: %s revision %s skipped, its snapshot directory %s does not exist",
                        repo.repo_id,
                        rev.commit_hash[:8],
                        snap,
                    )
                    continue
                out.append((repo.repo_id, snap, rev.size_on_disk))
                picked = True
                break
        if not picked:
            logger.log(
                logging.INFO if "DFlash" in repo.repo_id else logging.DEBUG,
                "Hugging Face cache: %s skipped, no complete revision (config.json with weights, or a whole picture folder)",
                repo.repo_id,
            )
    return out


def hf_repo_id_for(path: str | Path | None) -> str | None:
    """``org/name`` for a snapshot directory inside the Hugging Face cache
    (``.../models--org--name/snapshots/<revision>``), else None."""
    if not path:
        return None
    parts = Path(path).parts
    for i, part in enumerate(parts[:-2]):
        if part.startswith("models--") and parts[i + 1] == "snapshots":
            org, sep, name = part[len("models--") :].partition("--")
            return f"{org}/{name}" if sep and org and name else None
    return None


def folder_name(path: str | Path) -> str:
    """The model's name as its folder says it: a Hugging Face snapshot folder is named by a commit hash, so there it
    is the repository's name."""
    repo = hf_repo_id_for(path)
    return repo.split("/", 1)[1] if repo else Path(path).name


def discover_hf_cache_models(
    models: dict[str, DiscoveredModel],
) -> dict[str, DiscoveredModel]:
    """Add Hugging Face cache models to ``models`` (already-discovered entries
    win; a clashing short name is registered as ``org/name``)."""
    taken = {m.model_path for m in models.values()}
    for repo_id, snapshot, _size in hf_cache_snapshots():
        if str(snapshot) in taken:
            continue
        org, _, name = repo_id.rpartition("/")
        _register(models, snapshot, name=name, org=org or None)
    return models


def _replacing(ref: str, models_dir: Path) -> str | None:
    """The folder that stands for a former packing named by ``ref`` (a name or its old path), when it is on disk and
    the old one is gone or is the former packing."""
    from .model_offer import REPLACED, packed_by_yunshu

    old = Path(ref).expanduser()
    new = REPLACED.get(old.name.lower())
    if new is None:
        return None
    if not old.is_dir():
        old = models_dir / old.name
    if old.is_dir() and not packed_by_yunshu(old):
        return None
    for cand in (old.parent / new, models_dir / new):
        if cand.is_dir() and _is_model_dir(cand):
            return str(cand)
    return None


def resolve_model_ref(ref: str | None, models_dir: Path | None = None) -> str | None:
    """A local directory for a model reference, when one is on disk.

    ``ref`` may be a path, a name under the models directory (``name`` or
    ``org/name``, the layout ``yunshu pull`` writes), or a Hugging Face repo id
    already in the Hugging Face cache. Returns that directory, or ``ref``
    unchanged when nothing local matches (the loader then downloads it).
    """
    if not ref:
        return ref
    if models_dir is None:
        from .paths import models_dir as _models_dir

        models_dir = _models_dir()
    if stands_in := _replacing(ref, models_dir):
        return stands_in
    p = Path(ref).expanduser()
    if p.exists():
        return str(p)
    if ref.startswith(("/", ".", "~")):
        return ref
    for cand in (models_dir / ref, models_dir / ref.rsplit("/", 1)[-1]):
        if cand.is_dir() and _is_model_dir(cand):
            return str(cand)
    if ref.count("/") == 1:
        try:
            from huggingface_hub import try_to_load_from_cache

            config = try_to_load_from_cache(ref, "config.json")
        except Exception:  # noqa: BLE001 - not a valid repo id / no cache
            config = None
        if isinstance(config, str):
            snapshot = Path(config).parent
            if any(snapshot.glob("*.safetensors")):
                return str(snapshot)
    return ref


def _register(
    models: dict[str, DiscoveredModel],
    model_dir: Path,
    name: str | None = None,
    org: str | None = None,
) -> None:
    try:
        mt = detect_model_type(model_dir)
        size = estimate_model_size(model_dir)

        config_model_type = ""
        try:
            with open(model_dir / "config.json") as f:
                config_model_type = json.load(f).get("model_type", "")
        except Exception:
            logger.debug("model config.json read failed", exc_info=True)

        # Use model_dir.name as the key, but disambiguate if a different
        # model with the same name was already registered (e.g. same model
        # name under different org directories like mlx-community/Qwen2.5
        # vs custom-org/Qwen2.5).  The existing entry wins (first-found).
        base_name = name or model_dir.name
        key = base_name
        if key in models:
            existing_path = models[key].model_path
            if existing_path != str(model_dir):
                # Collision: disambiguate with parent directory prefix
                parent_name = org or model_dir.parent.name
                key = f"{parent_name}/{base_name}"
                logger.warning(
                    "Model name collision: '%s' from %s shadows %s, "
                    "using disambiguated key '%s'",
                    model_dir.name,
                    existing_path,
                    model_dir,
                    key,
                )

        models[key] = DiscoveredModel(
            model_id=base_name,
            model_path=str(model_dir),
            model_type=mt,
            engine_type=_engine_for_type(mt),
            estimated_size=size,
            config_model_type=config_model_type,
        )
        logger.info(
            "Discovered: %s (type=%s, engine=%s, size=%.2fGB)",
            key,
            mt,
            _engine_for_type(mt),
            size / 1024**3,
        )
    except Exception as e:
        logger.error(
            "Failed to discover model %s: %s", model_dir.name, e, exc_info=True
        )
