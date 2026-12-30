"""Which speculative path a Qwen3.5-family model will use.

Order: ``YUNSHU_DRAFT`` (a drafter directory, or ``mtp`` to force the
checkpoint's MTP head, or ``off``), else the automatic choice declared by the serving arch (``MEASURED_DRAFT``): a per-model-type table whose every entry cites the
same-commit A/B run that decided it (DFlash2 drafter found on disk that matches the target's shape, models dir or Hugging Face cache, or the
checkpoint's MTP head). A model type with no measured entry takes the checkpoint's MTP head (``YUNSHU_MTP``); a drafter on disk is never
assumed faster. Plain decode when neither exists.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from . import settings

logger = logging.getLogger(__name__)

# The automatic choice per model type is declared by the arch that serves it (``MEASURED_DRAFT[model_type] = (choice, run)`` in
# the arch package, read through ``arch.registry.declaration``). A drafter on disk is used automatically only where an entry says "dflash".
# Add an entry only with a same-commit A/B (``yunshu-verify ab --cand-env YUNSHU_DRAFT=mtp`` with both arms on one commit) and cite its run id.
FORCE_MTP = ("mtp", "force-mtp")
FORCE_DMTP = (
    "dmtp",
    "mtp+dflash",
)  # the checkpoint head and a DFlash2 drafter together
FORCE_OFF = ("off", "none")


@dataclass(frozen=True)
class SpecChoice:
    kind: str  # "dflash" | "mtp" | "dmtp" (head and drafter together) | "none"
    drafter: str | None  # drafter directory for dflash
    reason: str
    automatic: bool = False
    measured: bool = False  # a verdict of this engine version on this device
    plain: bool = False  # the head is loaded but requests do not draft (an earlier version's verdict)


def _text_config(config: dict) -> dict:
    return config.get("text_config") or config


def _read_json(path: Path) -> dict | None:
    try:
        return cast("dict | None", json.loads(path.read_text()))
    except (OSError, ValueError):
        return None


def drafter_mismatch(cfg: dict, target_config: dict) -> str | None:
    """Why the DFlash drafter described by ``cfg`` (its config.json) was not trained for this target, or None when it fits.

    A drafter declares its target: the hidden size and vocabulary it reads, and either ``num_target_layers`` or the layers its
    ``dflash_config.target_layer_ids`` tap. A drafter that states the depth must match it; one that does not (a converted
    sglang artifact) must at least tap only layers the target has. A key a config does not carry is not compared."""
    text = _text_config(target_config)
    for key, want in (("hidden_size", "hidden_size"), ("vocab_size", "vocab_size")):
        have, need = cfg.get(key), text.get(want)
        if have is not None and need is not None and have != need:
            return f"does not match this model: drafter {key} {have} != target {want} {need}"
    depth = text.get("num_hidden_layers")
    declared = cfg.get("num_target_layers")
    if declared is not None and depth is not None and declared != depth:
        return f"does not match this model: drafter num_target_layers {declared} != target num_hidden_layers {depth}"
    taps = (cfg.get("dflash_config") or {}).get("target_layer_ids") or []
    if declared is None and depth is not None and taps and max(taps) >= depth:
        return f"does not match this model: drafter taps layer {max(taps)} but the target has {depth} layers"
    return None


def drafter_matches(drafter_dir: Path, target_config: dict) -> bool:
    """A DFlash drafter is trained for one target (see ``drafter_mismatch``)."""
    cfg = _read_json(drafter_dir / "config.json")
    if not cfg or "dflash_config" not in cfg:
        return False
    if not any(drafter_dir.glob("*.safetensors")):
        return False
    text = _text_config(target_config)
    if cfg.get("hidden_size") is None or text.get("hidden_size") is None:
        # a drafter that does not say what it reads is never picked automatically
        return False
    return drafter_mismatch(cfg, target_config) is None


DECLARED_FILE = ".yunshu_declared.json"


def loader_drafter_dir(drafter_dir: str | Path, target_config: dict) -> str:
    """The directory mlx-vlm's drafter loader reads for ``drafter_dir`` against this target.

    Two things a converted sglang artifact (RadixArk/Qwen4-35B-A3B-Dflash2) declares that the loader's config validation refuses
    although the attention class implements them:

    * ``num_target_layers`` null: the taps (``dflash_config.target_layer_ids``) already say which target it is for
      (``drafter_mismatch`` checks them against the target's depth), so the loader gets the target's ``num_hidden_layers``;
    * ``is_causal`` true: the draft block attends causally. ``DFlash2Config`` refuses the flag ("causal draft blocks are not currently
      supported") yet ``DFlashAttention`` builds the causal (sliding-window) mask from it, so the loader gets False and the declared
      value is kept in a sidecar for ``apply_declared_attention`` to restore on the loaded drafter.

    A drafter that needs neither is returned as it is. Otherwise a cache copy is returned (weights symlinked, normalized
    ``config.json``, built once); the source directory is never written."""
    import hashlib

    from .paths import home

    src = Path(str(drafter_dir)).expanduser()
    cfg = _read_json(src / "config.json")
    depth = _text_config(target_config).get("num_hidden_layers")
    if not cfg:
        return str(drafter_dir)
    fixed = dict(cfg)
    declared: dict = {}
    if cfg.get("num_target_layers") is None and isinstance(depth, int) and depth > 0:
        fixed["num_target_layers"] = depth
        if (
            isinstance(fixed.get("dflash_config"), dict)
            and fixed["dflash_config"].get("num_target_layers") is None
        ):
            fixed["dflash_config"] = {
                **fixed["dflash_config"],
                "num_target_layers": depth,
            }
    if cfg.get("is_causal") is True and "dflash_config" in cfg:
        fixed["is_causal"] = False
        declared["is_causal"] = True
    if fixed == cfg:
        return str(drafter_dir)
    text = json.dumps(fixed, indent=1, sort_keys=True)
    key = hashlib.sha256((str(src.resolve()) + text).encode()).hexdigest()[:16]
    out = home() / "cache" / "drafters" / f"{src.name}-{key}"
    done = out / ".complete"
    if not done.is_file():
        out.mkdir(parents=True, exist_ok=True)
        for item in src.iterdir():
            if item.name == "config.json" or item.name.startswith("."):
                continue
            link = out / item.name
            link.unlink(missing_ok=True)
            link.symlink_to(item.resolve())
        (out / "config.json").write_text(text)
        (out / DECLARED_FILE).write_text(json.dumps(declared))
        done.write_text("ok")
    return str(out)


def apply_declared_attention(drafter, loaded_dir: str | Path) -> bool:
    """Restore on a loaded drafter what ``loader_drafter_dir`` withheld from the loader: ``is_causal`` on every draft attention layer."""
    declared = _read_json(Path(str(loaded_dir)) / DECLARED_FILE) or {}
    if not declared.get("is_causal"):
        return False
    layers = (
        getattr(drafter, "layers", None)
        or getattr(getattr(drafter, "model", None), "layers", None)
        or []
    )
    n = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "is_causal"):
            attn.is_causal = True
            n += 1
    return n > 0


def forced_mismatch(drafter_dir: Path, target_config: dict) -> str | None:
    """Why a forced local drafter cannot serve this target, before any weight loads (None: fine or not local)."""
    cfg = _read_json(drafter_dir / "config.json")
    if not cfg or "dflash_config" not in cfg:
        return None
    return drafter_mismatch(cfg, target_config)


def is_27b_class(target_config: dict) -> bool:
    text = _text_config(target_config)
    return text.get("num_hidden_layers") == 64 and text.get("hidden_size") == 5120


def search_roots(
    models_dir: Path | None, model_path: str | Path | None = None
) -> list[Path]:
    """Directories a DFlash2 drafter is looked for in: the configured models dir (``YUNSHU_MODELS_DIR``, else ``~/.yunshu/models``)
    and the models root of the target itself, so a target loaded from ``<root>/<org>/<name>`` or ``<root>/<name>`` finds a drafter
    that sits beside it (``<root>/<org2>/<drafter>``) without the user repeating the root in a setting. Duplicates are dropped."""
    from .paths import models_dir as _models_dir

    roots = [models_dir or _models_dir()]
    if model_path:
        target = Path(str(model_path)).expanduser()
        for parent in (target.parent, target.parent.parent):
            if parent != parent.parent:  # never the filesystem root
                roots.append(parent)
    seen: set[Path] = set()
    out: list[Path] = []
    for root in roots:
        key = root.resolve() if root.exists() else root
        if key not in seen:
            seen.add(key)
            out.append(root)
    return out


def _candidate_dirs(roots: list[Path]) -> list[Path]:
    from .model_discovery import hf_cache_snapshots

    found: list[Path] = []
    for base in roots:
        if not base.is_dir():
            continue
        # ``org/name`` layout (yunshu pull) and flat layout.
        for pattern in ("*", "*/*"):
            for p in sorted(base.glob(pattern)):
                if p.is_dir() and "dflash" in p.name.lower() and p not in found:
                    found.append(p)
    found += [
        snap for repo, snap, _ in hf_cache_snapshots() if "dflash" in repo.lower()
    ]
    return found


def find_dflash_drafters(
    target_config: dict,
    models_dir: Path | None = None,
    model_path: str | Path | None = None,
) -> list[str]:
    """Every DFlash2 drafter on disk or in the Hugging Face cache that matches the target (a quantized derivative of a drafter is a
    drafter of its own: its directory matches the same target)."""
    roots = search_roots(models_dir, model_path)
    return [str(c) for c in _candidate_dirs(roots) if drafter_matches(c, target_config)]


def find_dflash_drafter(
    target_config: dict,
    models_dir: Path | None = None,
    model_path: str | Path | None = None,
) -> str | None:
    roots = search_roots(models_dir, model_path)
    cands = _candidate_dirs(roots)
    if not cands:
        logger.info(
            "DFlash2 drafter search: no *DFlash* directory under %s or in the Hugging Face cache",
            ", ".join(str(r) for r in roots),
        )
    for cand in cands:
        if drafter_matches(cand, target_config):
            logger.info("DFlash2 drafter candidate %s matches this target", cand)
            return str(cand)
        cfg = _read_json(cand / "config.json")
        if not cfg or "dflash_config" not in cfg:
            why = "no config.json with a dflash_config"
        elif not any(cand.glob("*.safetensors")):
            why = "no *.safetensors weights"
        else:
            why = (
                forced_mismatch(cand, target_config) or "shape differs from this target"
            )
        logger.info("DFlash2 drafter candidate %s not used: %s", cand, why)
    return None


def table_loss(target_config: dict) -> str | None:
    """The run that measured this shape's MTP head slower than plain decode (arch ``MEASURED_MTP_LOSS``), else None."""
    from .arch import registry

    model_type = target_config.get("model_type") or _text_config(target_config).get(
        "model_type"
    )
    text = _text_config(target_config)
    shape = (text.get("num_hidden_layers"), text.get("hidden_size"))
    loss = cast(
        "dict[tuple[int, int], str] | None",
        registry.declaration("MEASURED_MTP_LOSS", str(model_type)),
    )
    return loss.get(cast("tuple[int, int]", shape)) if loss else None


def choose(
    target_config: dict,
    *,
    spec_family: bool,
    mtp_capable: bool,
    models_dir: Path | None = None,
    model_path: str | Path | None = None,
    measure_path: str | None = None,
) -> SpecChoice:
    if not spec_family:
        return SpecChoice("none", None, "model family has no speculative path")
    override = settings.get("YUNSHU_DRAFT")
    if override:
        low = str(override).lower()
        if low in FORCE_OFF:
            return SpecChoice("none", None, "YUNSHU_DRAFT=off")
        if low in FORCE_DMTP:
            found = find_dflash_drafter(target_config, models_dir, model_path)
            if mtp_capable and settings.get_bool("YUNSHU_MTP") and found:
                return SpecChoice("dmtp", found, "YUNSHU_DRAFT=dmtp")
            return SpecChoice(
                "none",
                None,
                "dmtp forced but the model needs both the MTP head and a matching DFlash2 drafter",
            )
        if low in FORCE_MTP:
            if mtp_capable and settings.get_bool("YUNSHU_MTP"):
                return SpecChoice("mtp", None, "YUNSHU_DRAFT=mtp")
            return SpecChoice("none", None, "MTP forced but the checkpoint has no head")
        mismatch = forced_mismatch(Path(str(override)).expanduser(), target_config)
        if mismatch:
            raise ValueError(f"YUNSHU_DRAFT={override} {mismatch}")
        return SpecChoice("dflash", str(override), "YUNSHU_DRAFT")
    model_type = target_config.get("model_type") or _text_config(target_config).get(
        "model_type"
    )
    from .arch import registry

    measured = cast(
        "tuple[str, str] | None",
        registry.declaration("MEASURED_DRAFT", str(model_type)),
    )
    mtp_ok = mtp_capable and settings.get_bool("YUNSHU_MTP")
    if measured is not None and measured[0] == "none":
        # drafting was measured slower over the ordinary mix: a drafter beside the model is not taken by itself
        return SpecChoice(
            "none",
            None,
            f"no drafting by default (measured: {measured[1]}); YUNSHU_DRAFT=<drafter dir> turns it on",
        )
    if measured is not None and measured[0] == "mtp" and mtp_ok:
        return SpecChoice("mtp", None, f"checkpoint MTP head (measured: {measured[1]})")
    if measured is None and mtp_ok:
        return SpecChoice(
            "mtp",
            None,
            f"checkpoint MTP head (no measured drafter choice for model type {model_type!r})",
        )
    found = find_dflash_drafter(target_config, models_dir, model_path)
    if found:
        if measured is not None and measured[0] == "dflash":
            return SpecChoice(
                "dflash",
                found,
                f"DFlash2 drafter found on disk (measured: {measured[1]})",
                True,
            )
        return SpecChoice(
            "dflash",
            found,
            "DFlash2 drafter found on disk (the checkpoint has no usable MTP head)",
            True,
        )
    if mtp_ok:
        if measured is not None and measured[0] == "dflash":
            roots = ", ".join(str(r) for r in search_roots(models_dir, model_path))
            logger.warning(
                "the measured drafter for %s is DFlash2 (%s) but none matching was found under %s or in the Hugging Face cache: "
                "using the checkpoint MTP head (set YUNSHU_DRAFT=<drafter dir> or put the drafter in the models dir)",
                model_type,
                measured[1],
                roots,
            )
        if settings.is_set("YUNSHU_MTP"):
            # the user asked for the head: calibration and the per-shape table only decide the automatic default
            return SpecChoice(
                "mtp", None, "forced: YUNSHU_MTP is set (calibration skipped)"
            )
        if settings.get_bool("YUNSHU_SPEC_CALIBRATE"):
            from . import spec_calibrate

            picked, current = (
                spec_calibrate.remembered(measure_path)
                if measure_path
                else (None, False)
            )
            if picked == "none" and current:
                return SpecChoice(
                    "none",
                    None,
                    "measured earlier on this device: the checkpoint MTP head does not beat plain decode (spec_calibrate)",
                    True,
                    measured=True,
                )
            # no verdict of this version: the head is loaded and measured while the server is idle
            # (engine._calibrate_spec); an earlier version's "plain" is served plain until then
            # with no verdict at all, a shape whose head was measured slower is served plain until then
            slower = picked is None and table_loss(target_config) is not None
            if current:
                why = " (measured earlier on this device: faster than plain decode)"
            elif slower:
                why = " (slower than plain decode in an earlier run: served plain, to be measured here when idle)"
            elif picked is None:
                why = " (to be measured against plain decode when idle)"
            else:
                why = f" (an earlier version measured {'plain decode' if picked == 'none' else 'the head'} faster: used until measured again when idle)"
            return SpecChoice(
                "mtp",
                None,
                "checkpoint MTP head" + why,
                True,
                measured=current,
                plain=slower or picked == "none",
            )
        run = table_loss(target_config)
        if run:
            return SpecChoice(
                "none",
                None,
                f"checkpoint MTP head decodes slower than no drafting here (measured: {run})",
                True,
            )
        return SpecChoice("mtp", None, "checkpoint MTP head")
    return SpecChoice("none", None, "no drafter and no MTP head")
