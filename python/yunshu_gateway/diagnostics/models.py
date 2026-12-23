"""Doctor checks of a model and the models directory."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .common import Check, _sysctl


def weights_bytes(model_path: Path) -> int:
    return sum(f.stat().st_size for f in model_path.rglob("*.safetensors"))


def check_model(
    model: str, info: dict, *, metadata_only: bool = False, hub: bool = False
) -> list[Check]:
    """Does ``model`` (a path or a Hugging Face repo id) exist, and does it fit?"""
    from yunshu_engine.model_discovery import hf_cached_snapshot, weights_complete

    p = Path(model).expanduser()
    looks_like_path = model.startswith(("/", ".", "~")) or p.exists()
    resolved: Path | None = None
    if looks_like_path:
        if not p.exists():
            return [
                Check(
                    "model",
                    "fail",
                    f"{model}: no such directory",
                    "Check the path, list what is on disk with `yunshu model list`, "
                    "or download a model with `yunshu pull <org/name>`.",
                )
            ]
        done, reason = _model_complete(p, weights_complete)
        if not done:
            # A half-downloaded model is certain to fail; other layouts (npz
            # weights, component folders) may still load, so only warn.
            broken = reason == "interrupted download" or "missing" in reason
            return [
                Check(
                    "model",
                    "fail" if broken else "warn",
                    f"{model}: {reason}",
                    "Run `yunshu pull <org/name>` again to resume the download."
                    if broken
                    else "Expected a folder with config.json and *.safetensors "
                    "weights; a model directory goes to --models-dir.",
                )
            ]
        resolved = p
    else:
        if metadata_only:
            from yunshu_engine.model_discovery import hf_cache_snapshots

            cached = next(
                (p for repo, p, _ in hf_cache_snapshots() if repo == model), None
            )
        else:
            cached = hf_cached_snapshot(model)
        if cached is None:
            checks = [
                Check(
                    "model",
                    "warn",
                    f"{model}: not on disk yet",
                    f"It will be downloaded on first start. To download it now: "
                    f"`yunshu pull {model}`.",
                )
            ]
            return checks + (_remote_checks(model, info) if hub else [])
        resolved = cached
    size = weights_bytes(resolved)
    checks = [Check("model", "ok", f"{resolved} ({size / 1024**3:.1f} GiB weights)")]
    total = info.get("memory_size") or int(_sysctl("hw.memsize") or 0)
    if total:
        checks.append(
            _fit_check(
                size,
                _read_config(resolved),
                total,
                info.get("max_recommended_working_set_size"),
            )
        )
    return checks


def _remote_checks(repo: str, info: dict) -> list[Check]:
    """Size, disk and memory for a repository that is not downloaded yet (asks the Hub)."""
    from ..model_fit import describe, remote_fit

    try:
        fit = remote_fit(repo)
    except Exception as exc:  # noqa: BLE001 - no network, a gated or unknown repository
        return [
            Check("model fits", "warn", f"could not ask the Hub: {type(exc).__name__}")
        ]
    memory = fit.get("memory") or {}
    if not fit["disk_ok"]:
        status = "fail"
    else:
        status = {"wont_fit": "fail", "tight": "warn"}.get(
            str(memory.get("verdict")), "ok"
        )
    return [Check("model fits", status, describe(fit))]


def _read_config(path: Path) -> dict:
    try:
        config: dict = json.loads((path / "config.json").read_text())
        return config
    except (OSError, ValueError):
        return {}


def _fit_check(
    weights: int, config: dict, total: int, working_set: int | None
) -> Check:
    from ..model_fit import memory_verdict

    found = memory_verdict(
        weights, config, total_bytes=total, working_set=working_set or total
    )
    status = {"fits": "ok", "tight": "warn", "wont_fit": "fail"}[found["verdict"]]
    hint = (
        ""
        if status == "ok"
        else "Use a smaller or more quantized model (for example a 4-bit MLX build)."
    )
    return Check(
        "model fits", status, " ".join([found["reason"], *found["notes"]]), hint
    )


def _model_complete(p: Path, weights_complete) -> tuple[bool, str]:
    """A model folder, or a models directory handed to --model by mistake."""
    done, reason = weights_complete(p)
    if (
        not done
        and reason == "no config.json"
        and any(c.is_dir() and (c / "config.json").exists() for c in p.iterdir())
    ):
        return False, "no config.json here, but its subfolders are models"
    return done, reason


def check_models_dir(base: Path) -> list[Check]:
    from yunshu_engine.model_discovery import scan_models_dir

    if not base.exists():
        return [
            Check(
                "models dir",
                "warn",
                f"{base} does not exist",
                "Created on the first `yunshu pull`; or set YUNSHU_MODELS_DIR to "
                "where your models live.",
            )
        ]
    n = len(scan_models_dir(base, detect_types=False))
    checks = [Check("models dir", "ok", f"{base} ({n} models)")]
    free = shutil.disk_usage(base).free
    if free < 20 * 1024**3:
        checks.append(
            Check(
                "disk space",
                "warn",
                f"{free / 1024**3:.0f} GiB free on the models volume",
                "Large models need tens of GiB; free space or set YUNSHU_MODELS_DIR "
                "to another volume.",
            )
        )
    return checks


def check_speculative(model: str) -> list[Check]:
    """Which speculative path serving ``model`` will use."""
    import json

    from yunshu_engine import model_discovery, spec_select
    from yunshu_engine.mtp_checkpoint import is_mtp_capable, unindexed_mtp_warning

    resolved = model_discovery.resolve_model_ref(model)
    cfg_path = Path(resolved or model).expanduser() / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return []
    warning = unindexed_mtp_warning(str(cfg_path.parent))
    if warning:
        return [Check("speculative", "warn", warning)]
    from yunshu_engine.engine import Engine

    family = Engine.is_spec_model_type(cfg.get("model_type"))
    try:
        choice = spec_select.choose(
            cfg,
            spec_family=family,
            mtp_capable=family and is_mtp_capable(str(cfg_path.parent)),
        )
    except ValueError as exc:
        return [Check("speculative", "fail", str(exc))]
    if choice.kind == "dflash":
        detail = f"DFlash2 drafter: {choice.drafter} ({choice.reason})"
        return [Check("speculative", "ok", detail)]
    if choice.kind == "mtp":
        hint = ""
        if spec_select.is_27b_class(cfg):
            hint = (
                "`yunshu pull incoai/Qwen3.8-27B-DFlash2` enables the faster "
                "DFlash2 drafter."
            )
        return [Check("speculative", "ok", f"MTP head ({choice.reason})", hint)]
    return [Check("speculative", "ok", f"none ({choice.reason})")]


def check_sampling(model: str) -> list[Check]:
    """The sampling a request without sampling parameters gets on this model, per mode."""
    try:
        from yunshu_engine.sampling_defaults import defaults_by_mode

        p = Path(model).expanduser()
        if not p.is_dir():
            from ..sampling_defaults import as_dir

            resolved = as_dir(model)
            p = Path(resolved) if resolved else p
        if not p.is_dir():
            return []
        by = defaults_by_mode(p)

        def fmt(m: str) -> str:
            e = by[m]
            return (
                f"T={e['temperature']['value']} top_p={e['top_p']['value']} "
                f"top_k={e['top_k']['value']} presence={e['presence_penalty']['value']} "
                f"({e['temperature']['source']})"
            )

        return [
            Check(
                "sampling defaults",
                "ok",
                f"default mode {by['default_mode']}; thinking {fmt('thinking')}; non-thinking {fmt('non_thinking')}",
                "A request value always wins; YUNSHU_SAMPLING_DEFAULTS=api uses API defaults.",
            )
        ]
    except Exception as exc:
        return [Check("sampling defaults", "warn", f"unreadable: {exc}", "")]
