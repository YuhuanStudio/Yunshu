"""Does a model fit this Mac, said before it is downloaded (B-097).

The answer is the engine's own load plan (``memory_admission.plan_for_config``), fed with the sizes
the Hub lists and the checkpoint's ``config.json`` instead of files on disk."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from yunshu_engine import paths, settings
from yunshu_engine.memory_admission import (
    GIB,
    effective_total_bytes,
    gate_limit,
    plan_for_config,
    total_memory_bytes,
    working_set_bytes,
)

logger = logging.getLogger(__name__)


def _working_set() -> int | None:
    try:
        return working_set_bytes()
    except Exception:  # noqa: BLE001 - no Metal to ask
        return None


def memory_verdict(
    weights_bytes: int,
    config: dict,
    *,
    total_bytes: int | None = None,
    working_set: int | None = None,
) -> dict[str, Any]:
    """``fits`` (loads, with room for the prefix cache), ``tight`` (loads with little left) or
    ``wont_fit``: the load plan against this Mac's memory, and against what the admission gate
    lets requests use (the Metal working set, the user's ceiling)."""
    ceiling = settings.get("YUNSHU_MAX_MEMORY_GB")
    total = total_bytes or effective_total_bytes(total_memory_bytes(), ceiling)
    limit = gate_limit(ceiling, working_set or _working_set())
    total = min(total, limit) if limit else total
    plan = plan_for_config(config, weights_bytes, 1.0, total_bytes=total)
    notes: list[str] = []
    text = config.get("text_config") or config
    if plan.error:
        verdict, reason = "wont_fit", plan.error
        if text.get("num_experts") or text.get("num_local_experts"):
            notes.append(
                "A mixture-of-experts checkpoint with stacked experts may still load by reading "
                "experts from disk, much more slowly."
            )
    elif plan.notes:
        verdict = "tight"
        reason = (
            "it loads, with little memory left for long prompts and the prefix cache"
        )
    else:
        verdict, reason = (
            "fits",
            f"weights {weights_bytes / GIB:.1f} GiB of {total / GIB:.0f} GiB",
        )
    return {
        "verdict": verdict,
        "reason": reason,
        "notes": notes,
        "weights_bytes": weights_bytes,
        "memory_bytes": total,
    }


def _hub_config(repo: str, revision: str | None) -> dict:
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(repo, "config.json", revision=revision)
        config: dict = json.loads(Path(path).read_text())
        return config
    except Exception:  # noqa: BLE001 - a diffusion pipeline has no config.json at its root
        logger.debug("no config.json for %s", repo, exc_info=True)
        return {}


def remote_fit(
    repo: str,
    revision: str | None = None,
    target: Path | None = None,
    *,
    hub: Any = None,
    config: dict | None = None,
    patterns: list[str] | None = None,
) -> dict[str, Any]:
    """The download's size, the disk it needs and the memory verdict for ``repo``. Raises what the
    Hub raises for an unknown repository or no network."""
    from .downloads import DISK_MARGIN_MIN, HFHub, _existing_parent

    files = (hub or HFHub()).list_files(repo, revision, patterns)
    total = sum(size for _, size in files)
    weights = sum(size for name, size in files if name.endswith(".safetensors"))
    target = target or paths.models_dir() / repo
    have = 0
    for name, size in files:
        f = target / name
        if f.is_file() and f.stat().st_size >= size:
            have += size
    remaining = max(0, total - have)
    needed = remaining + max(DISK_MARGIN_MIN, remaining // 20)
    free = shutil.disk_usage(_existing_parent(target)).free
    return {
        "repo": repo,
        "download_bytes": remaining,
        "disk_free_bytes": free,
        "disk_needed_bytes": needed,
        "disk_ok": needed <= free,
        "memory": memory_verdict(
            weights, config if config is not None else _hub_config(repo, revision)
        )
        if weights
        else None,
    }


def describe(fit: dict[str, Any]) -> str:
    """One line for a terminal."""
    parts = [
        f"Download {fit['download_bytes'] / GIB:.1f} GiB, {fit['disk_free_bytes'] / GIB:.0f} GiB free on disk"
    ]
    memory = fit.get("memory")
    if memory:
        words = {
            "fits": "fits this Mac",
            "tight": "is tight on this Mac",
            "wont_fit": "does not fit this Mac",
        }
        parts.append(f"the model {words[memory['verdict']]}: {memory['reason']}")
        parts.extend(memory["notes"])
    return "; ".join(parts) + "."
