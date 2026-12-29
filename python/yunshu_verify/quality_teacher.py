"""The exact float32 teacher of ``yunshu-verify quality`` (``scripts/kldcap/teacher.py``): where its records lie, and the jobs that make them.

One set per checkpoint, texts, mlx and teacher source: it runs none of the engine, so a base commit is no part of it."""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from . import refcache

if TYPE_CHECKING:
    from .quality import Ctx


def shards(suite: str) -> int:
    from kldcap import qask

    from . import quality

    if suite == "texts":
        from kldcap import qlong

        return int(qlong.TEACHERS)
    return qask.TEACHERS if suite == "short" else quality.REF_SHARDS


def root(ctx: Ctx, suite: str) -> Path:
    from kldcap import qask, qidentity, qplan

    from . import quality

    key: list = [ctx.ident, refcache.runtime_id(None)]
    if suite == "short":
        key += [qask.sha(teacher=True)]
    elif suite == "texts":
        from kldcap import qlong

        key += [qlong.sha(teacher=True), shards(suite)]
    else:  # what of the plan it reads; the paths of the arms may change without a new teacher
        used = (qplan.canonical, qplan.reference_requests, qplan.shard)
        key += [ctx.corpus_sha, *map(inspect.getsource, used), shards(suite)]
    # by its path, never by import: the module sets MLX_ENABLE_TF32=0 for its own process, and gpuq hands this process's environment to every job
    source = Path(qplan.__file__).with_name("teacher.py")
    h = hashlib.sha256(json.dumps(key).encode())
    for f in (source, source.with_name("capture.py"), source.with_name("exactgdn.py")):
        h.update(f.read_bytes())
    suffix = ""
    if suite == "main":
        plan = qidentity.sha("main", teacher=True)
        if plan != qidentity.baseline()["legacy"]["main_change"]:
            suffix = f".plan-{plan}"
    return quality.ROOT / f"teacher-{suite}-{h.hexdigest()[:16]}{suffix}"


def needs_gb(model: Path, longest: bool = False) -> float:
    """Every float parameter is float32, so the scales of the packed weights double, and the 65K window (``longest``) needs more room. Measured on
    Qwen4-35B-A3B oQ4e (32.8 GiB): 46 to 55, and 70 for the 65K window."""
    gib = sum(f.stat().st_size for f in model.glob("*.safetensors")) / 2**30
    return float(int(gib * 1.3 + (30 if longest else 13)) + 1)


def too_large(model: Path) -> str | None:
    """Why this checkpoint has no teacher: it would not fit beside anything on a 128 GB Mac. The older reference then stands in, and the report says so."""
    need = needs_gb(model, longest=True)
    most = 96
    if need <= most:
        return None
    return f"the exact teacher of {model.name} would need about {need:.0f} GB (at most {most})"


def ensure(ctx: Ctx, suite: str) -> Path:
    """Submit the shards that are missing."""
    from . import quality

    where, n = root(ctx, suite), shards(suite)
    for k in range(n):
        out = where / f"t{k}"
        if (out / f"_done.teacher.{k}of{n}.json").is_file():
            continue
        out.mkdir(parents=True, exist_ok=True)
        longest = suite == "main" and k == n - 1
        quality.submit_once(
            ctx,
            f"{ctx.label}-teacher{'' if suite == 'short' else '-' + suite}{k}-{ctx.model.name}"[
                :60
            ],
            f"teacher/{suite} {k}of{n}",
            [
                "env",
                f"PYTHONPATH={quality.REPO_ROOT / 'python'}:{quality.REPO_ROOT / 'scripts'}",
                "MLX_ENABLE_TF32=0",
                sys.executable,
                "-m",
                "kldcap.teacher_long" if suite == "texts" else "kldcap.teacher",
                "--model",
                str(ctx.model),
                "--suite",
                suite,
                "--out",
                str(out),
                "--shard",
                f"{k}/{n}",
            ],
            ctx.timeout * (1.75 if longest else 1),
            estimate=needs_gb(ctx.model, longest),
            # it prints once per window, and the exact 65K window of a 27B alone takes longer than ten minutes
            stall_min=ctx.timeout * 1.75 if longest else 10,
        )
    return where
