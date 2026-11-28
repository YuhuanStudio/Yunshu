"""Per-block contract runs (MS-138 follow-up): submit the raw captures, wait for them, attribute them and check the stored contract, failing closed.

``yunshu-verify blocks --run`` (the nightly / pre-merge T2 cell) and the ``blocks`` stage of ``yunshu-verify gate`` are this one function. A run is
resumable: a model whose cells are all captured for the commit is not submitted again, and a job that died half way keeps its finished cells.

It is an error, never a silent pass, when

- a planned (model, mode, ctx) cell has no capture, or its capture job failed;
- a dump is empty, a round does not split into layers, more than ``MAX_OTHER_PCT`` of its GPU time is in no block (kernel names the attribution
  does not know), or the attributed layer counts are not the checkpoint's (``blocks.expected_layers``);
- a planned cell has no contract row (re-baseline with ``blocks --write``) or the contract holds a block the capture lacks.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

from . import abrun, queue, session, target
from .gpuq import Gpuq, InfraError
from .refequiv import blocks as bk
from .refequiv import contracts as ct
from .store import default_root

TIER1 = (
    "qwen3.8-27b-oq4e-mtp",
    "qwen3.8-flash-next-oq2.5e-mtp",
)  # the models of the nightly cell and the gate stage; the dense 7B plan is on demand


def capture_root(results: str | Path | None, commit: str, rep: int = 0) -> Path:
    """<results>/blocks/<commit8>[-r<rep>]: repetition 0 is the contract's capture, a higher one a repeat of the same commit (noise)."""
    return (
        Path(results or default_root())
        / "blocks"
        / (commit[:8] + (f"-r{rep}" if rep else ""))
    )


def model_dir(mid: str, models_dir: str | None) -> Path | None:
    entry = session.catalog_entry(mid)
    return next(
        (
            d / entry["dir"]
            for d in session.model_dirs(models_dir)
            if (d / entry["dir"]).exists()
        ),
        None,
    )


def cfg_of(mid: str, models_dir: str | None) -> dict | None:
    d = model_dir(mid, models_dir)
    return bk.load_config(d) if d else None


def moe_of(mid: str, models_dir: str | None):
    d = model_dir(mid, models_dir)
    return ct.moe_shape(d) if d else None


def captured(root: Path, mid: str) -> bool:
    """True when every cell of the model's plan has its raw capture under ``root``."""
    return all(
        (root / mid / f"{bk.cell_name(m, c)}.json").exists()
        for m, c, _ in bk.PLANS[mid]
    )


def submit(
    models: list[str],
    tree: str,
    models_dir: str | None,
    results,
    priority: int,
    rep: int = 0,
    fresh: bool = False,
    g: Gpuq | None = None,
) -> tuple[str, dict[str, str | None]]:
    """(commit8, {model: gpuq job id or None when the model is already fully captured}); one job per model with a missing cell."""
    from .refequiv.runner import streamed_footprint

    arm = abrun.resolve_arm("cand", tree, pin=True)
    target.preflight_tree(arm.path, arm.python)
    if queue.TREE is None:
        queue.TREE = queue.snapshot_tree()
    g = g or Gpuq()
    root = capture_root(results, arm.commit, rep)
    jobs: dict[str, str | None] = {}
    for mid in models:
        if captured(root, mid) and not fresh:
            jobs[mid] = None
            continue
        entry = session.catalog_entry(mid)
        mdir = model_dir(mid, models_dir)
        if mdir is None:
            raise InfraError(f"blocks: {mid}: checkpoint {entry['dir']} not found")
        mem, env = streamed_footprint(entry)
        mem = max(mem, bk.MEM_GB.get(mid, 0.0))
        plan = ",".join(f"{m}:{c}:{n}" for m, c, n in bk.PLANS[mid])
        argv = [
            sys.executable,
            "-m",
            "yunshu_verify.refequiv.blocks",
            "capture",
            "--tree",
            str(arm.path),
            "--model",
            str(mdir),
            "--plan",
            plan,
            "--out-dir",
            str(root / mid),
        ]
        if fresh:
            argv.append("--fresh")
        label = f"verify2-blocks-{mid}-{arm.commit[:7]}" + (f"-r{rep}" if rep else "")
        jobs[mid] = g.submit(label, ["env", f"PYTHONPATH={queue.TREE}/python", *[f"{k}={v}" for k, v in env.items()], *argv],
                             timeout_min=60, mem_gb=mem, priority=priority, quiet=True, supersede=True)  # fmt: skip
    return arm.commit[:8], jobs


def check(
    results,
    commit: str,
    models: list[str],
    models_dir: str | None,
    write: bool = False,
    rep: int = 0,
) -> tuple[int, list[str]]:
    """(exit code, report lines): attribute the captures of ``commit`` and hold them to the stored contract. 0 = every planned cell holds;
    1 = a regression, an attribution fault, a missing capture or a missing contract row; ``write`` re-baselines the rows of ``models`` instead."""
    root = capture_root(results, commit, rep)
    out: list[str] = []
    if not root.is_dir():
        return 2, [
            f"blocks: no captures under {root} (run `yunshu-verify blocks` first)"
        ]

    rows, errs = bk.harvest(
        root, lambda m: moe_of(m, models_dir), lambda m: cfg_of(m, models_dir)
    )
    for mid in models:
        if cfg_of(mid, models_dir) is None:
            errs.append(
                f"{mid}: its config.json is not readable: the layer counts cannot be checked"
            )
    doc = bk.load()
    bad = len(errs)
    out += [f"blocks: FAILED {e}" for e in errs]
    for k in bk.planned_keys(models):
        if k not in rows:
            bad += 1
            out.append(
                f"{k}: NO CAPTURE (a planned cell has no usable raw dump: its job failed or has not run)"
            )
            continue
        row = rows[k]
        if write:
            doc["rows"][k] = bk.baseline(row, commit)
            out.append(f"{k}: baselined at {commit}")
        elif k not in doc["rows"]:
            bad += 1
            out.append(
                f"{k}: NO CONTRACT ROW (a planned cell without a contract is unchecked: run with --write and say why)"
            )
        else:
            why = bk.check(doc["rows"][k], row)
            out += [f"{k}: REGRESSION {w}" for w in why]
            out += [
                f"{k}: improved {w} (re-baseline with --write)"
                for w in bk.improvements(doc["rows"][k], row)
            ]
            bad += bool(why)
            out.append(f"{k}: {'breaks the contract' if why else 'holds'}")
    if write and not bad:
        faults = bk.problems(doc)
        if faults:
            return 1, [
                *out,
                "blocks: refusing to write a malformed contract:",
                *[f"  {f}" for f in faults],
            ]
        bk.FILE.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        bk.DOC.write_text(bk.render_table(doc))
        out.append(f"wrote {bk.FILE} and {bk.DOC}")
    return (1 if bad else 0), out


def noise_report(
    results,
    commit: str,
    models: list[str],
    models_dir: str | None,
    reps: tuple[int, int] = (0, 1),
) -> tuple[int, list[str]]:
    """Spread of every block's GPU time between two captures of one commit (repetition 0 and 1): the evidence the contract tolerance is sized from.
    Exit 1 when a block spreads wider than the tolerance (the contract would fail an unchanged tree) or the two captures differ in graph."""
    sets: list[dict] = []
    for rep in reps:
        root = capture_root(results, commit, rep)
        if not root.is_dir():
            return 2, [f"blocks: no captures under {root}"]
        rows, errs = bk.harvest(
            root,
            lambda mid: moe_of(mid, models_dir),
            lambda mid: cfg_of(mid, models_dir),
        )
        if errs:
            return 1, [f"blocks: FAILED {e}" for e in errs]
        sets.append(rows)
    out, bad = [], 0
    for k in bk.planned_keys(models):
        if k not in sets[0] or k not in sets[1]:
            out.append(f"{k}: NO CAPTURE in both repetitions")
            bad += 1
            continue
        spread = bk.noise(sets[0][k], sets[1][k])
        for r in spread:
            if "fault" in r:
                out.append(f"{k}: FAULT {r['fault']}")
            else:
                out.append(
                    f"{k} {r['phase']}/{r['block']}: {r['a_us']:.0f} vs {r['b_us']:.0f} us, spread {r['spread_us']:.0f} us ({r['spread_pct']} %)"
                )
        wide = bk.noise_uncovered(spread)
        out += [f"{k}: UNCOVERED {w}" for w in wide]
        bad += bool(wide)
    return (1 if bad else 0), out


def run(
    models: list[str],
    tree: str,
    models_dir: str | None,
    results,
    priority: int,
    g: Gpuq | None = None,
    log: Callable[[str], None] = print,
) -> tuple[bool, list[str], str]:
    """Submit what is not captured, wait for every job, check the contract. (passed, reasons, where): reasons are empty only when every planned cell holds."""
    g = g or Gpuq()
    commit, jobs = submit(models, tree, models_dir, results, priority, g=g)
    where = str(capture_root(results, commit))
    reasons: list[str] = []
    for mid, jid in jobs.items():
        if jid is None:
            log(f"blocks {mid}: already captured at {commit}")
            continue
        log(f"blocks {mid}: gpuq job {jid} (waiting)")
        j = g.wait(jid)
        if j.state != "done" or j.rc not in (0, None):
            reasons.append(f"{mid}: capture job {jid} {j.state} rc {j.rc}")
    rc, lines = check(results, commit, models, models_dir)
    for ln in lines:
        log(ln)
    if rc:
        reasons += [
            ln
            for ln in lines
            if "REGRESSION" in ln
            or "FAILED" in ln
            or "NO " in ln
            or "refusing" in ln
            or "no captures" in ln
        ] or [f"check exit {rc}"]
    return not reasons, reasons, where
