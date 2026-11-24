"""Read-only and bookkeeping commands of yunshu-verify (tiers, coverage, manifest, probe, compare, runs, ...). Split from cli.py; ``cli`` re-exports every command so ``cli.cmd_x`` stays the patch point."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from . import (
    REPO_ROOT,
    abrun,
    manifest,
    queue,
    runner,
)
from . import coverage as cov
from .cli_ab import a_root
from .cli_run import _lint_problems
from .store import ResultStore

STATUS_ORDER = ("mapped", "excluded", "legacy", "baseline", "unmapped")


def _evaluate():
    items = manifest.build()
    rep = cov.evaluate_repo(items)
    return items, rep


def _table(items, rep) -> list[str]:
    by = rep.by_kind(items)
    kinds = [k for k in list(manifest.SOURCES) + ["exclusion"] if k in by]
    lines = [f"{'source':<10}{'items':>7}" + "".join(f"{s:>10}" for s in STATUS_ORDER)]
    tot = dict.fromkeys(STATUS_ORDER, 0)
    for k in kinds:
        row = by[k]
        lines.append(
            f"{k:<10}{sum(row.values()):>7}"
            + "".join(f"{row.get(s, 0):>10}" for s in STATUS_ORDER)
        )
        for s in STATUS_ORDER:
            tot[s] += row.get(s, 0)
    lines.append(
        f"{'total':<10}{sum(tot.values()):>7}"
        + "".join(f"{tot[s]:>10}" for s in STATUS_ORDER)
    )
    return lines


def cmd_tiers(a) -> int:
    from . import tiers

    print("\n".join(tiers.render(tiers.table())))
    return 0


def cmd_optmatrix(a) -> int:
    from . import optmatrix

    items, rep = _evaluate()
    table = optmatrix.rows(items, rep)
    print("\n".join(optmatrix.render(table, only_gaps=a.gaps)))
    return 1 if a.strict and optmatrix.gaps(table) else 0


def cmd_coverage(a) -> int:
    items, rep = _evaluate()
    rep.problems += [f"spec {p}" for p in _lint_problems()]
    if a.init_baseline:
        if cov.BASELINE.exists():
            print(
                "baseline.json exists; it only shrinks (use --shrink-baseline)",
                file=sys.stderr,
            )
            return 2
        cov.write_baseline(cov.initial_baseline(items, rep))
        print(f"baseline written: {len(cov.load_baseline())} items")
        return 0
    if a.shrink_baseline:
        old = cov.load_baseline()
        new = cov.shrunk_baseline(rep, old)
        cov.write_baseline(new)
        print(f"baseline shrunk: {len(old)} -> {len(new)}")
        return 0
    if a.json:
        print(
            json.dumps(
                {"status": rep.status, "via": rep.via, "problems": rep.problems},
                indent=1,
                sort_keys=True,
            )
        )
    else:
        print("\n".join(_table(items, rep)))
        if a.list:
            for i, s in sorted(rep.status.items()):
                if s == a.list:
                    print(f"  {i}  [{items[i].source}]")
        for p in rep.problems[:50]:
            print("PROBLEM", p)
        if len(rep.problems) > 50:
            print(f"... {len(rep.problems) - 50} more problems")
    return 1 if rep.problems else 0


def cmd_manifest(a) -> int:
    items = manifest.build()
    for i, it in sorted(items.items()):
        print(f"{i}\t{it.source}\t{it.detail}")
    return 0


def cmd_refactor_parity(a) -> int:
    """Every code or test path the diff base...cand deletes has a complete PARITY.tsv row (fail closed: exit 1 lists the uncovered paths); --symbols also checks removed functions, classes and methods (path::qualname rows)."""
    from . import refactor_parity as rp

    try:
        missing, n = rp.check(
            a.base,
            a.cand,
            Path(a.parity),
            REPO_ROOT,
            symbols=getattr(a, "symbols", False),
        )
    except rp.ParityError as exc:
        print(f"refactor-parity: {exc}", file=sys.stderr)
        return 2
    if missing:
        print(
            f"refactor-parity: {len(missing)} of {n} deleted path(s) have no PARITY row (mechanism, destination, evidence):"
        )
        for p in missing:
            print(f"  {p}")
        return 1
    print(
        f"refactor-parity: all {n} deleted path(s) between {a.base} and {a.cand} are covered by {a.parity}"
    )
    return 0


def cmd_migrate_status(a) -> int:
    """Old checks and where each one stands: migrated (a new cell asserts all of it), partial, keep (a cell to write), phase (a later product phase), or not
    yet in the migration table."""
    items, rep = _evaluate()
    legacy = [i for i in rep.status if items[i].kind == "legacy"]
    cols = ("migrated", "partial", "keep", "phase", "no row")

    def column(i: str) -> str:
        if rep.status[i] in ("mapped", "excluded"):
            return "migrated"
        row = rep.parity.get(i)
        return {"partial": "partial", "keep": "keep", "phase": "phase"}.get(
            row.grade if row else "", "no row"
        )

    groups: dict[str, dict[str, int]] = {}
    for i in legacy:
        tool = i.split(":", 1)[1].split(".", 1)[0]
        groups.setdefault(tool, {})[column(i)] = (
            groups.get(tool, {}).get(column(i), 0) + 1
        )
    print(f"{'old tool':<14}{'checks':>8}" + "".join(f"{c:>10}" for c in cols))
    for tool, row in sorted(groups.items()):
        print(
            f"{tool:<14}{sum(row.values()):>8}"
            + "".join(f"{row.get(c, 0):>10}" for c in cols)
        )
    done = sum(1 for i in legacy if column(i) == "migrated")
    print(
        f"\n{done}/{len(legacy)} old checks migrated; a tool may be deleted when all of its rows are."
    )
    if a.table:
        print(f"\n{'old check':<44}{'grade':<9}new cells / what is missing")
        for i in sorted(legacy):
            row = rep.parity.get(i)
            if row:
                what = (
                    ", ".join(row.cells or row.refs)
                    if row.grade in ("map", "unit", "command")
                    else (f"{', '.join(row.cells)}; " if row.cells else "") + row.note
                )
                print(f"{i.split(':', 1)[1]:<44}{row.grade:<9}{what}")
    return 0


def cmd_impact(a) -> int:
    from . import impact

    imp = impact.classify(impact.changed_paths(a.base, a.cand))
    print(imp.describe())
    print(
        json.dumps(
            {
                "everything": imp.everything,
                "models": sorted(imp.models),
                "needs_server_cells": imp.needs_server_cells,
            }
        )
    )
    return 0


def cmd_preflight(a) -> int:
    """Changed files between two commits, the unit tests that touch them and the modules with none (CPU only; runs no tests)."""
    from . import preflight

    code, lines = preflight.run(a.base, a.cand)
    print("\n".join(lines))
    return code


def cmd_probe(a) -> int:
    """One candidate-only probe script as a gpuq job with the old harness's judgement; recorded as a run of tier `probe`."""
    from . import probes
    from .gpuq import InfraError

    try:
        cand = abrun.resolve_arm("cand", a.cand)
        model = a.model
        if not model or not Path(model).is_dir():
            if a.name != "qwen4_mtp":
                print(
                    f"yunshu-verify probe: --model {model!r} is not a checkpoint directory"
                )
                return 2
            model = ""
        store = ResultStore(a.results)
        started = time.time()
        run_id = runner.new_run_id(cand.commit, f"probe-{a.name}")
        work = store.root / "probe" / run_id
        status, reasons, ids = probes.run(
            a.name, cand.path, model, work, queue.gpuq_client(), priority=a.priority
        )
    except (InfraError, ValueError, KeyError) as exc:
        print(f"yunshu-verify probe: {exc}")
        return 2
    store.append(
        run_id,
        runner.run_event(
            run_id,
            "probe",
            "m5",
            started,
            commit_sha=cand.commit,
            branch=f"probe:{a.name}",
        ),
    )
    store.append(
        run_id,
        {
            "t": "cell",
            "run_id": run_id,
            "cell_id": f"probe:{a.name}",
            "session_id": f"{run_id}/probe",
            "model": Path(model).name or "tiny",
            "variant": "cand",
            "status": status,
            "wall_s": round(time.time() - started, 1),
            "probes_json": {"jobs": ids},
            "reasons": reasons,
        },
    )
    store.append(
        run_id,
        runner.run_event(
            run_id,
            "probe",
            "m5",
            started,
            commit_sha=cand.commit,
            branch=f"probe:{a.name}",
            ended=time.time(),
            verdict=status,
            wall_s=round(time.time() - started, 1),
        ),
    )
    print(
        f"probe {a.name}: {status} {'; '.join(reasons)[:300]}  jobs {' '.join(ids)}  run {run_id}"
    )
    return {"PASS": 0, "FAIL": 1}.get(status, 2)


def cmd_compare(a) -> int:
    """One fullcmp batch as one gpuq job (fullcmp_run.py --inline), judged fail-closed by its audit and records."""
    from . import compare
    from .gpuq import InfraError

    try:
        status, _reasons, _ids = compare.run(
            a.batch,
            manifest=Path(a.manifest) if a.manifest else None,
            priority=a.priority,
            results=a.results,
        )
    except (InfraError, ValueError, OSError, SystemExit) as exc:
        print(f"yunshu-verify compare: {exc}")
        return 2
    return {"PASS": 0, "FAIL": 1}.get(status, 2)


def cmd_m3sweep(a) -> int:
    from . import m3sweep

    only = a.only or None
    try:
        return m3sweep.run(a.commit, only, a.results, a.dry_run)
    except ValueError as e:
        print(f"m3sweep: {e}", file=sys.stderr)
        return 2


def cmd_runs(a) -> int:
    store = ResultStore(a.results)
    rows = store.db.execute(
        "SELECT run_id, tier, device, verdict, wall_s FROM runs ORDER BY started DESC LIMIT ?",
        (a.limit,),
    ).fetchall()
    for r in rows:
        print(
            f"{r[0]:<48}{r[1] or '':<8}{r[2] or '':<8}{r[3] or 'running':<12}{r[4] or 0:>8.1f}s"
        )
    return 0


def cmd_reindex(a) -> int:
    print(f"{ResultStore(a.results).reindex()} events read")
    return 0


def cmd_recalibrate_est(a) -> int:
    """Print each cell's declared est_s against the value recalibrated from the model's stored runs; writes nothing."""
    from .jobest import history, recalibrate
    from .spec import load_cells

    results = Path(a.results) if a.results else a_root()
    walls = history(results, a.model)["cells"]
    if not walls:
        print(f"no stored runs for {a.model}")
        return 1
    est = {c.id: c.est_s for c in load_cells()}
    new = recalibrate(est, walls)
    changed = 0
    for cell, old in est.items():
        if new[cell] == old:
            continue
        changed += 1
        ratio = new[cell] / old if old else 0.0
        print(
            f"{cell}  {old:g}  {new[cell]:g}  x{ratio:.2f}  n={len(walls.get(cell, []))}"
        )
    print(f"{changed} of {len(est)} cells change")
    return 0
