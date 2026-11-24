"""yunshu-verify: command line of the verification system. Subcommands exist only once they do what they say."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import cast

from . import (
    REPO_ROOT,
    ab,
    abrun,
    coldab,
    executors,
    housekeeping,
    m3,
    manifest,
    nightly,
    queue,
    report,
    runner,
    session,
)
from . import coverage as cov
from .gpuq import Gpuq
from .sources.models import load_catalog
from .store import ResultStore, default_root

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
    """Every code or test path the diff base...cand deletes has a complete PARITY.tsv row (fail closed: exit 1 lists the uncovered paths)."""
    from . import refactor_parity as rp

    try:
        missing, n = rp.check(a.base, a.cand, Path(a.parity), REPO_ROOT)
    except rp.ParityError as exc:
        print(f"refactor-parity: {exc}", file=sys.stderr)
        return 2
    if missing:
        print(f"refactor-parity: {len(missing)} of {n} deleted path(s) have no PARITY row (mechanism, destination, evidence):")
        for p in missing:
            print(f"  {p}")
        return 1
    print(f"refactor-parity: all {n} deleted path(s) between {a.base} and {a.cand} are covered by {a.parity}")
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


def _lint_problems() -> list[str]:
    return [p for c in cov.load_specs() for p in executors.lint(c)]


def _items_provider(items=None):
    """Manifest items of a cell, built on first use (only generated-check executors need them)."""
    cache: dict = {}

    def get(cell):
        if "items" not in cache:
            cache["items"] = items if items is not None else manifest.build()
        return cov.items_of(cell, cache["items"])

    return get


def _finish(
    store: ResultStore,
    run_id: str,
    started: float,
    cells: list[dict],
    sessions: list[str],
    rc_failed: bool,
    items,
    tier: str,
    device: str,
    gpu_s: float | None = None,
    over_budget: bool = False,
) -> int:
    """Close a run: coverage rows, the verdict and the summary; exit 0 only for a green run."""
    rep = cov.evaluate_repo(items)
    by_cell: dict[str, list[str]] = {}
    for c in cells:
        by_cell.setdefault(c["cell_id"], []).append(c["status"])
    for e in report.coverage_events(run_id, rep, by_cell):
        store.append(run_id, e)
    verdict = runner.verdict(
        [c["status"] for c in cells], [*sessions, *(["INFRA"] if rc_failed else [])]
    )
    if over_budget and verdict == "PASS":
        verdict = "INCONCLUSIVE"  # a session over its tier's GPU budget is reported, never waved through
    wall = time.time() - started
    store.append(
        run_id,
        runner.run_event(
            run_id,
            tier,
            device,
            started,
            ended=time.time(),
            verdict=verdict,
            wall_s=round(wall, 1),
            **({"gpu_s": round(gpu_s, 1)} if gpu_s is not None else {}),
        ),
    )
    print("\n".join(report.summary(run_id, tier, verdict, cells, wall)))
    return 0 if verdict == "PASS" else 1


def cmd_run(a) -> int:
    problems = _lint_problems()
    if problems:
        print("\n".join(f"SPEC {p}" for p in problems), file=sys.stderr)
        return 2
    cells = cov.load_specs()
    items = manifest.build()
    store = ResultStore(a.results)
    started = time.time()
    sha = runner.git_state()[0]
    label = (a.model or "inproc").replace("tiny://", "tiny-")
    run_id = runner.new_run_id(sha, label)
    device = a.device if a.model else "inproc"
    done_cells: list[dict] = []
    sessions: dict[str, str] = {}
    complete = [False]

    def emit(ev: dict) -> None:
        if ev["t"] == "complete":  # the session reached its end; not a stored event
            complete[0] = True
            return
        store.append(run_id, ev)
        if ev["t"] == "cell":
            done_cells.append(ev)
        elif ev["t"] == "session":
            sessions[ev["session_id"]] = ev["status"]

    if (
        a.model and a.device == "m3"
    ):  # refuse before a run record exists: nothing queued, nothing INFRA
        try:
            m3.preflight(session.catalog_entry(a.model), a.models_dir)
        except ValueError as exc:
            print(f"yunshu-verify run: {exc}", file=sys.stderr)
            return 2
    store.append(run_id, runner.run_event(run_id, a.tier or "all", device, started))
    failed = False
    if not a.model:
        plan = runner.select(
            cells,
            target="inproc",
            tier=a.tier,
            only=a.only,
            cost=getattr(a, "cost", None),
        )
        session.run_inproc(plan, _items_provider(items), emit, run_id=run_id)
    else:
        entry = session.catalog_entry(a.model)
        if a.device != "m3" or "m3" not in entry["devices"]:
            print(
                f"{a.model}: only the helper Mac (--device m3) runs from here, and only for catalog models whose devices include m3; "
                "other sessions run on the GPU queue with `yunshu-verify session`",
                file=sys.stderr,
            )
            return 2
        failed = (
            m3.run_on_m3(
                entry,
                run_id,
                a.tier,
                a.only or [],
                emit,
                a.models_dir,
                a.no_lock,
                getattr(a, "cost", None),
            )
            != 0
            or not complete[
                0
            ]  # a helper run that ended without its closing record proves nothing
        )
    return _finish(
        store,
        run_id,
        started,
        done_cells,
        list(sessions.values()),
        failed,
        items,
        a.tier or "all",
        device,
    )


def _done_cells(path) -> set[str]:
    return {
        e["cell_id"]
        for e in queue.read_events(path)
        if e["t"] == "cell" and e.get("status") in ("PASS", "FAIL", "N/A")
    }


def cmd_session(a) -> int:
    """One model, one server, every server cell of the model. Events go to stdout (`run --device m3` collects them) or,
    with --events, to a file the GPU queue's job owns; that file ends with a `complete` record when the session ran out."""
    entry = session.catalog_entry(a.model)
    if a.record_golden:
        from .executors import golden as _golden

        _golden.RECORD = True
    plan = runner.select(
        cov.load_specs(),
        target="server",
        traits=frozenset(entry.get("traits", ())),
        tier=a.tier,
        only=a.only,
        cost=getattr(a, "cost", None),
    )
    events = Path(a.events) if a.events else None
    if a.skip_done and events:
        done = _done_cells(events)
        plan = runner.Plan(
            [c for c in plan.run if c.id not in done],
            [(c, t) for c, t in plan.na if c.id not in done],
        )

    not_run: list[
        str
    ] = []  # a requested cell that never ran, or a session that did not finish, is never a successful job

    def emit(ev: dict) -> None:
        if ev["t"] == "cell" and ev.get("status") in ("NOT_RUN", "INFRA"):
            not_run.append(
                f"{ev['cell_id']} {ev['status']}: {'; '.join(ev.get('reasons') or ['no reason'])[:200]}"
            )
        elif ev["t"] == "session" and ev.get("status") == "INFRA":
            not_run.append(f"session {ev.get('session_id', '?')} INFRA")
        if events:
            with events.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev, sort_keys=True) + "\n")
            if ev["t"] == "cell":
                print(f"cell {ev['cell_id']} {ev['status']}", flush=True)
        else:
            print(m3.PREFIX + json.dumps(ev, sort_keys=True), flush=True)

    session.run_model(
        entry,
        plan,
        _items_provider(),
        emit,
        run_id=a.run_id,
        models_dir=a.models_dir,
        log_root=events.parent / "logs"
        if events
        else None,  # a queue job's temp dir is gone with the job; keep the server log
    )
    emit(
        {"t": "complete", "complete": True, "run_id": a.run_id}
    )  # the verdict is the ingester's, not the exit code's: only a cell that never ran fails the job (the closing record is written first)
    if not_run:
        print(
            f"FAILED: {not_run[0]}"
            + (f" (+{len(not_run) - 1} more)" if len(not_run) > 1 else ""),
            flush=True,
        )
        return 3
    return 0


def cmd_gpu(a) -> int:
    """One model's session as one GPU-queue job; waits for it and stores the results like any other run."""
    problems = _lint_problems()
    if problems:
        print("\n".join(f"SPEC {p}" for p in problems), file=sys.stderr)
        return 2
    entry = session.catalog_entry(a.model)
    if "m5" not in entry["devices"]:
        print(
            f"{a.model}: not an M5 catalog model (devices {entry['devices']})",
            file=sys.stderr,
        )
        return 2
    if queue.TREE is None and not getattr(a, "no_snapshot", False):
        queue.TREE = queue.snapshot_tree()
        print(f"session tree: {queue.TREE}")
    plan = runner.select(
        cov.load_specs(),
        target="server",
        traits=frozenset(entry.get("traits", ())),
        tier=a.tier,
        only=a.only,
        cost=getattr(a, "cost", None),
    )
    if not plan.run:
        print(f"{a.model}: no cell selected", file=sys.stderr)
        return 2
    items = manifest.build()
    store = ResultStore(a.results)
    started = time.time()
    run_id = runner.new_run_id(
        runner.git_state()[0],
        f"{a.label}-{entry['id']}" if getattr(a, "label", None) else entry["id"],
    )
    done_cells: list[dict] = []
    sessions: dict[str, str] = {}

    def emit(ev: dict) -> None:
        store.append(run_id, ev)
        if ev["t"] == "cell":
            done_cells.append(ev)
        elif ev["t"] == "session":
            sessions[ev["session_id"]] = ev["status"]

    store.append(run_id, runner.run_event(run_id, a.tier or "all", "m5", started))
    for (
        cell,
        trait,
    ) in (
        plan.na
    ):  # cells the model cannot run are recorded here, the session runs the rest
        for e in runner.cell_events(
            run_id,
            f"{run_id}/{entry['id']}",
            entry["id"],
            cell,
            executors.Outcome("N/A", [trait]),
            0.0,
        ):
            emit(e)
    statuses, gpu_s = queue.submit_session(
        entry,
        runner.Plan(plan.run, []),
        emit,
        run_id=run_id,
        spool=store.root / "spool",
        tier=a.tier,
        only=a.only or [],
        models_dir=a.models_dir,
        priority=a.priority,
        timing=a.timing,
        record_golden=a.record_golden,
        cost=getattr(a, "cost", None),
        label=getattr(a, "label", None),
    )
    return _finish(
        store,
        run_id,
        started,
        done_cells,
        list(sessions.values()),
        False,
        items,
        a.tier or "all",
        "m5",
        gpu_s=gpu_s,
        over_budget=queue.over_budget(gpu_s, a.tier),
    )


def cmd_nightly(a) -> int:
    """The nightly tier over the catalog's nightly models, one gpuq job each at an idle-gated priority, inside a GPU budget.

    `--day` picks the rotation (see nightly.py): only the models tagged for that weekday, plus the untagged ones. Models run in
    catalog order; one whose estimate would pass the budget is skipped and named, never half-run. The jobs queue below normal
    work (priority -1: preempted by it, started only when serving is idle). `--report` compares the stored nightly runs instead."""
    if a.report:
        return nightly.report(ResultStore(a.results))
    housekeeping.run(apply=not a.dry_run)  # old verify trees and merged branches (R-6)
    rows = [e for e in load_catalog() if e.get("nightly") and "m5" in e["devices"]]
    rows = nightly.select_models(rows, a.day)
    print(
        f"nightly for {a.day if a.day != 'auto' else nightly.day_tag('auto')}: {len(rows)} model(s)"
    )
    plans = []
    for entry in rows:
        plan = runner.select(
            cov.load_specs(),
            target="server",
            traits=frozenset(entry.get("traits", ())),
            tier="nightly",
            only=[],
        )
        if plan.run:
            est = (
                queue.estimate_s(plan.run, queue._load_estimate(entry, a.models_dir))
                / 60
            )
            plans.append((entry, est))
    used, failed = 0.0, 0
    for entry, est in plans:
        over = used + est > a.budget_min
        print(
            f"{entry['id']}: {est:.0f} min estimated, {used:.0f}/{a.budget_min:.0f} used -> {'skipped (budget)' if over else 'run'}"
        )
        if over:
            continue
        used += est
        if a.dry_run:
            continue
        ns = argparse.Namespace(model=entry["id"], tier="nightly", only=None, priority=a.priority, timing=True,
                                models_dir=a.models_dir, results=a.results, record_golden=False)  # fmt: skip
        failed += 1 if cmd_gpu(ns) else 0
    return 1 if failed else 0


def refequiv_tag(base_env: dict, cand_env: dict, ctx: int, nth: int) -> str:
    """ "" for the default probe (so existing file names stay), else a short hash: the same commit pair with another environment or prefill probe is another measurement."""
    if not (base_env or cand_env) and ctx == 1024 and nth == 1:
        return ""
    import hashlib

    key = json.dumps([sorted(base_env.items()), sorted(cand_env.items()), ctx, nth])
    return "-" + hashlib.sha1(key.encode()).hexdigest()[:6]


def refequiv_label(model_id: str, base: str, cand: str, tag: str = "") -> str:
    """One label per (pair, model): gpuq refuses a duplicate active label, so a label of the model alone made a second refequiv (another pair)
    fail at submit while the first ran."""
    return f"verify2-refequiv-{model_id}-{base[:7]}-{cand[:7]}{tag}"


def cmd_refequiv(a) -> int:
    """Refactor equivalence of two commits on one catalog model: Metal dispatch trace + host overhead per round (one gpuq job)."""
    from .refequiv import runner as rq

    if a.reps < rq.MIN_REPS:  # the job would run and then fail in compare()
        print(
            f"refequiv: --reps {a.reps} is below the {rq.MIN_REPS} the host-overhead decision needs",
            file=sys.stderr,
        )
        return 2
    entry = session.catalog_entry(a.model)
    if "m5" not in entry["devices"]:
        print(f"{a.model}: not an M5 catalog model", file=sys.stderr)
        return 2
    model_dir = next(
        (
            d / entry["dir"]
            for d in session.model_dirs(a.models_dir)
            if (d / entry["dir"]).exists()
        ),
        None,
    )
    if model_dir is None:
        print(
            f"{a.model}: checkpoint {entry['dir']} not found in {[str(d) for d in session.model_dirs(a.models_dir)]}",
            file=sys.stderr,
        )
        return 2
    try:
        base, cand = (
            abrun.resolve_arm("base", a.base),
            abrun.resolve_arm("cand", a.cand, pin=True),
        )
        abrun.check_mlx_pins(base, cand)
    except (
        abrun.InfraError
    ) as exc:  # a refusal at submit: a clean message and exit 2, like `ab`
        print(f"refequiv: {exc}", file=sys.stderr)
        return 2
    if (
        queue.TREE is None
    ):  # PM-SNAPSHOT-RULE: the queued job runs the tool from a frozen copy, not the live worktree
        queue.TREE = queue.snapshot_tree()
        print(f"refequiv tool tree: {queue.TREE}")
    tool_tree = queue.TREE
    modes = a.mode or ["mtp"] + (
        ["dflash"] if "dflash" in entry.get("traits", ()) else []
    )
    from .refequiv.runner import serial_needed, streamed_footprint

    entry_mem, entry_env = streamed_footprint(entry)
    # a streamed model: the same pinned resident share on both trees (an explicit --base-env / --cand-env wins)
    base_env = {**entry_env, **abrun.parse_kv(getattr(a, "base_env", None) or [])}
    cand_env = {**entry_env, **abrun.parse_kv(getattr(a, "cand_env", None) or [])}
    ctx, nth = (
        int(getattr(a, "ctx", 1024) or 1024),
        int(getattr(a, "prefill_nth", 1) or 1),
    )
    tag = refequiv_tag(base_env, cand_env, ctx, nth)
    out = (
        Path(a.results or default_root())
        / "refequiv"
        / f"{base.commit[:8]}-{cand.commit[:8]}-{entry['id']}{tag}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "yunshu_verify.refequiv.runner", "--base-tree", str(base.path), "--cand-tree", str(cand.path),
            "--model", str(model_dir), "--reps", str(a.reps), "--steps", str(a.steps), "--out", str(out), "--ctx", str(ctx), "--prefill-nth", str(nth)]  # fmt: skip
    for m in modes:
        argv += ["--mode", m]
    for flag, env in (("--base-env", base_env), ("--cand-env", cand_env)):
        for k, v in env.items():
            argv += [flag, f"{k}={v}"]
    serial = serial_needed(entry_mem)
    if serial:  # two resident copies do not fit the job: one worker at a time, and the reservation is one copy
        argv.append("--serial")
    g = Gpuq()
    jid = g.submit(refequiv_label(entry["id"], base.commit, cand.commit, tag), ["env", f"PYTHONPATH={tool_tree}/python", *argv], timeout_min=int(entry.get("refequiv_timeout_min") or 10 + 6 * len(modes) + (20 if serial else 0)),
                   mem_gb=entry_mem * (1 if serial else 2), priority=a.priority, quiet=True)  # fmt: skip
    print(
        f"refequiv {base.commit[:8]} -> {cand.commit[:8]} on {entry['id']} ({','.join(modes)}): gpuq job {jid}"
    )
    job = g.wait(jid)
    print(g.log_tail(jid, 30))
    if not out.exists():
        print(f"no result written ({job.state} rc={job.rc})", file=sys.stderr)
        return 2
    results = json.loads(out.read_text())
    a.refequiv_results = results
    try:
        from .store import ResultStore
        from .store import runs as run_tables

        st = ResultStore(a.results or None)
        for r in results:
            run_tables.ingest_refequiv(st.db, f"{out.stem}:{r.get('mode')}", r)
        st.db.commit()
        st.close()
    except Exception as exc:  # noqa: BLE001  the verdict does not depend on the store
        print(f"results store: refequiv not recorded ({exc})", file=sys.stderr)
    print("\n".join(rq.describe(r) for r in results))
    return 1 if any(r["status"] == "FAIL" for r in results) else 0


def cmd_cold_ab_worker(a) -> int:
    """What the queue job runs: the cold-reference samples of one model, events appended to --events."""
    entry = session.catalog_entry(a.model)
    events = Path(a.events)

    def emit(ev: dict) -> None:
        with events.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, sort_keys=True) + "\n")

    coldab.worker(
        entry,
        session.resolve_model_dir(entry, session.model_dirs(a.models_dir)),
        emit,
        run_id=a.run_id,
        log_root=events.parent / "logs",
        reps=a.reps,
    )
    return 0


def cmd_cold_ab(a) -> int:
    """DESIGN 2.2 as one GPU-queue job: does a session's prompt-cold request equal a fresh process's first request?"""
    entry = session.catalog_entry(a.model)
    store = ResultStore(a.results)
    started = time.time()
    run_id = runner.new_run_id(runner.git_state()[0], f"{a.model}-coldab")
    spool = store.root / "spool"
    spool.mkdir(parents=True, exist_ok=True)
    events = spool / f"{run_id}.events.jsonl"
    events.touch()
    gq = queue.gpuq_client()
    jid = gq.submit(
        f"verify-coldab-{run_id[-24:]}",
        [
            "env",
            f"PYTHONPATH={REPO_ROOT / 'python'}:{REPO_ROOT}",
            sys.executable,
            "-m",
            "yunshu_verify",
            "cold-ab-worker",
            "--model",
            entry["id"],
            "--run-id",
            run_id,
            "--events",
            str(events),
            "--reps",
            str(a.reps),
            *(["--models-dir", a.models_dir] if a.models_dir else []),
        ],
        timeout_min=a.timeout_min,
        mem_gb=queue.mem_gb(entry, a.models_dir),
        stall_min=queue.STALL_MIN,
        priority=a.priority,
        quiet=True,
        out=events,
        expect_complete=True,
        cwd=REPO_ROOT,
    )
    print(f"queued {jid}", flush=True)
    job = gq.wait(jid)
    gpu_s = queue.job_gpu_s(job.d)
    evs = queue.read_events(events)
    done = queue.complete(evs)
    store.append(run_id, runner.run_event(run_id, "nightly", "m5", started))
    cells = []
    for e in evs:
        if e["t"] == "complete":
            continue
        if job.contended and e["t"] == "cell" and e["status"] == "PASS":
            e = {
                **e,
                "status": "INCONCLUSIVE",
                "reasons": [*(e.get("reasons") or []), "job was CPU-contended"],
            }
        store.append(run_id, e)
        if e["t"] == "cell":
            cells.append(e)
    if not done:
        print(
            f"job {jid} ended {job.state} without a complete record: {gq.log_tail(jid, 6)}",
            file=sys.stderr,
        )
    verdict = runner.verdict([c["status"] for c in cells], [] if done else ["INFRA"])
    store.append(run_id, runner.run_event(run_id, "nightly", "m5", started, ended=time.time(),
                                          verdict=verdict, wall_s=round(time.time() - started, 1), gpu_s=round(gpu_s, 1)))  # fmt: skip
    ev = next((e.get("evidence") for e in evs if e["t"] == "complete"), None)
    print(json.dumps(ev, indent=1, sort_keys=True))
    print(f"run {run_id}: {verdict}, gpu {gpu_s / 60:.1f} min")
    return 0 if verdict == "PASS" else 1


def _ab_dir(spec: str) -> Path:
    p = Path(spec)
    if not p.is_dir():
        p = Path(a_root()) / "ab" / spec
    if not p.is_dir():
        raise SystemExit(f"yunshu-verify: no such A/B run: {spec}")
    return p


def a_root() -> Path:
    from .store import default_root

    return default_root()


def _is_aa(a) -> bool:
    """The same commit on both arms with the same settings: an A/A measures the tool, so no equivalence gate may shorten it."""
    if list(a.base_env or []) != list(a.cand_env or []):
        return False
    try:
        return bool(
            abrun.resolve_arm("cand", a.cand, pin=True).commit
            == abrun.resolve_arm("base", a.base, pin=True).commit
        )
    except (ValueError, abrun.InfraError):
        return False


def _refactor_gate(a) -> int | None:
    """Refactor equivalence first for a candidate that declares itself lossless / a refactor (``refactorgate``). None: go on with the
    (possibly shortened) suite; an int: the gate decided (a FAIL or an error ends the run)."""
    from . import refactorgate

    if getattr(a, "no_refequiv", False) or a.cand is None or a.base is None:
        return None
    try:
        cand = abrun.resolve_arm("cand", a.cand, pin=True)
        if _is_aa(a):
            return None  # an A/A: the same tree on both arms, nothing to compare
        message = abrun.git("log", "-1", "--format=%B", cand.commit)
    except (ValueError, abrun.InfraError):
        return None
    if not (getattr(a, "refactor", False) or refactorgate.declares_lossless(message)):
        return None
    if a.env or a.cand_env or a.base_env:
        print(
            "yunshu-verify ab: refequiv gate skipped (the arms differ by environment, not only by code)"
        )
        return None
    ns = argparse.Namespace(
        base=a.base,
        cand=a.cand,
        model=a.model,
        mode=None,
        reps=12,
        steps=24,
        priority=2,
        models_dir=a.models_dir,
        results=None,
    )
    rc = cmd_refequiv(ns)
    if rc:
        print(
            "yunshu-verify ab: refequiv FAILED: not equivalent (or no result); the suite does not run",
            file=sys.stderr,
        )
        return rc
    suite, stages = ab.parse_suite(a.suite)
    kept, why = refactorgate.stages_after_gate(stages, ns.refequiv_results)
    print(f"yunshu-verify ab: {why}")
    if kept != stages:
        if not kept:
            return 0
        a.suite = ",".join(kept)
    return None


PROXY_CTX = 8192  # the prefill probe: several 2048-token steps, the second one runs on a non-empty KV (the long-prompt path)


def _prefill_proxy_gate(a) -> None:
    """M3/M25: before the paired speed stage, one refequiv probe (dispatch traces, env arms allowed). A prefill trace identical at a chunk with a
    non-empty KV means the TTFT cells that are pure prefill (cold, cached-prefix + fresh tail) cannot move: they are dropped (``a.skip_ttft_prefill``).
    Anything else (no catalog model, an error, a differing trace) leaves the suite unchanged: it fails closed to the wall-clock pairs."""
    from . import refactorgate

    if getattr(a, "no_refequiv", False) or a.cand is None or a.base is None:
        return
    if getattr(a, "refequiv_results", None) is not None:
        return  # the refactor gate already measured this pair
    if _is_aa(a):
        return
    try:
        stages = ab.parse_suite(a.suite)[1]
    except ValueError:
        return
    if not refactorgate.has_prefill_speed(stages):
        return
    shared = list(a.env or [])
    ns = argparse.Namespace(
        base=a.base,
        cand=a.cand,
        model=a.model,
        mode=None,
        reps=8,
        steps=12,
        ctx=PROXY_CTX,
        prefill_nth=2,
        base_env=shared + list(a.base_env or []),
        cand_env=shared + list(a.cand_env or []),
        priority=2,
        models_dir=a.models_dir,
        results=None,
    )
    try:
        rc = cmd_refequiv(ns)
    except (SystemExit, KeyError, ValueError, abrun.InfraError) as exc:
        print(
            f"yunshu-verify ab: prefill proxy not available ({exc}): full speed stages"
        )
        return
    results = getattr(ns, "refequiv_results", None)
    if rc == 2 or not results:
        print("yunshu-verify ab: prefill proxy gave no result: full speed stages")
        return
    a.proxy_gpu_s = sum(float(r.get("wall_s") or 0) for r in results)
    if refactorgate.equivalent_everywhere(
        results, refactorgate.runtime_may_differ(a.base, a.cand)
    ) and not (a.env or a.base_env or a.cand_env):
        a.skip_stages = tuple(s for s in stages if s in refactorgate.SPEED_STAGES)
        print(
            "yunshu-verify ab: dispatch traces (decode and prefill) identical, host time within noise, same runtime: every speed stage skipped (use --no-refequiv to force the wall pairs)"
        )
        return
    kinds, skip_stages, why = refactorgate.prefill_skips(
        stages,
        results,
        refactorgate.decode_only_env_change(a.base, a.cand, ns.base_env, ns.cand_env),
        refactorgate.runtime_may_differ(a.base, a.cand),
    )
    print(f"yunshu-verify ab: {why}")
    a.skip_ttft_prefill = tuple(kinds)
    a.skip_stages = tuple(skip_stages)


def _underpowered_cells(a) -> int | None:
    """M30 at submit: name the paired-speed cells this model's history says the protocol cannot decide (median MDE above the tolerance), and drop
    them with ``--drop-underpowered`` (a dropped cell is listed in verdict.json, never silently absent)."""
    from . import pairedspeed as ps
    from . import scoreboard

    try:
        stages = ab.parse_suite(a.suite)[1]
        if not {"speed", *scoreboard.LONG_STAGES} & set(stages):
            return None
        entry = session.catalog_entry(a.model)
        sizes = ps.ctx_sizes(a.ctx)
        skipped = tuple(getattr(a, "skip_ttft_prefill", None) or ())
        names = [
            w.name
            for w in ps.default_workloads(sizes, bodies=[])
            if w.kind not in skipped
        ]
        tol = float(a.speed_tol) if a.speed_tol else ps.TOL_PCT
        runs = scoreboard.load_runs(scoreboard.DEFAULT_RESULTS)
        hist = scoreboard.cell_mde_history(runs, entry["id"])
        under = scoreboard.underpowered(hist, names, tol) if "speed" in stages else {}
        long_under = {
            st: u
            for st in scoreboard.LONG_STAGES
            if st in stages and (u := scoreboard.undecidable_long_stage(hist, st, tol))
        }
    except (ValueError, KeyError, OSError):
        return None
    if long_under:  # a whole round-based long stage whose every recorded metric is noisier than the tolerance
        for st, u in long_under.items():
            under.update({f"{st}:{m}": v for m, v in u.items()})
        if getattr(a, "drop_underpowered", False):
            left = [st for st in stages if st not in long_under]
            a.suite = ",".join(left)
            if not left:
                print(
                    "yunshu-verify ab: every stage dropped as underpowered: nothing to run"
                )
                return 0
    if not under:
        return None
    print(
        "yunshu-verify ab: underpowered cells (median recorded MDE above the "
        + f"{tol:g}% tolerance, this model): "
        + ", ".join(f"{m} +-{v}%" for m, v in under.items())
        + (
            " -> dropped (--drop-underpowered)"
            if getattr(a, "drop_underpowered", False)
            else " -> REFUSED: they would end INCONCLUSIVE after the full GPU cost; --drop-underpowered skips them, --allow-underpowered runs them anyway"
        ),
        file=sys.stderr if not getattr(a, "drop_underpowered", False) else sys.stdout,
    )
    if getattr(a, "drop_underpowered", False):
        a.drop_cells = tuple(m for m in under if ":" not in m)
        return None
    return None if getattr(a, "allow_underpowered", False) else 2


def cmd_ab(a) -> int:
    """Base against candidate: paired interleaved rounds, one server load per arm per round, one verdict (docs/guides/VERIFICATION.md)."""
    import subprocess

    a.suite = a.suite or ("quick" if a.quick else None)
    if not a.suite:
        print("yunshu-verify ab: --suite or --quick is required", file=sys.stderr)
        return 2
    try:  # M30 power gate: a configuration that cannot reach significance is refused before anything is queued
        power = ab.power_problems(
            int(getattr(a, "reps", None) or ab.DEFAULT_ROUNDS),
            ab.parse_suite(a.suite)[1],
        )
    except ValueError:
        power = []  # an unknown suite is reported by the run itself
    if power:
        print("yunshu-verify ab: " + "; ".join(power), file=sys.stderr)
        return 2
    if a.detach:
        try:  # a submission that cannot run is refused here, on stderr, before any run directory or process exists (not in a log nobody reads)
            ab.parse_suite(a.suite)
            session.catalog_entry(a.model)
            for kv in (a.env, a.cand_env, a.base_env):
                abrun.parse_kv(kv)
            cand = abrun.resolve_arm("cand", a.cand)
            if (
                a.base == "merge-base"
            ):  # an explicit choice, never a silent default: the branch point of the candidate and main
                a.base = subprocess.run(
                    ["git", "merge-base", "main", cand.commit],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                print(
                    f"yunshu-verify ab: --base merge-base picked {a.base[:12]} (git merge-base main {cand.commit[:12]})"
                )
            base = abrun.resolve_arm("base", a.base)
            if not a.base_not_ancestor_ok:
                abrun.check_base_ancestor(
                    base, cand
                )  # refused here, before detaching: a refusal inside ab.log left owners waiting for a run that never existed
        except (
            ValueError,
            KeyError,
            abrun.InfraError,
            subprocess.CalledProcessError,
        ) as e:
            print(f"yunshu-verify ab: {e}", file=sys.stderr)
            return 2
        rd = abrun.store_dir_for(a.label, cand, a.results)
        rd.mkdir(parents=True, exist_ok=True)
        pins = {
            "--base": base.commit if not Path(a.base).is_dir() else str(base.path),
            "--cand": cand.commit if not Path(a.cand).is_dir() else str(cand.path),
        }
        args, i, argv = (
            [],
            0,
            [x for x in sys.argv[2:] if x != "--detach"]
            if sys.argv[1:2] == ["ab"]
            else a.raw_argv,
        )
        while i < len(argv):
            flag = argv[i].split("=", 1)[0]
            if flag in pins:
                args.append(f"{flag}={pins[flag]}")
                i += 1 if "=" in argv[i] else 2
                continue
            args.append(argv[i])
            i += 1
        log = open(rd / "ab.log", "a")  # noqa: SIM115
        p = subprocess.Popen(
            [sys.executable, "-m", "yunshu_verify", "ab", *args],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=dict(os.environ, PYTHONPATH=f"{REPO_ROOT / 'python'}:{REPO_ROOT}"),
            cwd=str(REPO_ROOT),
        )
        print(
            f"detached pid {p.pid}; run dir {rd}\nfollow: yunshu-verify ab-status {rd}   yunshu-verify ab-wait {rd}"
        )
        return 0
    rc = _refactor_gate(
        a
    )  # in the run itself (a detached submission runs it in its child), never before validation
    if rc is not None:
        return rc
    _prefill_proxy_gate(a)
    if getattr(a, "skip_stages", ()):
        a.suite = ",".join(
            s for s in ab.parse_suite(a.suite)[1] if s not in a.skip_stages
        )
        if not a.suite:
            return 0
    if (
        (rc := _underpowered_cells(a)) is not None
    ):  # after the proxy gate: a cell it already skipped cannot be underpowered
        return rc
    if queue.TREE is None and not a.no_snapshot:
        queue.TREE = queue.snapshot_tree()
        print(f"harness tree: {queue.TREE}")
    return abrun.Runner(a, results=Path(a.results) if a.results else None).run()


def cmd_ab_worker(a) -> int:
    """What the queue job of one A/B round runs: the arm sessions in order, events appended to --events, a closing complete record."""
    events = Path(a.events)
    not_run: list[
        str
    ] = []  # a cell that never ran (a broken venv, a model that did not load) must not leave a job that looks done

    def emit(ev: dict) -> None:
        if ev["t"] == "cell" and ev.get("status") in ("NOT_RUN", "INFRA"):
            not_run.append(
                f"{ev['cell_id']} {ev.get('variant', '')} {ev['status']}: {'; '.join(ev.get('reasons') or ['no reason'])[:200]}"
            )
        elif ev["t"] == "session" and ev.get("status") == "INFRA":
            not_run.append(f"session {ev.get('session_id', '?')} INFRA")
        with events.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, sort_keys=True, default=str) + "\n")
        if ev["t"] == "cell":
            print(f"cell {ev['cell_id']} {ev['variant']} {ev['status']}", flush=True)

    spec = json.loads(Path(a.spec).read_text())
    abrun.worker(spec, emit)
    emit(
        {"t": "complete", "complete": True, "run_id": spec["run_id"]}
    )  # written first: the queue keys its retries on this record, not on the exit code
    if not_run:
        print(
            f"FAILED: {not_run[0]}"
            + (f" (+{len(not_run) - 1} more)" if len(not_run) > 1 else ""),
            flush=True,
        )
        return 3
    return 0


def cmd_speed_pairs_worker(a) -> int:
    """The queue job of the paired speed stage: both servers, interleaved blocks, one result event, a closing complete record."""
    from . import pairedspeed

    events = Path(a.events)

    def emit(ev: dict) -> None:
        with events.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, sort_keys=True, default=str) + "\n")
        if ev["t"] == "pair" and ev["block"] % 10 == 0:
            print(f"pair {ev['workload']} block {ev['block']}", flush=True)
        elif ev["t"] in (
            "hb",
            "plan",
            "arm",
        ):  # a heartbeat is the proof of life gpuq's stall clock reads
            print(json.dumps(ev, sort_keys=True), flush=True)

    spec = json.loads(Path(a.spec).read_text())
    try:
        pairedspeed.worker(spec, emit)
    except (
        pairedspeed.DeadlineExceeded
    ) as exc:  # not "complete": the parent rebuilds partial rows from the pair events
        emit({"t": "deadline", "why": str(exc)})
        print(f"FAILED: deadline: {exc}", flush=True)
        return 3
    emit({"t": "complete", "complete": True, "run_id": spec["run_id"]})
    return 0


def never_queued(d: Path) -> str | None:
    """The reason a run dir has no queued run: the last ``yunshu-verify ab:`` line of its ab.log (a refusal), or a plain statement; None when it queued."""
    if (d / "state.json").exists() or (d / "verdict.json").exists():
        return None
    log = d / "ab.log"
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    refusals = [x for x in lines if x.startswith("yunshu-verify ab:")]
    return (
        refusals[-1]
        if refusals
        else "no state.json: the run never queued a job (see ab.log)"
    )


def cmd_ab_status(a) -> int:
    d = _ab_dir(a.run)
    why = never_queued(d)
    if why is not None:
        print(f"REFUSED: {why}")
        return 2
    st = (
        json.loads((d / "state.json").read_text())
        if (d / "state.json").exists()
        else {}
    )
    v = d / "verdict.json"
    if v.exists():
        vv = json.loads(v.read_text())
        print(
            f"{st.get('label')} base {vv['base']['key']} cand {vv['cand']['key']} suite {vv['suite']}\nverdict {vv['overall']} (exit {vv['exit_code']})\n{d / 'verdict.md'}"
        )
        return 0
    alive = False
    try:
        os.kill(int(st.get("pid") or 0), 0)
        alive = True
    except (OSError, ValueError):
        pass
    jobs = st.get("jobs", {})
    print(
        f"{st.get('label')} {'running' if alive else 'NOT RUNNING (rerun the same command to resume)'}; jobs {len(jobs)} ({sum(1 for j in jobs.values() if j.get('final'))} finished)"
    )
    return 0


def cmd_ab_wait(a) -> int:
    d = _ab_dir(a.run)
    why = never_queued(d)
    if (
        why is not None and (d / "ab.log").exists()
    ):  # a detached run writes its refusal to ab.log within seconds; one that never queued must not be waited on
        time.sleep(3)
        why = never_queued(d)
        if why is not None and why.startswith("yunshu-verify ab:"):
            print(f"REFUSED: {why}")
            return 2
    t0 = time.monotonic()
    while True:
        v = d / "verdict.json"
        if v.exists():
            return int(json.loads(v.read_text())["exit_code"])
        st = (
            json.loads((d / "state.json").read_text())
            if (d / "state.json").exists()
            else {}
        )
        try:
            os.kill(int(st.get("pid") or 0), 0)
        except (OSError, ValueError):
            if st or time.monotonic() - t0 > 120:
                print(
                    "yunshu-verify ab-wait: the run process is gone without a verdict; rerun the same command to resume"
                )
                return 2
        time.sleep(10)


def cmd_ab_reprioritize(a) -> int:
    d = _ab_dir(a.run)
    st = json.loads((d / "state.json").read_text())
    gq = queue.gpuq_client()
    moved = [
        j["job"]
        for j in st.get("jobs", {}).values()
        if not j.get("final") and gq.reprioritize(j["job"], a.priority)
    ]
    print(f"priority {a.priority}; moved {len(moved)} queued job(s): {' '.join(moved)}")
    return 0


def cmd_preflight(a) -> int:
    """Changed files between two commits, the unit tests that touch them and the modules with none (CPU only; runs no tests)."""
    from . import preflight

    code, lines = preflight.run(a.base, a.cand)
    print("\n".join(lines))
    return code


def cmd_gate(a) -> int:
    """The release gate through gpuq: gate.sh stages one job each, the long suite through `ab`; results persist per commit."""
    from . import gate
    from .gpuq import InfraError

    try:
        return gate.run_gate(
            [x for x in a.stages.split(",") if x],
            resume=not a.fresh,
            priority=a.priority,
            repo=(abrun.resolve_arm("cand", a.ref).path if a.ref else None),
            label_prefix=a.label_prefix,
            extra_env={"GATE_ROOT": a.root} if a.root else None,
            cell_timeout_min=a.cell_timeout_min,
            log=lambda m: print(f"[gate] {m}", flush=True),
        )
    except InfraError as exc:  # the tool or the queue broke: exit 2 like `ab`, never a traceback with exit 1
        print(f"yunshu-verify gate: infra error: {exc}")
        return 2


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="yunshu-verify", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser(
        "coverage",
        help="map every manifest item to a test or an exclusion; exit 1 on a problem",
    )
    c.add_argument("--json", action="store_true")
    c.add_argument(
        "--list",
        metavar="STATUS",
        choices=STATUS_ORDER,
        help="list the items with this status",
    )
    c.add_argument(
        "--init-baseline",
        action="store_true",
        help="create baseline.json (refused when it exists)",
    )
    c.add_argument(
        "--shrink-baseline",
        action="store_true",
        help="drop baseline entries that are mapped or gone",
    )
    c.set_defaults(fn=cmd_coverage)
    om = sub.add_parser(
        "optmatrix",
        help="the optimization engagement matrix: each path_matrix optimization on each path with its proof (served cell, unit test, or nothing)",
    )
    om.add_argument(
        "--gaps",
        action="store_true",
        help="only the engaged optimizations no served cell proves",
    )
    om.add_argument("--strict", action="store_true", help="exit 1 when there is a gap")
    om.set_defaults(fn=cmd_optmatrix)
    tr = sub.add_parser(
        "tiers",
        help="cells per verification cost tier and the models that can run them",
    )
    tr.set_defaults(fn=cmd_tiers)
    m = sub.add_parser(
        "manifest", help="print every manifest item (id, source, detail)"
    )
    m.set_defaults(fn=cmd_manifest)
    rp_ = sub.add_parser("refactor-parity", help="every path the diff deletes has a PARITY.tsv row (deletion keeps function)")
    rp_.add_argument("--base", default="main", help="the base ref (default main); the diff is base...cand")
    rp_.add_argument("--cand", default="HEAD")
    rp_.add_argument("--parity", default="/Volumes/P5Plus/yunshu-build/lead/audit_1124/PARITY.tsv")
    rp_.set_defaults(fn=cmd_refactor_parity)
    s = sub.add_parser(
        "migrate-status",
        help="old tools' checks: how many the new system has taken over",
    )
    s.add_argument(
        "--table", action="store_true", help="print the migration table row by row"
    )
    s.set_defaults(fn=cmd_migrate_status)
    r = sub.add_parser(
        "run",
        help="run cells: the in-process ones, or a model's session on the helper Mac",
    )
    r.add_argument(
        "--tier", choices=("quick", "merge", "release", "nightly", "bringup")
    )
    r.add_argument(
        "--only", action="append", metavar="GLOB", help="cell id glob (repeatable)"
    )
    r.add_argument(
        "--cost",
        type=int,
        choices=(0, 1, 2),
        help="verification cost tier: only the cells whose declared cost is at most this (0 CPU in-process, 1 tiny checkpoint, 2 real model); a tiny:// model runs cost 1 at most anyway",
    )
    r.add_argument(
        "--model",
        metavar="ID",
        help="catalog model id: run its server session instead of the in-process cells",
    )
    r.add_argument(
        "--device",
        choices=("m3",),
        default="m3",
        help="where the model session runs (the helper Mac)",
    )
    r.add_argument(
        "--models-dir", help="local directory holding the checkpoint to sync"
    )
    r.add_argument(
        "--no-lock",
        action="store_true",
        help="skip the helper's job lock (only while a CPU-only job holds it and nothing else uses the helper's GPU)",
    )
    r.add_argument(
        "--results",
        metavar="DIR",
        help="result store root (default: YUNSHU_VERIFY_RESULTS or the P5Plus store)",
    )
    r.set_defaults(fn=cmd_run)
    se = sub.add_parser(
        "session",
        help="serve one catalog model and run all of its cells (what m3run and gpuq invoke)",
    )
    se.add_argument("--model", required=True)
    se.add_argument("--run-id", required=True)
    se.add_argument(
        "--tier", choices=("quick", "merge", "release", "nightly", "bringup")
    )
    se.add_argument("--only", action="append", metavar="GLOB")
    se.add_argument(
        "--cost",
        type=int,
        choices=(0, 1, 2),
        help="verification cost tier: only the cells whose declared cost is at most this (0 CPU in-process, 1 tiny checkpoint, 2 real model); a tiny:// model runs cost 1 at most anyway",
    )
    se.add_argument("--models-dir")
    se.add_argument(
        "--events",
        metavar="FILE",
        help="append events to FILE (what a GPU-queue job does) instead of printing them",
    )
    se.add_argument(
        "--skip-done",
        action="store_true",
        help="with --events: skip cells the file already has a result for (resume after a killed job)",
    )
    se.add_argument(
        "--record-golden",
        action="store_true",
        help="golden cells record the golden of this model where none exists (that run is INCONCLUSIVE)",
    )
    se.set_defaults(fn=cmd_session)
    g = sub.add_parser(
        "gpu",
        help="queue one model's session as one gpuq job, wait, and store the results",
    )
    g.add_argument("--model", required=True)
    g.add_argument(
        "--tier", choices=("quick", "merge", "release", "nightly", "bringup")
    )
    g.add_argument("--only", action="append", metavar="GLOB")
    g.add_argument(
        "--cost",
        type=int,
        choices=(0, 1, 2),
        help="verification cost tier: only the cells whose declared cost is at most this (0 CPU in-process, 1 tiny checkpoint, 2 real model); a tiny:// model runs cost 1 at most anyway",
    )
    g.add_argument("--priority", type=int, default=3)
    g.add_argument(
        "--label",
        help="gpuq job label prefix (the job is named <label>-<model>; gpuq refuses a duplicate active label), e.g. verify2-nightly",
    )
    g.add_argument(
        "--timing",
        action="store_true",
        help="queue with --quiet; a contended job makes its timing cells INCONCLUSIVE",
    )
    g.add_argument("--models-dir")
    g.add_argument("--results", metavar="DIR")
    g.add_argument(
        "--record-golden",
        action="store_true",
        help="golden cells record the golden of this model where none exists (that run is INCONCLUSIVE)",
    )
    g.add_argument(
        "--no-snapshot",
        action="store_true",
        help="run the session from this checkout instead of a frozen copy of HEAD",
    )
    g.set_defaults(fn=cmd_gpu)
    re_ = sub.add_parser(
        "refequiv",
        help="refactor equivalence: Metal dispatch trace + host overhead per round, base vs cand (decides whether speed pairs are needed)",
    )
    re_.add_argument("--base", required=True, help="git ref or checkout")
    re_.add_argument(
        "--cand", required=True, help="git ref or checkout (pinned to its commit)"
    )
    re_.add_argument("--model", required=True, help="catalog model id")
    re_.add_argument(
        "--mode",
        action="append",
        choices=("mtp", "dflash", "plain"),
        help="default: mtp, plus dflash when the model has the trait",
    )
    re_.add_argument("--reps", type=int, default=12)
    re_.add_argument("--steps", type=int, default=24)
    re_.add_argument("--ctx", type=int, default=1024)
    re_.add_argument(
        "--prefill-nth",
        type=int,
        default=1,
        help="capture the n-th prefill step (2+ with --ctx above one step: a chunk with a non-empty KV)",
    )
    re_.add_argument("--base-env", action="append", default=[], metavar="K=V")
    re_.add_argument("--cand-env", action="append", default=[], metavar="K=V")
    re_.add_argument("--priority", type=int, default=2)
    re_.add_argument("--models-dir")
    re_.add_argument("--results")
    re_.set_defaults(fn=cmd_refequiv)
    ni = sub.add_parser(
        "nightly",
        help="the nightly tier over the catalog's nightly models, idle-gated, inside a GPU budget",
    )
    ni.add_argument("--budget-min", type=float, default=120)
    ni.add_argument("--priority", type=int, default=-1)
    ni.add_argument("--dry-run", action="store_true")
    ni.add_argument(
        "--day",
        choices=nightly.DAY_CHOICES,
        default="all",
        help="rotation: auto = today's weekday; a weekday = its models (untagged models run every night); all = every nightly model",
    )
    ni.add_argument(
        "--report",
        action="store_true",
        help="compare each nightly model's latest run with the previous one; exit 1 on a PASS cell that now fails",
    )
    ni.add_argument("--models-dir")
    ni.add_argument("--results", metavar="DIR")
    ni.set_defaults(fn=cmd_nightly)
    ca = sub.add_parser(
        "cold-ab",
        help="measure whether a session's prompt-cold TTFT equals a fresh process's first request (one gpuq job)",
    )
    ca.add_argument("--model", required=True)
    ca.add_argument("--reps", type=int, default=3)
    ca.add_argument("--priority", type=int, default=3)
    ca.add_argument("--timeout-min", type=float, default=15)
    ca.add_argument("--models-dir")
    ca.add_argument("--results", metavar="DIR")
    ca.set_defaults(fn=cmd_cold_ab)
    cw = sub.add_parser("cold-ab-worker", help="the queue job of cold-ab")
    cw.add_argument("--model", required=True)
    cw.add_argument("--run-id", required=True)
    cw.add_argument("--events", required=True)
    cw.add_argument("--reps", type=int, default=3)
    cw.add_argument("--models-dir")
    cw.set_defaults(fn=cmd_cold_ab_worker)
    ab_ = sub.add_parser(
        "ab",
        help="candidate against base: paired rounds, one load per arm per round, one verdict (replaces `yv ab`)",
    )
    ab_.add_argument(
        "--base",
        required=True,
        help="git ref or checkout directory, or merge-base (the branch point of the candidate and main; the sha it picked is printed)",
    )
    ab_.add_argument("--cand", required=True, help="git ref or checkout directory")
    ab_.add_argument(
        "--model", required=True, help="catalog model id or checkpoint directory"
    )
    ab_.add_argument(
        "--suite", help=f"{sorted(ab.SUITES)} or a comma list of {sorted(ab.STAGES)}"
    )
    ab_.add_argument("--quick", action="store_true", help="suite quick")
    ab_.add_argument(
        "--no-ref-cache",
        action="store_true",
        help="always run the base arm (default: its deterministic captures come from the reference cache when one exists for this checkpoint, base commit and device class)",
    )
    ab_.add_argument("--label", required=True, help="names the run directory")
    ab_.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="K=V",
        help="server setting, both arms",
    )
    ab_.add_argument(
        "--cand-env",
        action="append",
        default=[],
        metavar="K=V",
        help="server setting, candidate only",
    )
    ab_.add_argument(
        "--base-env",
        action="append",
        default=[],
        metavar="K=V",
        help="server setting, base only",
    )
    ab_.add_argument(
        "--reps",
        type=int,
        help="paired rounds of the timing stages (default 4, minimum 4: fewer cannot reach significance)",
    )
    ab_.add_argument(
        "--speed-tol", type=float, help="percent regression tolerance (default 2)"
    )
    ab_.add_argument("--ctx", help="TTFT sizes in tokens, e.g. 1024,8192")
    ab_.add_argument(
        "--conc-streams",
        help="conc stage: simultaneous stream counts, e.g. 1,2,4,8 (default 1,2)",
    )
    ab_.add_argument(
        "--followup-drift-ok",
        action="store_true",
        help="turn-2 digests may differ between base and cand when the token counts are equal (the follow-up resumes from the reply's decode KV); spec on/off stays strict",
    )
    for flag, doc in (
        (
            "--input-change-ok",
            "items whose prompt token count differs between base and cand (a deliberate tokenization change) are listed instead of failing identity",
        ),
        (
            "--arith-change-ok",
            "base != cand digests (a kernel change that alters arithmetic) are listed, and the run then REQUIRES kld_ref and kld_ref_decode to pass",
        ),
        (
            "--spec-mode-change-ok",
            "base and cand engage different speculative modes on purpose: cand spec on == off is checked strictly, base vs cand digests are skipped",
        ),
    ):
        ab_.add_argument(flag, action="store_true", help=doc)
    ab_.add_argument(
        "--engaged",
        action="append",
        default=[],
        metavar="SPEC",
        help="smoke must see the candidate path: log:REGEX | spec:MODE",
    )
    ab_.add_argument(
        "--mmlu-n",
        type=int,
        dest="mmlu_n",
        help="quality: paired MMLU-Pro items (default 200; 300 for quality-think)",
    )
    ab_.add_argument(
        "--quality-thinking",
        action="store_true",
        help="quality: thinking-mode MMLU-Pro with 16K-token replies",
    )
    ab_.add_argument(
        "--probe-ms-tol",
        type=float,
        dest="probe_ms_tol",
        help="probe: ms/round tolerance in percent (default 3)",
    )
    ab_.add_argument(
        "--refactor",
        action="store_true",
        help="run refactor equivalence first (automatic for a candidate commit whose subject starts 'refactor' or that carries 'Lossless: yes')",
    )
    ab_.add_argument(
        "--no-refequiv", action="store_true", help="skip the refactor equivalence gate"
    )
    ab_.add_argument(
        "--allow-underpowered",
        action="store_true",
        help="run paired-speed cells the history says cannot reach significance instead of refusing the submit (M30)",
    )
    ab_.add_argument(
        "--drop-underpowered",
        action="store_true",
        help="skip the paired-speed cells whose recorded MDE for this model is above the tolerance (M30)",
    )
    ab_.add_argument(
        "--no-layerdiff",
        action="store_true",
        help="do not localize the first diverging layer after an identity FAIL (M33)",
    )
    ab_.add_argument(
        "--no-spec-off",
        action="store_true",
        help="skip the candidate spec-off arm (spec on == off)",
    )
    ab_.add_argument(
        "--base-not-ancestor-ok",
        action="store_true",
        help="run although the base has commits the candidate lacks",
    )
    ab_.add_argument("--priority", type=int, default=3)
    ab_.add_argument(
        "--budget-min",
        type=float,
        help="stop queueing rounds after this many GPU minutes (the verdict is then INCONCLUSIVE)",
    )
    ab_.add_argument(
        "--detach",
        action="store_true",
        help="return at once; follow with ab-status / ab-wait",
    )
    ab_.add_argument("--models-dir")
    ab_.add_argument("--results", metavar="DIR")
    ab_.add_argument(
        "--no-snapshot",
        action="store_true",
        help="run the harness from this checkout instead of a frozen copy of HEAD",
    )
    ab_.set_defaults(fn=cmd_ab)
    aw = sub.add_parser("ab-worker", help="the queue job of one A/B round")
    aw.add_argument("--spec", required=True)
    aw.add_argument("--events", required=True)
    aw.set_defaults(fn=cmd_ab_worker)
    pw = sub.add_parser(
        "speed-pairs-worker", help="the queue job of the paired speed stage of ab"
    )
    pw.add_argument("--spec", required=True)
    pw.add_argument("--events", required=True)
    pw.set_defaults(fn=cmd_speed_pairs_worker)
    for name, fn_, doc in (
        ("ab-status", cmd_ab_status, "state of an A/B run"),
        (
            "ab-wait",
            cmd_ab_wait,
            "block until an A/B run has a verdict (exit code = the verdict's)",
        ),
    ):
        q = sub.add_parser(name, help=doc)
        q.add_argument("run", help="run directory or name")
        q.set_defaults(fn=fn_)
    rp = sub.add_parser(
        "ab-reprioritize", help="move a live A/B run's queued jobs to another priority"
    )
    rp.add_argument("run")
    rp.add_argument("priority", type=int)
    rp.set_defaults(fn=cmd_ab_reprioritize)
    pf = sub.add_parser(
        "preflight",
        help="changed python modules without a unit test between two commits (CPU only; runs no tests)",
    )
    pf.add_argument("--base", required=True)
    pf.add_argument("--cand", required=True)
    pf.set_defaults(fn=cmd_preflight)
    gt = sub.add_parser(
        "gate",
        help="release gate through gpuq with per-stage persistence (rerun skips stages that passed on this commit)",
    )
    gt.add_argument("--fresh", action="store_true", help="rerun every stage")
    gt.add_argument(
        "--stages",
        default="install,serve-27b,families,agent-sessions,long,soak-mmlu,soak-realistic",
    )
    gt.add_argument("--priority", type=int, default=0)
    gt.add_argument(
        "--ref", help="verify this pinned commit instead of the current tree"
    )
    gt.add_argument(
        "--label-prefix",
        default=None,
        help="gpuq job owner prefix (default: VERIFY_LABEL_PREFIX, GPUQ_OWNER, then infra)",
    )
    gt.add_argument("--root", help="isolated gate install/cache root")
    gt.add_argument(
        "--cell-timeout-min",
        type=float,
        help="hard timeout for gate.sh jobs (not the long suite); use measured runtimes",
    )
    gt.set_defaults(fn=cmd_gate)
    pr = sub.add_parser(
        "probe",
        help="a candidate-only probe script as one gpuq job (console, toolparse, lane_bandwidth, qwen4_mtp, searchrank, telemetry, telemetry-tiny, client_compat)",
    )
    pr.add_argument(
        "name",
        choices=(
            "console",
            "toolparse",
            "lane_bandwidth",
            "qwen4_mtp",
            "searchrank",
            "telemetry",
            "telemetry-tiny",
            "client_compat",
        ),
    )
    pr.add_argument("--cand", default="HEAD", help="git ref or checkout directory")
    pr.add_argument(
        "--model",
        help="checkpoint directory (not needed for qwen4_mtp, telemetry-tiny, client_compat)",
    )
    pr.add_argument("--priority", type=int, default=3)
    pr.add_argument("--results", metavar="DIR")
    pr.set_defaults(fn=cmd_probe)
    cp = sub.add_parser(
        "compare",
        help="one fullcmp competitor batch (B1, B2, B4) as ONE gpuq job running fullcmp_run.py --inline; PASS only when the audit and every planned record hold",
    )
    cp.add_argument("--batch", required=True, choices=("B1", "B2", "B4"))
    cp.add_argument(
        "--manifest", help="expected-cell manifest (default: the fullcmp-1103 manifest)"
    )
    cp.add_argument("--priority", type=int, default=1)
    cp.add_argument("--results", metavar="DIR")
    cp.set_defaults(fn=cmd_compare)
    ms = sub.add_parser(
        "m3sweep",
        help="correctness sweep on the helper Mac: one m3run session per key of the committed ref (replaces scripts/dev/m3sweep)",
    )
    ms.add_argument(
        "--commit",
        default="HEAD",
        help="the commit to sweep (a clean worktree of it runs on the helper)",
    )
    ms.add_argument(
        "--only",
        action="append",
        help="plan key(s), comma list or repeated (default: all 14)",
    )
    ms.add_argument(
        "--dry-run",
        action="store_true",
        help="print each key's local argv and checkpoints; run nothing",
    )
    ms.add_argument("--results", metavar="DIR")
    ms.set_defaults(fn=cmd_m3sweep)
    ru = sub.add_parser("runs", help="recent runs and their verdicts")
    ru.add_argument("--limit", type=int, default=10)
    ru.add_argument("--results", metavar="DIR")
    ru.set_defaults(fn=cmd_runs)
    ri = sub.add_parser("reindex", help="rebuild the sqlite index from the event files")
    ri.add_argument("--results", metavar="DIR")
    ri.set_defaults(fn=cmd_reindex)
    rc = sub.add_parser(
        "recalibrate-est",
        help="print each cell's declared est_s against the value recalibrated from stored runs; writes nothing",
    )
    rc.add_argument("--model", required=True)
    rc.add_argument("--results", metavar="DIR")
    rc.set_defaults(fn=cmd_recalibrate_est)
    a = ap.parse_args(argv)
    from .interpreter import require

    if require(a.cmd):  # the interpreter the queued jobs launch with must import the engine's dependencies
        return 2
    a.raw_argv = list(sys.argv[2:] if argv is None else argv[1:])
    return cast("int", a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
