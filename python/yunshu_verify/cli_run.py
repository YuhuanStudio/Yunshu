"""Run / session / gpu / nightly / gate commands of yunshu-verify. Split from cli.py; ``cli`` re-exports every command so ``cli.cmd_x`` stays the patch point."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import (
    abrun,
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
from .sources.models import load_catalog
from .store import ResultStore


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
        # a session over its tier's GPU budget is reported, never waved through
        verdict = "INCONCLUSIVE"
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
            cells=runner.tally([c["status"] for c in cells]),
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
        rc = m3.run_on_m3(
            entry,
            run_id,
            a.tier,
            a.only or [],
            emit,
            a.models_dir,
            a.no_lock,
            getattr(a, "cost", None),
        )
        # exit 1 / 4 = the session ran out and a cell FAILed / was INCONCLUSIVE (cmd_session): those are verdicts, not an INFRA run
        failed = (
            rc not in SessionExit.ran_to_a_verdict or not complete[0]
        )  # a helper run that ended without its closing record proves nothing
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


class SessionExit:
    """Exit codes of ``cmd_session`` (a closing ``complete`` record is always written first)."""

    ok, not_run, fail, inconclusive, nothing = 0, 3, 1, 4, 5
    ran_to_a_verdict = (0, 1, 4, 5)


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
        # a requested cell that never ran, or a session that did not finish, is never a successful job
    ] = []

    not_green: dict[str, list[str]] = {"FAIL": [], "INCONCLUSIVE": []}
    statuses: list[str] = []

    def emit(ev: dict) -> None:
        if ev["t"] == "cell":
            statuses.append(str(ev.get("status")))
        if ev["t"] == "cell" and ev.get("status") in not_green:
            not_green[ev["status"]].append(ev["cell_id"])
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
        # the closing record is written first, so a non-zero exit never makes the queue rerun the job: 3 a cell never ran, 1 a cell FAIL, 4 a cell INCONCLUSIVE
    )
    if not_run:
        print(
            f"FAILED: {not_run[0]}"
            + (f" (+{len(not_run) - 1} more)" if len(not_run) > 1 else ""),
            flush=True,
        )
        return SessionExit.not_run
    # fail closed: a queue view of this job must not read green
    for status, rc in (
        ("FAIL", SessionExit.fail),
        ("INCONCLUSIVE", SessionExit.inconclusive),
    ):
        if not_green[status]:
            print(
                f"session verdict: {len(not_green[status])} {status}: {' '.join(not_green[status][:5])}",
                flush=True,
            )
            return rc
    # a resumed session may have had nothing left to run: the run that collects all its cells judges that
    if "PASS" not in statuses and not (a.skip_done and events and _done_cells(events)):
        print(
            f"session verdict: {runner.NOTHING} ({runner.tally_line(statuses)})",
            flush=True,
        )
        return SessionExit.nothing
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
    want = getattr(a, "device", "auto")
    lane, why = (
        m3.lane_choice(entry, plan.run, a.timing, a.record_golden)
        if want == "auto"
        else (want, "--device")
    )
    if lane == "m3":
        try:
            m3.preflight(entry, a.models_dir)
        except ValueError as exc:
            if want == "m3":
                print(f"yunshu-verify gpu: {exc}", file=sys.stderr)
                return 2
            lane, why = "m5", f"M3 not usable ({exc})"
    print(f"lane: {lane} ({why})")
    if lane == "m3":
        import argparse

        return cmd_run(
            argparse.Namespace(
                model=a.model,
                device="m3",
                tier=a.tier,
                only=a.only,
                results=a.results,
                models_dir=a.models_dir,
                no_lock=False,
                cost=getattr(a, "cost", None),
            )
        )
    if queue.TREE is None and not getattr(a, "no_snapshot", False):
        queue.TREE = queue.snapshot_tree()
        print(f"session tree: {queue.TREE}")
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
        over_budget=queue.over_budget(gpu_s, a.tier, entry),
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
            waive=dict(w.partition("=")[::2] for w in a.waive),
            waived_by=a.waived_by,
            log=lambda m: print(f"[gate] {m}", flush=True),
        )
    # the tool or the queue broke: exit 2 like `ab`, never a traceback with exit 1
    except InfraError as exc:
        print(f"yunshu-verify gate: infra error: {exc}")
        return 2


def cmd_release(a) -> int:
    """The release tier as one resumable plan: model sessions (gpu --tier release) plus the gate's serve-27b / soak stages; --dry-run lists them."""
    from . import release
    from .gpuq import InfraError

    tree, _branch, dirty = runner.git_state()
    plan = release.build_plan(
        tree,
        models=a.models,
        priority=a.priority,
        label=a.label,
        models_dir=a.models_dir,
        results=a.results,
    )
    print("\n".join(release.render(plan)))
    if a.dry_run or plan.problems:
        return 2 if plan.problems else 0
    # the jobs run against the live checkout: a pass on uncommitted edits is not a pass of this commit
    if dirty:
        print(
            "yunshu-verify release: the working tree has uncommitted changes; commit or stash them (a pass would be recorded for HEAD, not for these edits)"
        )
        return 2
    root = ResultStore(a.results).root
    try:
        return release.run_plan(
            plan,
            release.state_path(root, tree),
            release.subprocess_runner(root / "release" / f"rel-{tree[:12]}" / "logs"),
            retry_failed=a.retry_failed,
            waive=dict(w.partition("=")[::2] for w in a.waive),
            waived_by=a.waived_by,
            log=lambda m: print(f"[release] {m}", flush=True),
        )
    except InfraError as exc:
        print(f"yunshu-verify release: infra error: {exc}")
        return 2
