"""refequiv and cold A/B commands of yunshu-verify. Split from cli.py; ``cli`` re-exports every command so ``cli.cmd_x`` stays the patch point."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from . import (
    REPO_ROOT,
    abrun,
    coldab,
    queue,
    runner,
    session,
    target,
)
from .gpuq import Gpuq, InfraError
from .store import ResultStore, default_root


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


def learned_timeout_min(
    model_id: str,
    declared_min: int,
    jobs_dir: Path | None = None,
    days: int = 14,
    min_runs: int = 3,
) -> tuple[int, str]:
    """The timeout a refequiv job of this model declares: the 95th percentile of what its finished gpuq jobs (any probe, any pair of the
    last ``days`` days: the whole job, load and both trees included, not the probe's own wall_s) really ran x 1.5 + 3 min, never above the
    catalog / static value and never below 10 min. Two FN jobs declared 42 min while 54 earlier runs took at most 10 (2026-11-28): the
    declared value inflates the queue's estimate and its memory reservation. The catalog value when fewer than ``min_runs`` jobs exist."""
    from .gpuq import gpuq_dir

    jobs_dir = jobs_dir or gpuq_dir() / "jobs"
    prefix = f"verify2-refequiv-{model_id}-"
    took: list[float] = []
    for day in range(days):
        stamp = time.strftime("%m%d", time.localtime(time.time() - day * 86400))
        for f in [
            *jobs_dir.glob(f"{stamp}-*.json"),
            *(jobs_dir / "archive").glob(f"{stamp}-*.json"),
        ]:
            try:
                j = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if (
                str(j.get("label", "")).startswith(prefix)
                and j.get("state") == "done"
                and j.get("rc") in (0, None)
                and j.get("started")
                and j.get("ended")
            ):
                took.append(float(j["ended"]) - float(j["started"]))
    if len(took) < min_runs:
        return (
            declared_min,
            f"{declared_min} min declared ({len(took)} earlier job(s), need {min_runs})",
        )
    xs = sorted(took)
    p95 = xs[min(len(xs) - 1, -(-95 * len(xs) // 100) - 1)]
    learned = min(declared_min, max(10, int(p95 * 1.5 / 60) + 3))
    return (
        learned,
        f"{learned} min (p95 {p95 / 60:.1f} min of {len(xs)} finished jobs x 1.5 + 3, declared {declared_min})",
    )


def default_modes(entry: dict) -> list[str]:
    """The probe modes of a catalog entry. ``mtp`` pins the drafter on both trees, so a commit that changes the DEFAULT drafter (b62827a40: Flash-Next
    DFlash -> MTP head) is invisible to it: the second mode runs with nothing pinned (``dflash`` where the model has the trait, else ``default``)."""
    return ["mtp", "dflash" if "dflash" in entry.get("traits", ()) else "default"]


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
        for arm in (base, cand):
            target.preflight_tree(arm.path, arm.python)  # CPU, before the GPU job
    except (
        abrun.InfraError
    ) as exc:  # a refusal at submit: a clean message and exit 2, like `ab`
        print(f"refequiv: {exc}", file=sys.stderr)
        return 2
    if (
        queue.TREE is None
        # PM-SNAPSHOT-RULE: the queued job runs the tool from a frozen copy, not the live worktree
    ):
        queue.TREE = queue.snapshot_tree()
        print(f"refequiv tool tree: {queue.TREE}")
    tool_tree = queue.TREE
    modes = a.mode or default_modes(entry)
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
    if getattr(a, "no_base_cache", False):
        argv.append("--no-base-cache")
    serial = serial_needed(entry_mem)
    # two resident copies do not fit the job: one worker at a time, and the reservation is one copy
    if serial:
        argv.append("--serial")
    timeout_min, why_timeout = learned_timeout_min(
        entry["id"],
        int(
            entry.get("refequiv_timeout_min")
            or 10 + 6 * len(modes) + (20 if serial else 0)
        ),
    )
    print(f"refequiv timeout: {why_timeout}")
    g = Gpuq()
    g.gate = bool(
        getattr(a, "gate", False)
        # a merge / refactor gate leads its priority (gpuq --gate), ahead of measurement jobs
    )
    jid = g.submit(refequiv_label(entry["id"], base.commit, cand.commit, tag), ["env", f"PYTHONPATH={tool_tree}/python", *argv], timeout_min=timeout_min,
                   mem_gb=entry_mem * (1 if serial else 2), priority=a.priority, quiet=True, supersede=True)  # fmt: skip
    print(
        f"refequiv {base.commit[:8]} -> {cand.commit[:8]} on {entry['id']} ({','.join(modes)}): gpuq job {jid}"
    )
    job = g.wait(
        jid,
        progress=lambda j, waited: print(
            f"refequiv: gpuq job {j.id} {j.state} (p{a.priority}, {waited / 60:.0f} min so far)",
            flush=True,
        ),
    )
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


def cmd_blocks(a) -> int:
    """MS-138: per-block contracts. Default: submit one raw capture job per model (gpuq, one op per command buffer, every cell of the model's plan);
    ``--run``: submit what is missing, wait, and check the contract (the nightly / pre-merge cell, exit 0 only when every planned cell holds);
    ``--check`` / ``--write``: attribute the captures of ``--commit`` (check / re-baseline); ``--noise``: spread between two captures of one commit."""
    from . import blocksrun as br
    from .refequiv import blocks as bk

    wanted = [
        m
        for m in (br.TIER1 if a.run and not a.model else bk.PLANS)
        if not a.model or m in a.model
    ]
    if not wanted:
        print(
            f"blocks: no plan for {a.model}; plans: {sorted(bk.PLANS)}", file=sys.stderr
        )
        return 2
    results = a.results or default_root()
    if a.check or a.write or a.noise:
        base = Path(results) / "blocks"
        commit = (
            a.commit
            or max(
                (d.name.split("-r")[0] for d in base.iterdir() if d.is_dir()),
                key=lambda n: (base / n).stat().st_mtime,
                default=None,
            )
            if base.is_dir()
            else None
        )
        if not commit:
            print(
                f"blocks: no captures under {base} (run `yunshu-verify blocks` first)",
                file=sys.stderr,
            )
            return 2
        rc, lines = (
            br.noise_report(results, commit, wanted, a.models_dir)
            if a.noise
            else br.check(results, commit, wanted, a.models_dir, write=a.write)
        )
        print(*lines, sep="\n", file=sys.stderr if rc else sys.stdout)
        return rc
    try:
        if a.run:
            ok, why, where = br.run(wanted, a.tree, a.models_dir, results, a.priority)
            print(f"blocks: {'PASS' if ok else 'FAIL'} {where}")
            for w in why:
                print(f"  {w}", file=sys.stderr)
            return 0 if ok else 1
        commit, jobs = br.submit(
            wanted, a.tree, a.models_dir, results, a.priority, rep=a.rep, fresh=a.fresh
        )
    except (abrun.InfraError, InfraError) as exc:
        print(f"blocks: {exc}", file=sys.stderr)
        return 2
    for mid, jid in jobs.items():
        print(
            f"blocks {mid}: "
            + (
                f"gpuq job {jid} -> {br.capture_root(results, commit, a.rep) / mid}"
                if jid
                else f"already captured at {commit}"
            ),
            flush=True,
        )
    return 0


def cmd_contracts(a) -> int:
    """MS-138: capture the per-block performance contract rows (one gpuq job per model and mode, one op per command buffer) and check them against
    docs/reports/BLOCK_CONTRACTS.json (--check, the default) or re-baseline the file from them (--write)."""
    from .refequiv import contracts as ct
    from .refequiv.runner import serial_needed, streamed_footprint  # noqa: F401

    path = REPO_ROOT / "docs" / "reports" / "BLOCK_CONTRACTS.json"
    doc: dict[str, Any] = (
        ct.load(path) if path.exists() else {"schema": ct.SCHEMA, "rows": {}}
    )
    wanted = [(m, mode) for m, mode in ct.ROWS if not a.model or m in a.model]
    if not wanted:
        print(
            f"contracts: no row for {a.model}; rows: {sorted({m for m, _ in ct.ROWS})}",
            file=sys.stderr,
        )
        return 2
    try:
        arm = abrun.resolve_arm("cand", a.tree, pin=True)
        target.preflight_tree(arm.path, arm.python)
    except abrun.InfraError as exc:
        print(f"contracts: {exc}", file=sys.stderr)
        return 2
    if queue.TREE is None:
        queue.TREE = queue.snapshot_tree()
    outdir = Path(a.results or default_root()) / "contracts" / arm.commit[:8]
    outdir.mkdir(parents=True, exist_ok=True)
    g = Gpuq()
    jobs: list[tuple[str, str, str | None, Path]] = []
    for mid, mode in wanted:
        # captures a finished job already wrote (its submitting command died): read, never resubmit
        if a.harvest:
            jobs.append((mid, mode, None, outdir / f"{mid}-{mode}.json"))
            continue
        entry = session.catalog_entry(mid)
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
                f"contracts: {mid}: checkpoint {entry['dir']} not found",
                file=sys.stderr,
            )
            continue
        mem, env = streamed_footprint(entry)
        out = outdir / f"{mid}-{mode}.json"
        out.unlink(missing_ok=True)
        argv = [
            sys.executable,
            "-m",
            "yunshu_verify.refequiv.contracts",
            "--tree",
            str(arm.path),
            "--model",
            str(model_dir),
            "--mode",
            mode,
            "--out",
            str(out),
        ]
        jid: str | None = g.submit(f"verify2-contracts-{mid}-{mode}-{arm.commit[:7]}", ["env", f"PYTHONPATH={queue.TREE}/python", *[f"{k}={v}" for k, v in env.items()], *argv],
                       timeout_min=int(entry.get("refequiv_timeout_min") or 25), mem_gb=mem, priority=a.priority, quiet=True, supersede=True)  # fmt: skip
        print(f"contracts {mid} {mode}: gpuq job {jid}", flush=True)
        jobs.append((mid, mode, jid, out))
    bad = 0
    for mid, mode, jid, out in jobs:
        if jid:
            g.wait(jid)
        if not out.exists():
            print(f"{mid}:{mode}: no capture written", file=sys.stderr)
            bad += 1
            continue
        row = json.loads(out.read_text())
        k = ct.key(mid, mode)
        if a.write:
            doc["rows"][k] = ct.baseline(row, arm.commit)
            print(
                f"{k}: baselined at {arm.commit[:8]} ({row['decode']['dispatches']} decode dispatches)"
            )
        elif k not in doc["rows"]:
            print(f"{k}: no contract row yet (run with --write)")
            bad += 1
        else:
            why = ct.check(doc["rows"][k], row)
            print(f"{k}: {'FAIL ' + '; '.join(why) if why else 'holds'}")
            bad += bool(why)
    if a.write:
        doc["schema"] = ct.SCHEMA
        path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        print(f"wrote {path}")
    return 1 if bad else 0


def cmd_hol_probe(a) -> int:
    """MS-137: the head-of-line probe as one gpuq job (the 27B and one model of every other modality on one server)."""
    from . import hol

    out = (
        Path(a.results or default_root())
        / "hol"
        / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    if queue.TREE is None:
        queue.TREE = queue.snapshot_tree()
    g = Gpuq()
    entry = session.catalog_entry("qwen3.8-27b-oq4e-mtp")
    argv = [
        sys.executable,
        "-m",
        "yunshu_verify.hol",
        "--out",
        str(out),
        *(["--models-dir", a.models_dir] if a.models_dir else []),
    ]
    jid = g.submit(f"verify2-hol-probe-{out.stem}", ["env", f"PYTHONPATH={queue.TREE}/python", *argv], timeout_min=120,
                   mem_gb=float(entry.get("mem_gb", 46)) + 30, priority=a.priority, quiet=True, supersede=True)  # fmt: skip
    print(f"hol-probe: gpuq job {jid}", flush=True)
    job = g.wait(
        jid,
        progress=lambda j, waited: print(
            f"refequiv: gpuq job {j.id} {j.state} (p{a.priority}, {waited / 60:.0f} min so far)",
            flush=True,
        ),
    )
    print(g.log_tail(jid, 30))
    if not out.exists():
        print(f"no result written ({job.state} rc={job.rc})", file=sys.stderr)
        return 2
    res = json.loads(out.read_text())
    print(hol.describe(res))
    return 1 if res.get("failures") or res.get("verdict") != "PASS" else 0
