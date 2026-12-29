"""A/B commands of yunshu-verify (ab, its workers, status / wait / reprioritize, train) and their pre-run gates. Split from cli.py; ``cli`` re-exports every command so ``cli.cmd_x`` stays the patch point."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import (
    REPO_ROOT,
    ab,
    abrun,
    harness,
    paths,
    queue,
    session,
)
from .cli_refequiv import cmd_refequiv
from .store import default_root


def _ab_dir(spec: str) -> Path:
    p = Path(spec)
    if not p.is_dir():
        p = Path(a_root()) / "ab" / spec
    if not p.is_dir():
        raise SystemExit(f"yunshu-verify: no such A/B run: {spec}")
    return p


def a_root() -> Path:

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


def _same_tree(a) -> bool:
    """Base and candidate resolve to the same tree (the same commit, or commits with identical content): only the environment can
    differ, so a dispatch-trace probe of the code has nothing to compare and its GPU job would be wasted."""
    try:
        base = abrun.resolve_arm("base", a.base, pin=True).commit
        cand = abrun.resolve_arm("cand", a.cand, pin=True).commit
        if base == cand:
            return True
        return abrun.git("rev-parse", f"{base}^{{tree}}") == abrun.git(
            "rev-parse", f"{cand}^{{tree}}"
        )
    except (ValueError, abrun.InfraError):
        return False


def cmd_train(a) -> int:
    """One integration head for N READY branches and one impact-selected gate set; a failing train is bisected by prefix."""
    from . import train

    if a.m3:
        return _train_m3(a)

    def gate(branches: list[str], tag: str) -> tuple[bool, train.Train]:
        wt = paths.BUILD_ROOT / "wt" / f"train-{int(time.time())}-{tag}"
        t = train.build(REPO_ROOT, a.base, branches, wt)
        models, imp = train.gate_models(
            train.changed(REPO_ROOT, a.base, t.head),
            tuple(a.models) if a.models else train.GATE_MODELS,
        )
        print(
            f"train {tag}: head {t.head[:9]} merged {t.merged} conflicted {t.conflicted}; gate: {imp.describe()}"
        )
        ok = not t.conflicted
        if not a.dry_run:
            for m in models:
                ns = argparse.Namespace(
                    base=a.base,
                    cand=t.head,
                    model=m,
                    mode=None,
                    reps=12,
                    steps=24,
                    priority=2,
                    models_dir=a.models_dir,
                    results=None,
                    gate=True,
                )
                ok &= cmd_refequiv(ns) == 0
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(wt)],
            capture_output=True,
        )  # the head stays in the object db
        return ok, t

    ok, t = gate(a.branch, "all")
    if not ok and not a.dry_run and not t.conflicted:
        seen = {
            tuple(a.branch): False
        }  # the whole train already failed: never gate it twice

        def passes(prefix: list[str]) -> bool:
            if tuple(prefix) not in seen:
                seen[tuple(prefix)] = gate(prefix, f"p{len(prefix)}")[0]
            return seen[tuple(prefix)]

        bad = train.culprit(a.branch, passes)
        print(f"train: first failing branch: {bad}")
    return 0 if ok else 1


def _train_m3(a) -> int:
    """``train --m3``: one full unit-suite run on the helper for the stack; a failure drops the first breaking branch."""
    from . import train

    wt = paths.BUILD_ROOT / "wt" / f"train-{int(time.time())}-m3"
    outs = Path(f"{wt}-out")
    outs.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "worktree",
            "add",
            "-q",
            "--detach",
            str(wt),
            a.base,
        ],
        check=True,
    )
    n = [0]

    def run_suite(stack: list[str]) -> str:
        merged, _ = train.restack(wt, a.base, stack)
        n[0] += 1
        out = outs / f"run{n[0]:02d}-{len(merged)}branches.out"
        v = train.m3_suite(wt, out)
        flaky = train.flaky_tests(out.read_text(errors="replace"))
        note = f"  flaky (failed, passed on rerun): {', '.join(flaky)}" if flaky else ""
        print(
            f"train m3: run {n[0]}: {len(merged)} branches -> {v}  [{out}]{note}",
            flush=True,
        )
        return v

    try:
        rep = train.m3_train(
            a.branch, lambda bs: train.restack(wt, a.base, bs), run_suite
        )
    except train.InfraError as e:
        print(f"train m3: INFRA: {e}; no branch is blamed", file=sys.stderr)
        return 3
    print(
        f"train m3: {rep.runs} m3 run(s); PASS stack, merge in this order: {' '.join(rep.passed) or '(none)'}"
    )
    for b, why in rep.dropped.items():
        print(f"train m3: DROPPED {b}: {why}")
    if rep.passed:
        train.restack(wt, a.base, rep.passed)
        print(
            f"train m3: PASS tree {train._git(wt, 'rev-parse', 'HEAD^{tree}').stdout.strip()} (worktree {wt})"
        )
    return 0 if rep.passed and not rep.dropped else 1


def _impact_skip(a) -> int | None:
    """0: the change cannot affect this model, the run ends; -1: it cannot move the engine for it but needs the server cells, so the
    suite runs without the refequiv gate; None: the gate runs (also whenever the impact is not understood)."""
    from . import impact

    try:
        model_id = session.catalog_entry(a.model)["id"]
    except Exception:  # noqa: BLE001 - an unknown model id means no narrowing
        return None
    imp = impact.classify(impact.changed_paths(a.base, a.cand))
    if imp.affects(model_id):
        return None
    print(
        f"yunshu-verify ab: impact: this change cannot affect {model_id} ({imp.describe()})"
    )
    return -1 if imp.needs_server_cells else 0


def _no_verdict(why: str) -> int:
    """An ``ab`` that ends without a PASS / FAIL verdict is never exit 0 (a caller that reads 0 as green would ship unmeasured code)."""
    print(f"yunshu-verify ab: NO VERDICT: {why}", file=sys.stderr)
    return ab.EXIT["NO_VERDICT"]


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
        base = abrun.resolve_arm("base", a.base, pin=True)
        try:  # every engine-touching commit of base..cand declares it, not only the tip
            commits = refactorgate.range_commits(base.commit, cand.commit, abrun.git)
        except abrun.InfraError:
            commits = []
        # the arms share a commit or the candidate is an ancestor of the base: the tip decides, whatever it touches
        if not commits:
            tip = abrun.git("log", "-1", "--format=%B", cand.commit)
            commits = [(tip, ["python/yunshu_engine/"])]
    except (ValueError, abrun.InfraError):
        return None
    declared, why_declared = refactorgate.range_declares_lossless(commits)
    if not (getattr(a, "refactor", False) or declared):
        print(
            f"yunshu-verify ab: refequiv is not the default gate here ({why_declared}); declare 'Lossless: yes' in the commit or pass --refactor"
        )
        return None
    if a.env or a.cand_env or a.base_env:
        print(
            "yunshu-verify ab: refequiv gate skipped (the arms differ by environment, not only by code)"
        )
        return None
    stages = ab.parse_suite(a.suite)[1]
    if (
        not getattr(a, "refactor", False)
        and any(s in refactorgate.SPEED_STAGES for s in stages)
        and refactorgate.runtime_may_differ(a.base, a.cand)
    ):
        # an identical dispatch trace proves nothing about speed when the kernels / MLX build under it may differ, and a different one
        # ends the run with no speed measured: a requested speed suite runs its cells (--refactor asks for the gate)
        print(
            "yunshu-verify ab: refequiv gate skipped (a speed suite was requested and the arms may differ in runtime: kernels, lock or native source); "
            "the speed cells run as asked (--refactor forces the gate)"
        )
        return None
    skip = _impact_skip(a)
    if skip is not None:
        return (
            _no_verdict("impact says the change cannot affect this model")
            if skip != -1
            else None
        )
    ns = argparse.Namespace(
        base=a.base,
        cand=a.cand,
        model=a.model,
        mode=None,
        reps=12,
        steps=24,
        priority=a.priority,
        models_dir=a.models_dir,
        results=None,
        gate=True,
    )
    rc = cmd_refequiv(ns)
    if rc:
        print(
            "yunshu-verify ab: refequiv FAILED: not equivalent (or no result); the suite does not run",
            file=sys.stderr,
        )
        return rc
    suite, stages = ab.parse_suite(a.suite)
    kept, why = refactorgate.stages_after_gate(
        stages, ns.refequiv_results, refactorgate.runtime_may_differ(a.base, a.cand)
    )
    print(f"yunshu-verify ab: {why}")
    if kept != stages:
        if not kept:
            return _no_verdict(
                "the refequiv result replaced every stage of the suite (read the refequiv verdict above)"
            )
        a.suite = ",".join(kept)
    return None


# the prefill probe: several 2048-token steps, the second one runs on a non-empty KV (the long-prompt path)
PROXY_CTX = 8192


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
    if _same_tree(a):
        print(
            "yunshu-verify ab: refequiv skipped: same tree (the arms differ by environment only)"
        )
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
        priority=a.priority,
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
    a.proxy_refequiv = {"exit_code": rc, "results": results or []}
    if rc or not results:
        print(
            f"yunshu-verify ab: prefill proxy not PASS (exit {rc}): full speed stages"
        )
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
        # the streamed profile states its own MDE; the generic history rule does not apply
        if entry.get("streamed_giant") and "speed" in stages:
            tol = float(a.speed_tol) if a.speed_tol else ps.TOL_PCT
            ssizes = (
                [s for s in ps.ctx_sizes(a.ctx, True) if s < ps.LONG_TOKENS]
                if a.ctx
                else [1024]
            )
            hist = ps.history_costs(
                Path(a.results or default_root()) / "ab", str(entry["id"])
            )
            plan = ps.streamed_plan(
                hist,
                tol,
                ssizes or [1024],
                allow_underpowered=bool(getattr(a, "allow_underpowered", False)),
            )
            print(
                f"yunshu-verify ab: {plan['line']}",
                file=sys.stderr if plan["refused"] else sys.stdout,
            )
            if plan["refused"]:
                print(
                    "yunshu-verify ab: REFUSED: the tolerance is not reachable within the budget cap; --allow-underpowered runs it and states that MDE",
                    file=sys.stderr,
                )
                return 2
            return None
        # the many-residencies profile states its own MDE
        if entry.get("speed_profile") == "residencies" and "speed" in stages:
            tol = float(a.speed_tol) if a.speed_tol else ps.TOL_PCT
            rsizes = (
                [s for s in ps.ctx_sizes(a.ctx, True) if s < ps.LONG_TOKENS]
                if a.ctx
                else [8192]
            )
            rdir = Path(a.results or default_root()) / "ab"
            plan = ps.residency_plan(
                ps.history_costs(rdir, str(entry["id"])),
                ps.history_residency_sigma(rdir, str(entry["id"])),
                tol,
                sizes=rsizes or [8192],
                allow_underpowered=bool(getattr(a, "allow_underpowered", False)),
            )
            print(
                f"yunshu-verify ab: {plan['line']}",
                file=sys.stderr if plan["refused"] else sys.stdout,
            )
            if plan["refused"]:
                print(
                    "yunshu-verify ab: REFUSED: the tolerance is not reachable within the budget cap; --allow-underpowered runs it and states that MDE",
                    file=sys.stderr,
                )
                return 2
            return None
        sizes = ps.ctx_sizes(a.ctx, getattr(a, "short", False))
        skipped = tuple(getattr(a, "skip_ttft_prefill", None) or ())
        names = [
            w.name
            for w in ps.default_workloads(sizes, bodies=[])
            if w.kind not in skipped
        ]
        tol = float(a.speed_tol) if a.speed_tol else ps.TOL_PCT
        runs = scoreboard.load_runs(scoreboard.DEFAULT_RESULTS)
        mde_hist = scoreboard.cell_mde_history(runs, entry["id"])
        under = (
            scoreboard.underpowered(mde_hist, names, tol) if "speed" in stages else {}
        )
        long_under = {
            st: u
            for st in scoreboard.LONG_STAGES
            if st in stages
            and (u := scoreboard.undecidable_long_stage(mde_hist, st, tol))
        }
    except (ValueError, KeyError, OSError):
        return None
    # a whole round-based long stage whose every recorded metric is noisier than the tolerance
    if long_under:
        for st, u in long_under.items():
            under.update({f"{st}:{m}": v for m, v in u.items()})
        if getattr(a, "drop_underpowered", False):
            left = [st for st in stages if st not in long_under]
            a.suite = ",".join(left)
            if not left:
                return _no_verdict(
                    "every stage dropped as underpowered: nothing to run"
                )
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


def _spec_split(a) -> tuple[list[str], list[str]] | None:
    """(other stages, spec stages) when the suite mixes the spec stages (they arm the drafter and run alone) with others, else None."""
    try:
        stages = ab.parse_suite(a.suite)[1]
    except ValueError:
        return None
    gs = [s for s in stages if s in ab.GSPEC_STAGES]
    return (
        ([s for s in stages if s not in gs], gs)
        if gs and len(gs) != len(stages)
        else None
    )


def _swap_flags(argv: list[str], **new: str) -> list[str]:
    """``argv`` without --quick and the given --flag values, then those flags set."""
    drop = {"--" + k.replace("_", "-") for k in new} | {"--quick"}
    out, i = [], 0
    while i < len(argv):
        flag = argv[i].split("=", 1)[0]
        if flag in drop:
            i += 1 if "=" in argv[i] else 2
            continue
        out.append(argv[i])
        i += 1
    return [*out, *(f"--{k.replace('_', '-')}={v}" for k, v in new.items())]


def _submit_split(a, rest: list[str], spec: list[str]) -> int:
    """A suite mixing gspec_* with other stages is two runs: ``<label>`` (the other stages) and ``<label>-spec`` (the spec stages, their own
    verdict). Both names are printed; the exit code is the first non-zero of the two (a detached submission returns once both are queued)."""
    argv = list(a.raw_argv if hasattr(a, "raw_argv") else sys.argv[2:])
    print(
        f"yunshu-verify ab: suite {a.suite} mixes the spec stages with others; submitting two runs: "
        f"{a.label} ({','.join(rest)}) and {a.label}-spec ({','.join(spec)}), each with its own verdict"
    )
    rc = 0
    for label, stages in ((a.label, rest), (f"{a.label}-spec", spec)):
        ns = argparse.Namespace(**vars(a))
        ns.suite, ns.quick, ns.label = ",".join(stages), False, label
        ns.raw_argv = _swap_flags(argv, suite=ns.suite, label=label)
        rc = rc or cmd_ab(ns)
    return rc


def _engagement_gate(a) -> int | None:
    """A suite with a timing stage names the candidate path it measures (engagement.py): ``--engaged``, the one speculative mode the
    changed files name, or ``--engaged-na REASON``; refused before anything is queued otherwise. The check itself runs in ``smoke``
    on the candidate's server log, so it is added to a suite that has none, and a wrong path fails there, not after the pairs."""
    from . import engagement, impact

    try:
        stages = ab.parse_suite(a.suite)[1]
    except ValueError:
        return None
    explicit = list(getattr(a, "engaged", None) or [])
    na = getattr(a, "engaged_na", None)
    if es := getattr(a, "engaged_stage", None):
        if es not in stages:
            return abrun.reject(
                f"--engaged-stage {es}: the stage is not in the suite ({', '.join(stages)}): nothing would check the path"
            )
        if not explicit or any(not x.startswith("log:") for x in explicit):
            return abrun.reject(
                "--engaged-stage needs --engaged log:REGEX items (spec:MODE reads the runner's mode, not a stage log)"
            )
    perf = engagement.perf_stages(stages)
    if not perf:
        return None
    derived: list[str] = []
    if not explicit and not (na or "").strip():
        if _is_aa(a):  # an A/A measures the tool: no path under test
            return None
        try:
            base = a.base
            if base == "merge-base":
                base = subprocess.run(
                    [
                        "git",
                        "merge-base",
                        "main",
                        abrun.resolve_arm("cand", a.cand).commit,
                    ],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
            derived = engagement.derive(impact.changed_paths(base, a.cand))
        except (ValueError, KeyError, abrun.InfraError, subprocess.CalledProcessError):
            derived = []
    if bad := engagement.problems(perf, explicit, na, derived):
        return abrun.reject("; ".join(bad))
    if derived:
        a.engaged = derived
        print(
            f"yunshu-verify ab: engagement derived from the changed files: {', '.join(derived)} (checked by smoke on the candidate's server log)"
        )
    if (
        (getattr(a, "engaged", None) or [])
        and "smoke" not in stages
        and not getattr(a, "engaged_stage", None)
    ):
        a.suite = ",".join(["smoke", *stages])
        print(
            "yunshu-verify ab: smoke added to the suite: it checks the candidate's engagement before any timing stage runs"
        )
    return None


def cmd_ab(a) -> int:
    """Base against candidate: paired interleaved rounds, one server load per arm per round, one verdict (docs/guides/VERIFICATION.md)."""
    import subprocess

    a.suite = a.suite or ("quick" if a.quick else None)
    if not a.suite:
        return abrun.reject("--suite or --quick is required")
    if (parts := _spec_split(a)) is not None:
        return _submit_split(a, *parts)
    # M30 power gate: a configuration that cannot reach significance is refused before anything is queued
    try:
        power = ab.power_problems(
            int(getattr(a, "reps", None) or ab.DEFAULT_ROUNDS),
            ab.parse_suite(a.suite)[1],
        )
    except ValueError:
        power = []  # an unknown suite is reported by the run itself
    if power:
        return abrun.reject("; ".join(power))
    if (rc := _engagement_gate(a)) is not None:
        return rc
    if a.detach:
        # a submission that cannot run is refused here, on stderr, before any run directory or process exists (not in a log nobody reads)
        try:
            ab.parse_suite(a.suite)
            session.catalog_entry(a.model)
            for kv in (a.env, a.cand_env, a.base_env):
                abrun.parse_kv(kv)
            cand = abrun.resolve_arm("cand", a.cand)
            if (
                a.base == "merge-base"
                # an explicit choice, never a silent default: the branch point of the candidate and main
            ):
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
                    base,
                    cand,
                    # refused here, before detaching: a refusal inside ab.log left owners waiting for a run that never existed
                )
        except (
            ValueError,
            KeyError,
            abrun.InfraError,
            subprocess.CalledProcessError,
        ) as e:
            return abrun.reject(str(e))
        # the M30 refusal is decided from recorded history, so it is knowable now: refused here (stderr, no run dir, no proxy GPU job) and
        # not inside the detached child after its refequiv probe had spent GPU time (ms180 block 3 / 4: six runs ended with only ab.log)
        from . import refactorgate

        probe = argparse.Namespace(**vars(a))
        if refactorgate.decode_only_env_change(a.base, a.cand, a.base_env, a.cand_env):
            probe.skip_ttft_prefill = (
                *refactorgate.PREFILL_KINDS,
                "ttft_warm",
            )  # the proxy gate will drop them
        if (rc := _underpowered_cells(probe)) is not None:
            return rc
        rd = abrun.store_dir_for(a.label, cand, a.results)
        rd.mkdir(parents=True, exist_ok=True)
        pins = {
            "--base": base.commit if not Path(a.base).is_dir() else str(base.path),
            "--cand": cand.commit if not Path(a.cand).is_dir() else str(cand.path),
        }
        argv = a.raw_argv if hasattr(a, "raw_argv") else sys.argv[2:]
        args = abrun.pin_args([x for x in argv if x != "--detach"], pins)
        # ab-wait resumes a chunk-paused run with exactly these arguments
        (rd / "resume.json").write_text(json.dumps(args))
        p = _spawn_ab(rd, args)
        print(
            f"detached pid {p.pid}; run dir {rd}\nfollow: yunshu-verify ab-status {rd}   yunshu-verify ab-wait {rd}"
        )
        return 0
    rc = _refactor_gate(
        a
        # in the run itself (a detached submission runs it in its child), never before validation
    )
    if rc is not None:
        return rc
    _prefill_proxy_gate(a)
    if getattr(a, "skip_stages", ()):
        a.suite = ",".join(
            s for s in ab.parse_suite(a.suite)[1] if s not in a.skip_stages
        )
        if not a.suite:
            return _no_verdict("--skip-stages dropped every stage of the suite")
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
    # the helper lane: events travel as VERIFY-EVENT lines on stdout
    stdout_events = bool(getattr(a, "stdout_events", False))
    events = Path(a.events) if a.events else None
    if events is None and not stdout_events:
        print("ab-worker: --events is required (or --stdout-events)", flush=True)
        return 2
    not_run: list[
        str
        # a cell that never ran (a broken venv, a model that did not load) must not leave a job that looks done
    ] = []

    def emit(ev: dict) -> None:
        if ev["t"] == "cell" and ev.get("status") in ("NOT_RUN", "INFRA"):
            not_run.append(
                f"{ev['cell_id']} {ev.get('variant', '')} {ev['status']}: {'; '.join(ev.get('reasons') or ['no reason'])[:200]}"
            )
        elif ev["t"] == "session" and ev.get("status") == "INFRA":
            not_run.append(f"session {ev.get('session_id', '?')} INFRA")
        if stdout_events:
            print(
                "VERIFY-EVENT " + json.dumps(ev, sort_keys=True, default=str),
                flush=True,
            )
        else:
            assert events is not None
            with events.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev, sort_keys=True, default=str) + "\n")
        if ev["t"] == "cell":
            print(f"cell {ev['cell_id']} {ev['variant']} {ev['status']}", flush=True)

    spec_path = (
        Path(os.environ["M3_MODELS"]) / a.spec_m3
        if getattr(a, "spec_m3", None)
        else Path(a.spec)
        if a.spec
        else None
    )
    if spec_path is None:
        print("ab-worker: --spec or --spec-m3 is required", flush=True)
        return 2
    spec = json.loads(spec_path.read_text())
    # the helper lane: ${M3_TREE_BASE} etc. name paths on this machine
    if getattr(a, "expand_env", False):
        from .abm3 import expand_env

        spec = expand_env(spec)
    abrun.worker(spec, emit)
    if stdout_events:  # the capture files the orchestrator reads, sent back as events
        from .abm3 import capture_events

        for ev in capture_events(Path(spec["capture_dir"])):
            emit(ev)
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

    # plan time: refuse a spec this harness cannot run, before anything is queued
    if getattr(a, "check", False):
        try:
            pairedspeed.check_workloads(
                json.loads(Path(a.spec).read_text())["workloads"]
            )
        except ValueError as exc:
            print(f"speed-pairs-worker --check: {exc}", flush=True)
            return 2
        return 0
    if not a.events:
        print("speed-pairs-worker: --events is required", flush=True)
        return 2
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

    # the machine canary of the speed stage, inside this job: it brackets this attempt only
    def canary(phase: str) -> None:
        if not spec.get("canary"):
            return
        from . import canary as cn

        try:
            emit({"t": "canary", "phase": phase, **cn.measure()})
        except Exception as exc:  # noqa: BLE001  (no sample: the stage fails closed on a missing canary)
            emit(
                {"t": "canary", "phase": phase, "error": f"{type(exc).__name__}: {exc}"}
            )

    canary("pre")
    try:
        pairedspeed.worker(spec, emit)
    except (
        pairedspeed.DeadlineExceeded
    ) as exc:  # not "complete": the parent rebuilds partial rows from the pair events
        emit({"t": "deadline", "why": str(exc)})
        print(f"FAILED: deadline: {exc}", flush=True)
        return 3
    canary("post")
    emit({"t": "complete", "complete": True, "run_id": spec["run_id"]})
    return 0


def never_queued(d: Path) -> str | None:
    """The reason a run dir has no queued run: the last ``yunshu-verify ab:`` line of its ab.log (a refusal), or a plain statement; None when it queued."""
    if (d / "state.json").exists() or (d / "verdict.json").exists():
        return None
    log = d / "ab.log"
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    refusals = [x for x in lines if x.startswith(("yunshu-verify ab:", "REJECTED:"))]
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
    if st.get("status") == "chunk_paused":
        print(
            f"CHUNK PAUSED (no verdict yet): {st.get('chunk_note')}; rerun the same command to continue"
        )
    return 0


def find_orphans(root: Path) -> list[dict]:
    """Runs under ``root/ab`` with no verdict, a dead orchestrator and a state that started: what ``ab-orphans`` lists (and ``--resume`` relaunches)."""
    out = []
    for d in sorted((root / "ab").glob("*/state.json")):
        st = json.loads(d.read_text())
        if (d.parent / "verdict.json").exists() or st.get("status") in (
            "done",
            "chunk_paused",
        ):
            continue
        try:
            os.kill(int(st.get("pid") or 0), 0)
            continue
        except PermissionError:
            continue
        except (OSError, ValueError):
            pass
        jobs = st.get("jobs", {})
        out.append(
            {
                "dir": d.parent,
                "label": st.get("label"),
                "pending": sum(1 for j in jobs.values() if not j.get("final")),
                "resume": (d.parent / "resume.json").exists(),
            }
        )
    return out


def cmd_ab_orphans(a) -> int:
    """Runs whose orchestrator is dead while no verdict exists (their gpuq jobs may still be queued or running)."""
    orphans = find_orphans(Path(a.results) if a.results else a_root())
    for o in orphans:
        print(
            f"ORPHAN {o['dir']} label {o['label']} unfinished jobs {o['pending']} "
            + (
                f"resume: yunshu-verify ab-orphans --resume {o['dir'].name}"
                if o["resume"]
                else "NO resume.json: retype the original command"
            )
        )
        if a.resume and a.resume in (o["dir"].name, str(o["dir"])) and o["resume"]:
            p = _spawn_ab(o["dir"], json.loads((o["dir"] / "resume.json").read_text()))
            print(f"resumed {o['dir'].name} as pid {p.pid}")
    if not orphans:
        print("no orphaned runs")
    return 1 if orphans and not a.resume else 0


def _spawn_ab(rd: Path, args: list[str]) -> subprocess.Popen:
    # the child plans from the same frozen tree its jobs run from, on a resume too
    tree = harness.pinned_harness(rd)
    log = open(rd / "ab.log", "a")  # noqa: SIM115
    return subprocess.Popen(
        [sys.executable, "-m", "yunshu_verify", "ab", *args],
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        # its own session: the launching shell or agent exiting cannot take the orchestrator down
        start_new_session=True,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN),  # noqa: PLW1509
        env=dict(
            os.environ,
            PYTHONPATH=f"{tree / 'python'}:{tree}",
            **{harness.HARNESS_ENV: str(tree)},
        ),
        cwd=str(tree),
    )


# ab-wait relaunches a chunk-paused run this many times at most (a run's own budget normally ends it long before)
MAX_CHUNK_RESUMES = 60


def cmd_ab_wait(a) -> int:
    d = _ab_dir(a.run)
    why = never_queued(d)
    if (
        why is not None and (d / "ab.log").exists()
        # a detached run writes its refusal to ab.log within seconds; one that never queued must not be waited on
    ):
        time.sleep(3)
        why = never_queued(d)
        if why is not None and why.startswith(("yunshu-verify ab:", "REJECTED:")):
            print(f"REFUSED: {why}")
            return 2
    t0 = time.monotonic()
    resumes, child = 0, None
    while True:
        v = d / "verdict.json"
        if v.exists():
            return int(json.loads(v.read_text())["exit_code"])
        st = (
            json.loads((d / "state.json").read_text())
            if (d / "state.json").exists()
            else {}
        )
        if child is not None:
            if child.poll() is None:
                # our relaunched chunk is alive: never start a second process on the same run dir
                time.sleep(10)
                continue
            if (
                child.returncode not in (0, abrun.ChunkPauseError.exit_code)
                and not v.exists()
            ):
                print(
                    f"yunshu-verify ab-wait: the resumed chunk died (rc {child.returncode}) without a verdict; see {d / 'ab.log'}"
                )
                return 2
            # it ended: a verdict, or another chunk pause (the state says which)
            child = None
            continue
        try:
            os.kill(int(st.get("pid") or 0), 0)
        except (OSError, ValueError):
            if st.get("status") == "chunk_paused" and (d / "resume.json").exists():
                # a --chunk-min chunk ended (exit 75): the run is not over, the next chunk is the same command
                if resumes >= MAX_CHUNK_RESUMES:
                    print(
                        f"yunshu-verify ab-wait: {resumes} chunks resumed, stopping; rerun: yunshu-verify ab-wait {d}"
                    )
                    return 2
                resumes += 1
                child = _spawn_ab(d, json.loads((d / "resume.json").read_text()))
                print(
                    f"yunshu-verify ab-wait: chunk {resumes} paused ({st.get('chunk_note', '')}); resumed as pid {child.pid}",
                    flush=True,
                )
                continue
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
