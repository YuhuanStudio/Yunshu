"""``yunshu-verify ab``: base and candidate commits, one server load per arm per round, paired interleaved rounds, one verdict.

Shape of a run
--------------
* Each arm is a checkout (a commit gets a pinned worktree under ``TREES``); the harness always runs from this tool's own tree and
  only the server's tree differs per arm.
* One gpuq job is one **round**: the arms' sessions run back to back inside it (base, cand, then cand with speculation off while it
  is engaged), the order alternating every round, so a round is paired in time. The captures (greedy digests, teacher-forced
  scores) are deterministic and are taken in round 0 only; every round measures the speed cells. This replaces yv's one job per
  (arm, rep, cell): one model load per arm per round instead of one per cell.
* A round whose job was CPU-contended or paused is not a measurement: the timing cells are rerun (at most ``TIMING_RETRIES``
  times) and, still rejected, the speed stage is INCONCLUSIVE. A job that ended without its ``complete`` record is rerun whole.
* Initial regressions are confirmed with extra rounds and judged with robust statistics on all rounds (``ab.speed_compare``).
* Results go to the result store: arm cells as variants ``<arm>.r<round>``, comparison cells as ``ab:<stage>``, a run of tier ``ab``.
* State (jobs submitted, rounds finished) lives in ``<store>/ab/<label>-<cand key>/state.json`` and the event files beside it, keyed on
  content (base key, candidate key, model, suite, environments): rerunning the same command re-attaches to a live job and reuses
  finished rounds.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from . import REPO_ROOT, ab, queue, report, runner, tokensize
from . import coverage as cov
from .abstages import ExtraStages, engaged_specs, strip_annotations
from .executors import Ctx, Outcome
from .executors._wire import spec_sum
from .session import SESSION_ENV, catalog_entry, model_dirs, resolve_model_dir
from .store import ResultStore, default_root
from .target import Server

REF_CELLS = (
    "ab_smoke",
    "ab_identity",
    "ab_kld",
)  # deterministic captures of the base: a reference may stand for them
RESIDENT_MAX_GB = 96.0  # two resident copies must fit here (the M5's gpuq budget is about 101 GiB); a larger model alternates one at a time

TREES = Path(os.environ.get("YV_ROOT", "/Volumes/P5Plus/yunshu-build/verify")) / "trees"
CONFIRM_ENV = "no-confirm"
DYLD_TRACE = "/Volumes/P5Plus/yunshu-build/metalrt/libmetalrt_trace2.dylib"


from .gpuq import InfraError  # noqa: E402  (the tool or the queue broke: exit 2, not a verdict about the candidate)


def sha(*parts: object, n: int = 12) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:n]


def git(*args: str, cwd: Path | str | None = None) -> str:
    r = subprocess.run(
        ["git", *args], cwd=str(cwd or REPO_ROOT), capture_output=True, text=True
    )
    if r.returncode != 0:
        raise InfraError(f"git {' '.join(args)}: {r.stderr.strip()[:300]}")
    return r.stdout.strip()


def store_dir_for(label: str, cand: Arm, results: str | Path | None = None) -> Path:
    return (
        (Path(results) if results else default_root())
        / "ab"
        / f"{label}-{cand.key[:21]}"
    )


# -- arms (checkouts) --------------------------------------------------------------------------------------------------------
SPEED_STALL_MIN = 45  # the paired speed worker prints only per finished pair; a 128K cold prefill is silent for many minutes


@dataclass
class Arm:
    name: str
    spec: str
    commit: str
    path: Path
    dirty: str

    @property
    def own_venv(self) -> Path | None:
        """The arm's own virtual environment (a dependency-upgrade A/B): marked by ``.verify-own-venv`` (or yv's ``.yv-own-venv``)."""
        py = self.path / ".venv/bin/python"
        marked = (self.path / ".verify-own-venv").exists() or (
            self.path / ".yv-own-venv"
        ).exists()
        return py if marked and py.is_file() else None

    @property
    def python(self) -> str | None:
        return str(self.own_venv) if self.own_venv else None

    @property
    def runtime_fingerprint(self) -> str:
        """Hash of the own venv's wheel receipts (RECORD carries native binary checksums, direct_url marks source installs), without
        importing MLX: a rebuilt wheel must not reuse another build's verdict. Empty for an arm on the harness's interpreter."""
        py = self.own_venv
        if py is None:
            return ""
        venv = py.parent.parent
        digest = hashlib.sha256(str(py.resolve()).encode())
        cfg = venv / "pyvenv.cfg"
        if cfg.exists():
            digest.update(cfg.read_bytes())
        for pattern in ("RECORD", "direct_url.json"):
            for receipt in sorted(
                venv.glob(f"lib/python*/site-packages/*.dist-info/{pattern}")
            ):
                digest.update(str(receipt.relative_to(venv)).encode())
                digest.update(receipt.read_bytes())
        return digest.hexdigest()[:12]

    @property
    def key(self) -> str:
        return (
            self.commit[:12]
            + (f"-d{self.dirty}" if self.dirty else "")
            + (f"-v{self.runtime_fingerprint}" if self.own_venv else "")
        )

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "spec": self.spec,
            "commit": self.commit,
            "key": self.key,
            "path": str(self.path),
            "dirty": bool(self.dirty),
            "python": self.python,
            "runtime_fingerprint": self.runtime_fingerprint,
        }


def _dirty_hash(path: Path) -> str:
    parts: list[object] = [git("diff", "HEAD", cwd=path)]
    for name in sorted(
        git("ls-files", "--others", "--exclude-standard", cwd=path).splitlines()
    ):
        try:
            parts.append([name, hashlib.sha256((path / name).read_bytes()).hexdigest()])
        except OSError:
            parts.append([name, "unreadable"])
    return "" if parts == [""] else sha(parts, n=8)


def ensure_tree(path: Path, commit: str, cwd: Path | str | None = None) -> None:
    """A pinned detached worktree of ``commit`` at ``path``, created once under a per-path file lock: two runs (two refequiv submits) that
    need the same sha at the same time both end with the one tree, instead of one failing on ``git worktree add``."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.parent / f".{path.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (path / ".git").exists():
            subprocess.run(
                ["git", "worktree", "prune"],
                cwd=str(cwd or REPO_ROOT),
                capture_output=True,
            )  # a half-made tree of a killed run
            git("worktree", "add", "--detach", str(path), commit, cwd=cwd)


GATE_SUITES = (
    "full",
    "long-gate",
    "long",
)  # a verdict that gates a merge: its candidate is a pinned snapshot


def resolve_arm(
    name: str, spec: str, trees: Path | None = None, pin: bool = False
) -> Arm:
    """A git ref gets a pinned detached worktree (reused by commit); an existing checkout is used as is, its uncommitted changes
    hashed into the key so a resume never mixes two states of one tree. ``pin`` (a gate's candidate): a checkout is pinned to its commit
    (a worktree under ``trees``, immune to later edits) and a dirty one is refused: the verdict must name a commit."""
    trees = trees or TREES
    p = Path(spec)
    if pin and p.is_dir() and (p / ".git").exists():
        if _dirty_hash(p):
            raise InfraError(
                f"{name} {spec} has uncommitted changes: a gate's candidate must be a pinned snapshot (commit first, or pass the commit)"
            )
        commit = git("rev-parse", "HEAD", cwd=p)
        path = trees / commit[:12]
        ensure_tree(path, commit, cwd=p)
        return Arm(name, spec, commit, path, "")
    if p.is_dir() and (p / ".git").exists():
        return Arm(
            name, spec, git("rev-parse", "HEAD", cwd=p), p.resolve(), _dirty_hash(p)
        )
    commit = git("rev-parse", "--verify", spec + "^{commit}")
    path = trees / commit[:12]
    ensure_tree(path, commit)
    if git("rev-parse", "HEAD", cwd=path) != commit:
        raise InfraError(f"{path} is not at {commit[:12]}")
    return Arm(name, spec, commit, path, _dirty_hash(path))


def check_mlx_pins(*arms: Arm) -> None:
    """Refuse at submit an arm whose tree targets another MLX build than the venv it runs in (yunshu_verify.mlxpin)."""
    from . import mlxpin

    for arm in arms:
        msg = mlxpin.mismatch(arm.name, arm.commit, arm.path, arm.python)
        if msg:
            raise InfraError(msg)


def check_base_ancestor(base: Arm, cand: Arm) -> None:
    """The base must be an ancestor of the candidate, or the A/B also measures the base's commits the candidate lacks, reversed."""
    r = subprocess.run(
        ["git", "merge-base", "--is-ancestor", base.commit, cand.commit],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if r.returncode == 0:
        return
    if r.returncode != 1:
        raise InfraError(f"git merge-base failed: {r.stderr.strip()[:300]}")
    raise InfraError(
        f"base {base.commit[:12]} is not an ancestor of cand {cand.commit[:12]}: the base has commit(s) the candidate lacks, and their "
        "effect would be read as the candidate's. Rebase the candidate, pick the branch point as base, or pass --base-not-ancestor-ok"
    )


_CHECK_SETTINGS = (
    "import sys\nfrom yunshu_engine import settings\n"
    "try:\n    warnings = settings.validate(warn=False)\nexcept settings.SettingError as e:\n    print(e); sys.exit(3)\n"
    "for w in warnings:\n    print(w)\nsys.exit(4 if warnings else 0)\n"
)


def check_settings_env(tree: Path, env: dict, python: str | None = None) -> None:
    """Every YUNSHU_* value of a run is parsed by that arm's own settings registry on the CPU before any GPU job."""
    yenv = {k: v for k, v in env.items() if k.startswith("YUNSHU_")}
    if not yenv or not (Path(tree) / "python/yunshu_engine/settings.py").is_file():
        return
    clean = {k: v for k, v in os.environ.items() if not k.startswith("YUNSHU_")}
    r = subprocess.run(
        [python or sys.executable, "-c", _CHECK_SETTINGS],
        env={**clean, **yenv, "PYTHONPATH": f"{tree}/python:{tree}"},
        capture_output=True,
        text=True,
        cwd=str(tree),
    )
    if r.returncode:
        raise InfraError(
            f"settings of {tree.name} reject {sorted(yenv)}: {(r.stdout + r.stderr).strip()[-300:]}"
        )


# every setting the generic layer or the packed runner reads to draft; the spec-off arm must clear all of them
DRAFTER_ENV = (
    "YUNSHU_DRAFT",
    "YUNSHU_DRAFT_MODEL",
    "YUNSHU_GEMMA4_ASSISTANT",
    "YUNSHU_GENERIC_HEAD",
    "YUNSHU_NGRAM_DEFAULT",
)
_OFF_VALUES = ("", "0", "off", "false", "no", "none")


def spec_off_env(env: dict) -> dict:
    """The env of the spec-off arm: no drafter of any kind, whatever the base env asked for."""
    out = {
        k: v
        for k, v in env.items()
        if k not in ("YUNSHU_DRAFT_MODEL", "YUNSHU_GEMMA4_ASSISTANT")
    }
    out.update(YUNSHU_DRAFT="off", YUNSHU_GENERIC_HEAD="off", YUNSHU_NGRAM_DEFAULT="0")
    return out


def declared_drafter(entry: dict, env: dict) -> str | None:
    """The drafter the catalog row (``drafter``) or the arm's env declares, or None."""
    if entry.get("drafter"):
        return f"catalog drafter {entry['drafter']!r}"
    for k in DRAFTER_ENV:
        if str(env.get(k, "")).strip().lower() not in _OFF_VALUES:
            return f"{k}={env[k]}"
    return None


def parse_kv(items: list | None) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"expected K=V, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def round_cell_overrides(ctx: str | None) -> dict:
    """``--ctx`` (token targets) for the speed_long cells that take TTFT / follow-up sizes; the executor fits the notes to them. The
    decode and concurrent cells keep their own spec sizes (their prompts carry names or a single size, not a TTFT ladder)."""
    from . import pairedspeed as ps

    if not ctx:
        return {}
    toks = ps.ctx_sizes(ctx)
    return {
        c: {"tokens": toks} for c in ("ab_speed_ttft_long", "ab_speed_followup_long")
    }


# -- the arm worker (what a gpuq job runs) --------------------------------------------------------------------------------------
def pick_cells(
    ids: list[str], traits: frozenset[str], overrides: dict | None = None
) -> runner.Plan:
    import dataclasses

    by_id = {c.id: c for c in cov.load_specs()}
    for cid, params in (overrides or {}).items():  # `--ctx` rewrites a cell's sizes
        by_id[cid] = dataclasses.replace(
            by_id[cid], params={**by_id[cid].params, **params}
        )
    run, na = [], []
    for i in ids:
        if i not in by_id:
            raise KeyError(f"no cell {i!r}")
        c = by_id[i]
        p = runner.select(
            [c], target="server", traits=traits, tier="ab" if "ab" in c.tiers else None
        )
        run += p.run
        na += p.na
    return runner.Plan(run, na)


def worker(spec: dict, emit: Callable[[dict], None], *, server_factory=Server) -> None:
    """Every arm session of one round, in the order given; the closing ``complete`` record is the caller's."""
    entry = catalog_entry(spec["model"])
    model_dir = Path(spec["model_dir"])
    traits = frozenset(entry.get("traits", ()))
    cap_dir = Path(spec["capture_dir"])
    cap_dir.mkdir(parents=True, exist_ok=True)
    rnd, run_id = int(spec["round"]), spec["run_id"]
    modes: dict[str, str | None] = {}
    for arm in spec["arms"]:
        name = arm["name"]
        if arm.get("only_if_cand_spec_on") and modes.get("cand") in (None, "off"):
            emit(
                {
                    "t": "arm",
                    "arm": name,
                    "round": rnd,
                    "skipped": "the candidate's speculation is off or unknown",
                    "engaged_spec_mode": None,
                }
            )
            continue
        sid = f"{run_id}/{entry['id']}/{name}.r{rnd}"
        base = {
            "t": "session",
            "session_id": sid,
            "run_id": run_id,
            "model": entry["id"],
            "cfg_hash": ab_hash(arm),
            "loads": 1,
            "reloads": 0,
        }
        tag = {"arm": name, "round": rnd}

        def out(ev: dict, tag=tag) -> None:
            emit({**ev, **tag})

        out({**base, "status": "running"})
        srv = None
        planned = pick_cells(arm["cells"], traits, spec.get("cells"))
        own = [
            c for c in planned.run if dict(c.env).get("VERIFY_OWN_SERVER")
        ]  # restart cells start their own servers (on this arm's tree)
        plain = runner.Plan([c for c in planned.run if c not in own], planned.na)
        failed_arm = False
        try:
            if not plain.run and own:
                raise _OwnServerOnlyError()
            log = Path(spec["log_dir"]) / f"{sid.replace('/', '_')}.log"
            srv = server_factory(
                model_dir,
                SESSION_ENV | dict(arm.get("env") or {}),
                log,
                tree=Path(arm["tree"]),
                proc_env=arm.get("proc_env") or {},
                python=arm.get("python"),
            )
            load_s = srv.wait_ready()
            mode = ab.engaged_spec_mode(srv.log.read_text(errors="replace"))
            modes[name] = mode
            out({**base, "status": "running", "load_s": round(load_s, 2)})

            def sink(cell_id: str, data: dict, name=name) -> None:
                (cap_dir / f"{name}.{cell_id}.json").write_text(
                    json.dumps(data), encoding="utf-8"
                )

            ctx = Ctx(
                client=srv.client(),
                model=entry,
                vars={
                    "model": srv.model_id,
                    "nonce": uuid.uuid4().hex[:12],
                    "server_log": str(srv.log),
                    "model_dir": str(srv.model_dir),
                },
                notes={
                    "ab_sink": sink,
                    "round_profile_mode": arm.get("round_profile_mode", "gaps"),
                },
            )
            runner.execute(
                plain,
                ctx,
                out,
                run_id=run_id,
                session_id=sid,
                model=entry["id"],
                variant=f"{name}.r{rnd}",
            )
            text = srv.log.read_text(errors="replace")
            matches = {
                rx: bool(re.search(rx, text)) for rx in arm.get("engaged_logs") or []
            }
            fallbacks = sorted(
                set(re.findall(r"Kernel fallback \((\w+)\)", text))
            )  # yunshu_engine.fallbacks.record, logged once per kind
            out(
                {
                    "t": "arm",
                    "engaged_spec_mode": mode,
                    "settings": getattr(srv, "effective", None),
                    "load_s": round(load_s, 2),
                    "log_matches": matches,
                    "kernel_fallbacks": fallbacks,
                    "hostmem": ctx.notes.get("hostmem", []),
                }
            )
            out({**base, "status": "done", "load_s": round(load_s, 2)})
        except _OwnServerOnlyError:
            for (
                c,
                trait,
            ) in plain.na:  # the cells this model cannot run are N/A, not missing
                for e in runner.cell_events(
                    run_id,
                    sid,
                    entry["id"],
                    c,
                    Outcome("N/A", [trait]),
                    0.0,
                    f"{name}.r{rnd}",
                ):
                    out(e)
            out({**base, "status": "done", "load_s": 0.0})
        except (
            Exception
        ) as exc:  # the arm did not run: its cells are NOT_RUN, the session INFRA
            failed_arm = True
            cells = pick_cells(arm["cells"], traits, spec.get("cells"))
            for c in [*cells.run, *(c for c, _ in cells.na)]:
                for e in runner.cell_events(
                    run_id,
                    sid,
                    entry["id"],
                    c,
                    Outcome("NOT_RUN", [f"arm session did not run: {exc}"[:400]]),
                    0.0,
                    f"{name}.r{rnd}",
                ):
                    out(e)
            out(
                {
                    "t": "arm",
                    "engaged_spec_mode": None,
                    "error": f"{type(exc).__name__}: {exc}"[:400],
                }
            )
            out({**base, "status": "INFRA"})
        finally:
            if srv is not None:
                srv.stop()
        if (
            own and not failed_arm
        ):  # after the arm's server is gone: one server at a time on the GPU
            from . import session as _session

            for env, group in _session.group_by_env(own).items():
                _session._run_own_server_cells(
                    entry,
                    group,
                    env,
                    f"{sid}/own",
                    base,
                    lambda cell: [],
                    lambda ev: out(
                        {**ev, "variant": f"{name}.r{rnd}"}
                        if ev.get("t") in ("cell", "metric")
                        else ev
                    ),
                    run_id=run_id,
                    models_dir=spec.get("models_dir"),
                    log_root=Path(spec["log_dir"]),
                    arm={"tree": arm["tree"], "python": arm.get("python")},
                )


class _OwnServerOnlyError(Exception):
    """An arm whose cells all start their own servers needs no session server."""


def ab_hash(arm: dict) -> str:
    return sha(arm.get("env"), arm.get("proc_env"), arm["tree"])[:10]


# -- planning ----------------------------------------------------------------------------------------------------------------
def arm_plan(
    stages: list[str],
    rnd: int,
    *,
    spec_off: bool,
    only_cells: list[str] | None = None,
    capture: bool | None = None,
) -> list[dict]:
    """The arms of one round and the cells each runs. Captures (identity, kld, apc) belong to round 0 (``capture``); the speed
    cells to every round. ``only_cells`` narrows a retry or a confirmation round to those cells."""
    capture = rnd == 0 if capture is None else capture
    arms: dict[str, list[str]] = {}
    for s in stages:
        st = ab.STAGES[s]
        if st.get("capture") or s == "apc":
            if not capture:
                continue
        elif not (st.get("timing") or st.get("diagnostic")):
            continue
        for a in st["arms"]:
            if a == "candoff" and not spec_off:
                continue
            arms.setdefault(a, []).extend(
                c for c in st["cells"] if only_cells is None or c in only_cells
            )
    arms = {a: cs for a, cs in arms.items() if cs}
    names: list[str] = [a for a in ("base", "cand") if a in arms]
    if rnd % 2 and len(names) == 2:
        names.reverse()  # alternate the order so a drift of the machine does not always favour one arm
    names += [a for a in arms if a not in names]
    out = []
    for a in names:
        row: dict[str, Any] = {"name": a, "cells": arms[a]}
        if a == "candoff":
            row["only_if_cand_spec_on"] = True
        out.append(row)
    return out


# -- orchestration -----------------------------------------------------------------------------------------------------------
def read_state(d: Path) -> dict:
    p = d / "state.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(d: Path, st: dict) -> None:
    st["updated"] = time.time()
    tmp = d / "state.json.tmp"
    tmp.write_text(json.dumps(st, indent=1, sort_keys=True, default=str))
    os.replace(tmp, d / "state.json")


def ab_args(**kw):
    """The arguments of ``yunshu-verify ab`` with their defaults (what the release gate and the tests hand to the runner)."""
    from types import SimpleNamespace

    d = dict(
        base=None, cand=None, model=None, suite=None, quick=False, label="ab", env=[], cand_env=[], base_env=[], reps=3, speed_tol=None, ctx=None,
        no_spec_off=False, base_not_ancestor_ok=False, priority=3, budget_min=None, detach=False, models_dir=None, results=None, no_snapshot=True,
        followup_drift_ok=False, input_change_ok=False, arith_change_ok=False, spec_mode_change_ok=False, engaged=[], mmlu_n=None,
        quality_thinking=False, probe_ms_tol=None,
    )  # fmt: skip
    d.update(kw)
    return SimpleNamespace(**d)


def conc_streams(a) -> tuple[int, ...]:
    """The stream counts of the conc stage: ``--conc-streams 1,2,4,8`` or the gate's default (1 and 2)."""
    from . import pairedspeed as ps

    raw = getattr(a, "conc_streams", None)
    if not raw:
        return ps.CONC_STREAMS
    got = tuple(int(x) for x in str(raw).split(",") if x.strip())
    if not got or any(n < 1 or n > 16 for n in got):
        raise ValueError(
            "--conc-streams is a comma list of stream counts between 1 and 16"
        )
    return got


class Runner(ExtraStages):
    """One A/B run: submits the rounds, keeps the state, judges the stages, writes the verdict and the store rows."""

    def __init__(
        self,
        a,
        *,
        gq=None,
        log=None,
        trees: Path | None = None,
        results: Path | None = None,
    ):
        self.a = a
        self.log = log or (
            lambda m: print(f"[ab {time.strftime('%H:%M:%S')}] {m}", flush=True)
        )
        self.gq = gq or queue.gpuq_client()
        self.trees, self.results = trees, results
        self.gpu_s = 0.0
        self.loads = 0
        self.jobs: list[str] = []
        self.next_round = (
            0  # the next round number for a confirmation (after the planned rounds)
        )
        self.rounds_state: dict[
            int, dict
        ] = {}  # round -> {"timing": events | None, "capture": events | None, "capture_dir", "reasons": [...]}

    # -- setup
    def setup(self) -> int | None:
        a = self.a
        try:
            self.suite_name, self.stages = ab.parse_suite(a.suite)
            if getattr(
                a, "arith_change_ok", False
            ):  # the identity difference is excused only by the reference check
                self.stages = [
                    s for s in self.stages if s not in ("kld_ref", "kld_ref_decode")
                ]
                at = (
                    self.stages.index("speed")
                    if "speed" in self.stages
                    else len(self.stages)
                )
                self.stages[at:at] = ["kld_ref", "kld_ref_decode"]
            self.unported = (
                ["preflight"]
                if a.suite
                in ("quick", "decode", "prefill", "scheduler", "full", "tiny", "memory")
                else []
            )
            self.env, self.cand_env, self.base_env = (
                parse_kv(a.env),
                parse_kv(a.cand_env),
                parse_kv(a.base_env),
            )
            self.base = resolve_arm("base", a.base, self.trees)
            self.cand = resolve_arm(
                "cand", a.cand, self.trees, pin=a.suite in GATE_SUITES
            )
            if not a.base_not_ancestor_ok:
                check_base_ancestor(self.base, self.cand)
            check_mlx_pins(self.base, self.cand)
            for arm, extra in ((self.base, self.base_env), (self.cand, self.cand_env)):
                check_settings_env(arm.path, {**self.env, **extra}, arm.python)
            self.entry = catalog_entry(a.model)
            self.apply_spec_hints()
            dirs = model_dirs(a.models_dir)
            if (
                a.model.startswith("/")
                and self.entry.get("dir")
                and a.model.rstrip("/").endswith(self.entry["dir"])
            ):
                dirs = [
                    Path(a.model.rstrip("/")[: -len(self.entry["dir"])].rstrip("/")),
                    *dirs,
                ]
            self.model_dir = resolve_model_dir(self.entry, dirs)
        except (ValueError, KeyError, FileNotFoundError, InfraError) as e:
            print(f"yunshu-verify ab: {e}", file=sys.stderr)
            return 2
        self.long_ctx = any(
            s in ("speed_long", "speed_ttft_long", "memory_long", "longqa")
            for s in self.stages
        )  # 32K-128K sessions reserve more memory
        self.rounds = int(a.reps or ab.DEFAULT_ROUNDS)
        if self.rounds < 2 and any(ab.STAGES[s].get("timing") for s in self.stages):
            print("yunshu-verify ab: speed needs at least 2 paired rounds (--reps)")
            return 2
        self.spec_off = not a.no_spec_off or bool(
            getattr(a, "spec_mode_change_ok", False)
        )
        self.tol = float(a.speed_tol if a.speed_tol is not None else ab.TOL_PCT)
        self.cells = self.cell_table()
        self.dir = (
            (self.results or default_root()) / "ab" / f"{a.label}-{self.cand.key[:21]}"
        )
        self.dir.mkdir(parents=True, exist_ok=True)
        fp = sha(
            self.base.key,
            self.cand.key,
            self.env,
            self.cand_env,
            self.base_env,
            self.stages,
            self.entry["id"],
            self.rounds,
            self.spec_off,
            self.tol,
            a.ctx,
            bool(getattr(a, "followup_drift_ok", False)),
        )
        self.state = read_state(self.dir)
        if self.state and self.state.get("fingerprint") != fp:
            print(
                f"yunshu-verify ab: {self.dir} holds a run with other parameters (base/cand/env/suite/model/reps); use another --label"
            )
            return 2
        self.run_id = self.state.get("run_id") or runner.new_run_id(
            self.cand.commit, a.label
        )
        self.state.update(
            fingerprint=fp,
            run_id=self.run_id,
            label=a.label,
            base=self.base.to_json(),
            cand=self.cand.to_json(),
            suite=self.suite_name,
            stages=self.stages,
            model=self.entry["id"],
            pid=os.getpid(),
            status="running",
            started=self.state.get("started", time.time()),
            rounds_plan=self.rounds,
        )
        self.state.setdefault("jobs", {})
        (self.dir / "verdict.json").unlink(missing_ok=True)
        save_state(self.dir, self.state)
        return None

    def apply_spec_hints(self) -> None:
        """The spec stages run the candidate with the catalog row's ``cand_env`` (an explicit --cand-env wins) and never beside other stages."""
        gs = [s for s in self.stages if s in ab.GSPEC_STAGES]
        if not gs:
            return
        if len(gs) != len(self.stages):
            raise ValueError(
                "the spec stages (gspec_identity, gspec_speed) arm the candidate's drafter and run alone; use --suite spec"
            )
        if getattr(self.a, "no_spec_off", False) and "gspec_identity" in gs:
            raise ValueError(
                "gspec_identity needs the spec-off arm (drop --no-spec-off)"
            )
        self.cand_env = {**parse_kv(self.entry.get("cand_env")), **self.cand_env}
        blocked = {
            k: v
            for k, v in parse_kv(self.entry.get("blocked_env")).items()
            if str(self.cand_env.get(k, self.env.get(k, ""))).strip().lower()
            not in _OFF_VALUES
        }
        # a separate draft model (YUNSHU_DRAFT_MODEL: draft LM or DFlash speculator) replaces the checkpoint head that swaps
        if str(
            self.cand_env.get(
                "YUNSHU_DRAFT_MODEL", self.env.get("YUNSHU_DRAFT_MODEL", "")
            )
        ).strip():
            blocked = {}
        if blocked:
            raise ValueError(
                f"{self.entry['id']}: {sorted(blocked)} is blocked ({'; '.join(blocked.values())})"
            )

    def cell_table(self) -> dict:
        return {c.id: c for c in cov.load_specs()}

    def is_timing(self, cell_id: str) -> bool:
        return bool(self.cells[cell_id].timing) if cell_id in self.cells else False

    # -- jobs
    def arm_spec(self, row: dict) -> dict:
        name = row["name"]
        is_base = name in ("base", "basepin")
        tree = self.base if is_base else self.cand
        env = dict(self.env, **(self.base_env if is_base else self.cand_env))
        if name == "candoff":
            env = spec_off_env(env)
        spec = {
            **row,
            "tree": str(tree.path),
            "env": env,
            "proc_env": {"VERIFY_PIN_DEPTH": "1"} if name.endswith("pin") else {},
            "python": tree.python,
            "engaged_logs": engaged_specs(list(getattr(self.a, "engaged", []) or []))[0]
            if name == "cand"
            else [],
        }
        if name.startswith(
            "cand-"
        ):  # round_profile arms: the Metal trace interposer, gaps or stages
            spec["proc_env"] = {"DYLD_INSERT_LIBRARIES": DYLD_TRACE}
            spec["env"] = {
                **env,
                "YUNSHU_DEBUG_TREE_PROFILE": "1" if name == "cand-stages" else "0",
            }
            spec["round_profile_mode"] = name.split("-", 1)[1]
            spec["tree"] = str(self.cand.path)
        return spec

    def submit(
        self,
        key: str,
        arms: list[dict],
        rnd: int,
        timing: bool,
        force_long: bool = False,
    ) -> dict:
        """Submit (or re-attach to) one job; return its final record (events path, complete, contended, paused, gpu seconds)."""
        d = self.dir
        rec = self.state["jobs"].get(key, {})
        if rec.get("final"):
            return cast("dict[str, Any]", rec)
        events = d / f"{key}.events.jsonl"
        if not rec.get("job"):
            events.write_text("")
            spec = {
                "run_id": self.run_id,
                "round": rnd,
                "model": self.entry["id"],
                "model_dir": str(self.model_dir),
                "arms": [self.arm_spec(r) for r in arms],
                "capture_dir": str(d / "captures" / key),
                "log_dir": str(d / "logs"),
            }
            spec["cells"] = round_cell_overrides(self.a.ctx)
            spec_file = d / f"{key}.spec.json"
            spec_file.write_text(json.dumps(spec, indent=1))
            (d / "captures" / key).mkdir(parents=True, exist_ok=True)
            tree = queue.TREE or REPO_ROOT
            argv = [
                "env",
                f"PYTHONPATH={tree / 'python'}:{tree}",
                sys.executable,
                "-m",
                "yunshu_verify",
                "ab-worker",
                "--spec",
                str(spec_file),
                "--events",
                str(events),
            ]
            est = sum(
                self.cell_est_s(c, spec["cells"]) for r in arms for c in r["cells"]
            ) + 300 * len(arms)
            fixed_min = min(240.0, max(10.0, est * 1.5 / 60))
            timeout_min, why = self.job_timeout_min(
                arms, timing, fixed_min, spec["cells"]
            )
            if force_long:
                timeout_min = max(fixed_min, 20.0)
                why = "resubmitted on the long lane after a short-lane overrun"
            self.log(f"{key}: timeout {timeout_min:.1f} min ({why})")
            jid = self.gq.submit(
                f"ab-{self.a.label[:30]}-{key}",
                argv,
                timeout_min=timeout_min,
                mem_gb=queue.mem_gb(self.entry, self.a.models_dir, self.long_ctx),
                stall_min=queue.STALL_MIN,
                priority=self.a.priority,
                quiet=timing,
                out=events,
                expect_complete=True,
                cwd=tree,
            )
            rec = {
                "job": jid,
                "events": str(events),
                "timing": timing,
                "arms": [r["name"] for r in arms],
                "capture_dir": str(d / "captures" / key),
            }
            self.state["jobs"][key] = rec
            save_state(d, self.state)
            self.log(f"submitted {key} -> {jid} ({', '.join(rec['arms'])})")
        else:
            self.log(f"{key}: re-attached to {rec['job']}")
        j = self.gq.wait(rec["job"])
        self.refuse_cancelled(j)
        evs = queue.read_events(Path(rec["events"]))
        if (
            j.state == "timeout"
            and not force_long
            and not queue.complete(evs)
            and float(j.d.get("timeout_s") or 1e9) <= 600
        ):
            # the queue killed a short-lane job at its declared timeout: that is the estimate being wrong, not a failed verdict
            self.log(
                f"{key}: OVERRAN its {j.d.get('timeout_s', 0) / 60:.1f} min short-lane timeout "
                f"({queue.job_gpu_s(j.d):.0f} s run); resubmitting once on the long lane"
            )
            self.state["jobs"].pop(key, None)
            save_state(d, self.state)
            r2 = self.submit(key, arms, rnd, timing, force_long=True)
            r2 = {**r2, "overran": [j.id]}
            self.state["jobs"][key] = r2
            save_state(d, self.state)
            return r2
        rec = {
            **rec,
            "final": True,
            "complete": queue.complete(evs),
            "contended": bool(j.contended),
            "paused": bool(j.d.get("pauses") or j.d.get("paused")),
            "state": j.state,
            "rc": j.rc,
            "gpu_s": queue.job_gpu_s(j.d),
            "job": j.id,
        }
        if not rec["complete"]:
            rec["tail"] = self.gq.log_tail(j.id, 6)
        self.state["jobs"][key] = rec
        save_state(d, self.state)
        return rec

    @staticmethod
    def refuse_cancelled(j) -> None:
        """A job the operator cancelled in gpuq is the operator's answer, not a failure to retry: the run ends INFRA and never resubmits it."""
        if getattr(j, "state", None) == "cancelled":
            raise InfraError(
                f"job {j.id} was cancelled by the operator (gpuq cancel); the run stops and does not resubmit it"
            )

    def job_timeout_min(
        self, arms: list[dict], timing: bool, fixed_min: float, spec_cells=None
    ) -> tuple[float, str]:
        """A correctness job (no timing cell) declares what its cells really took before (jobest), so a 2 min identity job lands in the
        queue's short lane instead of waiting behind the long speed jobs; a timing job and a cell without history keep the fixed estimate."""
        if timing:
            return fixed_min, "timing job: fixed estimate"
        from . import jobest

        try:
            whole = jobest.whole_job_timeout_min(
                [list(r["cells"]) for r in arms],
                jobest.job_history(self.dir.parent.parent, str(self.entry["id"])),
                fixed_min,
            )
        except Exception:  # an unreadable store is no history
            whole = None
        if whole is not None:
            return whole
        try:
            hist = jobest.history(self.dir.parent.parent, str(self.entry["id"]))
        except Exception:  # an unreadable store is no history
            return fixed_min, "history unreadable: fixed estimate"
        declared = {c: self.cell_est_s(c, spec_cells) for r in arms for c in r["cells"]}
        return jobest.timeout_min(
            [list(r["cells"]) for r in arms], hist, fixed_min, declared
        )

    def over_budget(self) -> bool:
        return bool(self.a.budget_min) and self.gpu_s / 60 > float(self.a.budget_min)

    def run_round(self, rnd: int, arms: list[dict], tag: str = "a") -> None:
        """One round with its retries. A round whose job was contended or paused is not a timing measurement: the timing cells are
        rerun (arms narrowed to them); a deterministic capture of any complete attempt stays. An incomplete job is rerun whole."""
        st = self.rounds_state.setdefault(
            rnd, {"timing": None, "capture": None, "capture_dir": None, "reasons": []}
        )
        planned = arms
        ref = self.ref_hit(arms) if rnd == 0 and tag == "a" else None
        if ref:  # the base's deterministic captures are a cached reference: this A/B loads the candidate only
            arms = [r for r in arms if r["name"] != "base"]
            self.log(f"reference cache hit: the base arm is not run ({ref['key']})")
        timing = any(self.is_timing(c) for r in arms for c in r["cells"])
        for attempt in range(1, 2 + ab.TIMING_RETRIES):
            if self.over_budget():
                st["reasons"].append(
                    "the GPU budget (--budget-min) was used up before this round finished"
                )
                return
            key = f"{tag}{rnd}.a{attempt}"
            fresh = not self.state["jobs"].get(key, {}).get("final")
            rec = self.submit(key, arms, rnd, timing)
            if fresh:
                self.gpu_s += rec["gpu_s"]
            self.jobs.append(rec["job"])
            evs = queue.read_events(Path(rec["events"]))
            self.loads += sum(
                1
                for e in evs
                if e["t"] == "session"
                and e.get("status") == "running"
                and e.get("load_s")
            )
            if not rec["complete"]:
                st["reasons"].append(
                    f"job {rec['job']} ended {rec['state']} rc={rec['rc']} without a complete record: {rec.get('tail', '')[-200:]}"
                )
                continue
            if ref:
                evs = [*ref["events"], *evs]
                for name, data in ref["captures"].items():
                    Path(rec["capture_dir"]).mkdir(parents=True, exist_ok=True)
                    (Path(rec["capture_dir"]) / name).write_text(
                        json.dumps(data), encoding="utf-8"
                    )
            elif rnd == 0 and tag == "a":
                self.ref_store(planned, evs, rec["capture_dir"])
            if st["capture"] is None and any(
                not self.is_timing(e["cell_id"]) for e in evs if e["t"] == "cell"
            ):
                st["capture"], st["capture_dir"] = evs, rec["capture_dir"]
            if timing and (rec["contended"] or rec["paused"]):
                st["reasons"].append(
                    f"job {rec['job']} was {'paused' if rec['paused'] else 'CPU-contended'}: timing not trusted"
                )
                arms = [
                    {**r, "cells": [c for c in r["cells"] if self.is_timing(c)]}
                    for r in arms
                ]
                arms = [r for r in arms if r["cells"] and r["name"] != "candoff"]
                if not arms:
                    return
                continue
            st["timing"] = evs
            if st["capture"] is None:
                st["capture"], st["capture_dir"] = evs, rec["capture_dir"]
            return

    # -- reference cache (VF-REFCACHE): the base arm's deterministic captures are stored per (checkpoint, base commit, device class, cell set, settings)
    def ref_cells(self, arms: list[dict]) -> list[str] | None:
        """The base arm's cells when the base is cacheable (clean commit, only deterministic capture cells), else None."""
        if getattr(self.a, "no_ref_cache", True) or self.base.dirty:
            return None
        row = next((r for r in arms if r["name"] == "base"), None)
        if (
            not row
            or not row["cells"]
            or any(self.is_timing(c) or c not in REF_CELLS for c in row["cells"])
        ):
            return None
        return sorted(row["cells"])

    def ref_key(self, cells: list[str]) -> str:
        from . import abkld, refcache

        params = json.dumps(
            {c: self.cells[c].params for c in cells}, sort_keys=True, default=str
        )
        settings = {k: str(v) for k, v in {**self.env, **self.base_env}.items()}
        settings["cells"] = ",".join(cells)
        return refcache.key(
            model_identity=abkld.checkpoint_identity(self.model_dir),
            main_sha=self.base.commit,
            device=refcache.device_class(),
            prompt_set_sha=hashlib.sha256(params.encode()).hexdigest(),
            settings=settings,
            runtime=refcache.runtime_id(self.base.python),
        )

    def ref_root(self) -> Path:
        from . import refcache

        return Path(getattr(self.a, "refcache_dir", None) or refcache.ROOT)

    def ref_hit(self, arms: list[dict]) -> dict | None:
        from . import refcache

        cells = self.ref_cells(arms)
        if not cells:
            return None
        try:
            k = self.ref_key(cells)
            rec = refcache.get(self.ref_root(), k)
        except Exception:  # an unreadable cache is a miss, never an error
            return None
        if not rec or rec.get("cells") != cells or not rec.get("events"):
            return None
        return {**rec, "key": k}

    def ref_store(self, arms: list[dict], evs: list[dict], capture_dir: str) -> None:
        """Keep the base arm of a finished round-0 job: its events and capture files, when every one of its cells ran (a failure is not a reference)."""
        from . import refcache

        cells = self.ref_cells(arms)
        if not cells:
            return
        base_evs = [
            e
            for e in evs
            if e.get("arm") == "base"
            and e.get("t") in ("cell", "metric", "arm", "session")
        ]
        got = {e["cell_id"]: e["status"] for e in base_evs if e["t"] == "cell"}
        if sorted(got) != cells or any(v not in ("PASS", "N/A") for v in got.values()):
            return
        caps = {}
        for f in Path(capture_dir).glob("base.*.json"):
            caps[f.name] = json.loads(f.read_text())
        try:
            refcache.put(
                self.ref_root(),
                self.ref_key(cells),
                {
                    "cells": cells,
                    "events": base_evs,
                    "captures": caps,
                    "base": self.base.commit,
                },
            )
        except Exception as exc:  # a read-only or absent cache disk costs a load next time, nothing else
            self.log(f"reference cache not written: {exc}")

    # -- the run
    def run(self) -> int:
        rc = self.setup()
        if rc is not None:
            return rc
        started = time.time()
        infra, stages = "", []
        self.log(
            f"run {self.run_id}; base {self.base.key} cand {self.cand.key}; suite {self.suite_name} {self.stages}; {self.rounds} rounds; dir {self.dir}"
        )
        try:
            stages = self.execute()
        except InfraError as e:
            infra = str(e)
        except Exception as e:  # noqa: BLE001 - the tool's own bug is an infra error, never a pass
            infra = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}"
        verdict, code = ab.overall(stages, self.stages, infra)
        ld = self.layerdiff_on_failure(stages) if not infra else None
        v = {
            "label": self.a.label,
            "overall": verdict,
            "exit_code": code,
            "base": self.base.to_json(),
            "cand": self.cand.to_json(),
            "model": self.entry["id"],
            "suite": self.suite_name,
            "env": self.env,
            "cand_env": self.cand_env,
            "base_env": self.base_env,
            "infra_error": infra,
            "stages": stages,
            "unported": self.unported,
            "gpu_minutes": round(
                (self.gpu_s + float(getattr(self.a, "proxy_gpu_s", 0) or 0)) / 60, 2
            ),  # the proxy gate's refequiv probe is paid GPU time of this verdict
            "layerdiff": ld,
            "dropped_underpowered": list(getattr(self.a, "drop_cells", None) or ()),
            "proxy_skipped": list(getattr(self.a, "skip_ttft_prefill", None) or ()),
            "loads": self.loads,
            "jobs": self.jobs,
            "rounds": sum(
                1 for r in self.rounds_state.values() if r["timing"] is not None
            ),
            "run_id": self.run_id,
            "started": started,
            "ended": time.time(),
        }
        (self.dir / "verdict.json").write_text(
            json.dumps(v, indent=1, sort_keys=True, default=str)
        )
        (self.dir / "verdict.md").write_text(ab.render_md(v))
        self.ingest(v, started)
        self.state.update(status="finished", overall=verdict, exit_code=code)
        save_state(self.dir, self.state)
        self.log(f"verdict {verdict} (exit {code}): {self.dir / 'verdict.md'}")
        return code

    def layerdiff_on_failure(self, stages: list[dict]) -> dict | None:
        """M33: an identity FAIL between two different arms runs one more job that records every decoder layer of both trees and names the
        first layer where they part. Zero cost on a pass; a failure of this job is recorded, never the verdict."""
        from . import layerdiff

        why = layerdiff.wants_layerdiff(
            stages,
            self.base.commit,
            self.cand.commit,
            self.env | self.base_env,
            self.env | self.cand_env,
        )
        if not why or getattr(self.a, "no_layerdiff", False):
            return None
        argv = ["env", f"PYTHONPATH={self.queue_tree() / 'python'}:{self.queue_tree()}", sys.executable, "-m", "yunshu_verify.layerdiff", "pair", "--base-tree", str(self.base.path), "--cand-tree", str(self.cand.path), "--model", str(self.model_dir), "--out", "{out}"]  # fmt: skip
        for flag, d in (
            ("--base-env", self.env | self.base_env),
            ("--cand-env", self.env | self.cand_env),
        ):
            for k, val in d.items():
                argv += [flag, f"{k}={val}"]
        try:
            rec = self.submit_raw(
                "layerdiff",
                argv,
                timeout_min=25,
                mem_gb=queue.mem_gb(self.entry, self.a.models_dir, False),
                out_name="layerdiff.events.jsonl",
                quiet=False,
            )
            self.gpu_s += float(rec.get("gpu_s") or 0)
            rows = [
                e
                for e in queue.read_events_any(Path(rec["events"]))
                if e.get("t") == "layerdiff"
            ]
        except Exception as exc:  # noqa: BLE001 - diagnostics must not change the verdict
            return {"trigger": why, "error": f"{type(exc).__name__}: {exc}"}
        if not rows:
            return {
                "trigger": why,
                "error": f"the layerdiff job gave no result ({rec.get('tail') or rec.get('state')})",
            }
        out = {k: v for k, v in rows[-1].items() if k != "t"}
        self.log(
            f"layerdiff ({why}): first divergence {out.get('first')} {out.get('cls') or out.get('reason') or ''}"
        )
        return {"trigger": why, **out}

    def execute(self) -> list[dict]:
        diag = [s for s in self.stages if ab.STAGES[s].get("diagnostic")]
        main = [s for s in self.stages if s not in diag]
        timing_cells = {
            c for s in main if ab.STAGES[s].get("timing") for c in ab.STAGES[s]["cells"]
        }
        n_rounds = self.rounds if timing_cells else 1
        for rnd in range(n_rounds):
            arms = arm_plan(main, rnd, spec_off=self.spec_off)
            if arms:
                self.run_round(rnd, arms)
            if (
                rnd == 0
                and self.rounds_state.get(0, {}).get("capture") is None
                and capture_stages(main)
            ):
                break  # no capture evidence at all: the later rounds cannot rescue the comparison
        for s in diag:
            self.diagnostic(s)
        self.next_round = max(self.next_round, n_rounds)
        out = []
        for s in self.stages:  # M24: what each stage cost (wall seconds and the queue's GPU seconds), so a verdict's minutes can be attributed
            t0, g0 = time.time(), self.gpu_s
            r = self.not_run_is_inconclusive(s, getattr(self, "stage_" + s)())
            r["wall_s"], r["gpu_s"] = (
                round(time.time() - t0, 1),
                round(self.gpu_s - g0, 1),
            )
            out.append(r)
        return out

    def not_run_is_inconclusive(self, stage: str, result: dict) -> dict:
        """A stage none of whose cells ran in an arm (every one N/A: a tiny checkpoint, a missing trait) proved nothing: never a PASS, and
        never an INFRA about a capture that was never going to exist (11-23: tiny-qwen3dense smoke / apc 'passed' with every cell N/A)."""
        if result["status"] not in ("PASS", "INFRA"):
            return result
        cells = set(ab.STAGES[stage]["cells"])
        if stage == "apc":
            cells = set(ab.STAGES["apc"]["cells"])
        evs = [
            e
            for timing in (False, True)
            for e in self.events("cell", timing=timing)
            if e["cell_id"] in cells
        ]
        if not evs or any(e["status"] == "PASS" for e in evs):
            return result
        na = sorted(
            {
                f"{e['cell_id']}: {'; '.join(e.get('reasons') or [])[:120]}"
                for e in evs
                if e["status"] == "N/A"
            }
        )
        if not na:
            return result
        return self.stage_result(
            stage,
            [],
            [],
            result.get("numbers") or {},
            [
                f"no cell of this stage ran (all N/A, nothing was proven): {'; '.join(na)}"
            ],
        )

    # -- stages
    def events(
        self,
        kind: str,
        *,
        timing: bool,
        arm: str | None = None,
        cell: str | None = None,
        rounds=None,
    ) -> list[dict]:
        out = []
        for rnd, st in sorted(self.rounds_state.items()):
            if rounds is not None and rnd not in rounds:
                continue
            for e in (st["timing"] if timing else st["capture"]) or []:
                if (
                    e["t"] != kind
                    or (arm and e.get("arm") != arm)
                    or (cell and e.get("cell_id") != cell)
                ):
                    continue
                if (
                    kind in ("cell", "metric")
                    and self.is_timing(e["cell_id"]) != timing
                ):
                    continue
                out.append(e)
        return out

    def hard(
        self, cells: list[str], arms: tuple[str, ...], *, timing: bool
    ) -> tuple[list[str], list[str]]:
        """(failures, infra problems) of the stage's cells: a FAIL fails, an INFRA / NOT_RUN / missing cell is the tool's problem."""
        fail, infra = [], []
        for c in cells:
            for arm in arms:
                evs = [
                    e
                    for e in self.events("cell", timing=timing, arm=arm, cell=c)
                    if e["variant"].startswith(arm + ".")
                ]
                if not evs:
                    infra.append(f"{c} has no result in the {arm} arm")
                for e in evs:
                    if e["status"] == "FAIL":
                        fail.append(
                            f"{arm} {c}: {'; '.join(e.get('reasons') or [])[:300]}"
                        )
                    elif e["status"] in ("INFRA", "NOT_RUN"):
                        infra.append(
                            f"{arm} {c}: {e['status']} {'; '.join(e.get('reasons') or [])[:200]}"
                        )
        return fail, infra

    def capture(self, arm: str, cell: str) -> dict | None:
        cd = self.rounds_state.get(0, {}).get("capture_dir")
        p = Path(cd) / f"{arm}.{cell}.json" if cd else None
        return json.loads(p.read_text()) if p and p.exists() else None

    def arm_mode(self, arm: str) -> tuple[bool, str | None]:
        evs = [
            e
            for e in (self.rounds_state.get(0, {}).get("capture") or [])
            if e["t"] == "arm" and e.get("arm") == arm
        ]
        return (
            bool(evs) and not evs[-1].get("skipped") and not evs[-1].get("error")
        ), (evs[-1].get("engaged_spec_mode") if evs else None)

    def stage_result(
        self,
        name: str,
        fail: list[str],
        infra: list[str],
        numbers: dict,
        inconclusive: list[str] | None = None,
    ) -> dict:
        if fail:
            status, reasons = "FAIL", fail
        elif infra:
            status, reasons = "INFRA", infra
        elif inconclusive:
            status, reasons = "INCONCLUSIVE", inconclusive
        else:
            status, reasons = "PASS", []
        return {"name": name, "status": status, "reasons": reasons, "numbers": numbers}

    def stage_identity(self) -> dict:
        return self.identity_stage("identity")

    def known_spec_gap(self, name: str) -> dict | None:
        """A catalog ``spec_gap`` while the candidate engaged no drafter: the stage names the gap (INCONCLUSIVE), it proves nothing."""
        gap = self.entry.get("spec_gap")
        _, cm = self.arm_mode("cand")
        if not gap or cm not in (None, "off"):
            return None
        return self.stage_result(
            name,
            [],
            [],
            {"spec_gap": gap},
            [
                f"known gap {gap}: the candidate engaged {cm!r}, so this stage tested no speculation (not a pass)"
            ],
        )

    def stage_gspec_identity(self) -> dict:
        return self.known_spec_gap("gspec_identity") or self.identity_stage(
            "gspec_identity"
        )

    def identity_stage(self, name: str) -> dict:
        cells = list(ab.STAGES[name]["cells"])
        gspec = name in ab.GSPEC_STAGES
        fail, infra = self.hard(cells, ("base", "cand"), timing=False)
        nums: dict = {}
        inc: list[str] = []
        if fail or infra:
            return self.stage_result(name, fail, infra, nums)
        caps = {c: (self.capture("base", c), self.capture("cand", c)) for c in cells}
        if any(b is None or c is None for b, c in caps.values()):
            return self.stage_result(
                name, [], ["the base or candidate capture file is missing"], nums
            )
        _, bm = self.arm_mode("base")
        _, cm = self.arm_mode("cand")
        nums["engaged_spec_mode"] = {"base": bm, "cand": cm}
        mode_change = bool(getattr(self.a, "spec_mode_change_ok", False))
        if mode_change:
            if None in (bm, cm) or bm == cm:
                fail.append(
                    f"--spec-mode-change-ok: the modes must differ and both be known (base {bm!r}, cand {cm!r})"
                )
            nums["spec_mode_change"] = (
                f"spec_mode_change_ok: base {bm!r} -> cand {cm!r}; base vs cand digests are not compared"
            )
        elif bm != cm and not gspec:
            fail.append(
                f"base engaged {bm!r} but cand engaged {cm!r}: pass --spec-mode-change-ok when the change is deliberate"
            )
        drift_ok = bool(getattr(self.a, "followup_drift_ok", False))
        arith_ok = bool(getattr(self.a, "arith_change_ok", False))
        cmp_ = self.compare_cells(
            cells,
            caps,
            None if mode_change else fail,
            "base != cand",
            strict=False,
            followup_drift_ok=drift_ok,
            input_change_ok=bool(getattr(self.a, "input_change_ok", False)),
            arith_change_ok=arith_ok,
        )
        if cmp_["input_changed"]:
            nums["input_changed"] = cmp_["input_changed"]
        if cmp_["arith_changed"]:
            nums["arith_changed"] = {
                "cells": cmp_["arith_changed"],
                "note": "arith_change_ok: digests differ, excused only if kld_ref and kld_ref_decode pass",
            }
        if drift_ok:  # printed in the verdict so the allowance is never silent
            nums["followup_allowance"] = (
                f"followup_drift_ok: turn2 digest differences with equal token counts are excused (cells excused: {len(cmp_['followup_drift'])})"
            )
            if cmp_["followup_drift"]:
                nums["followup_drift"] = cmp_["followup_drift"]
        nums["base_vs_cand"] = {
            k: cmp_[k] for k in ("compared", "mismatches", "max_abs_dlp", "drift")
        }
        if gspec:  # the drafter must have drafted and accepted, not only been labelled
            nums.setdefault("spec", {})["cand"] = self.spec_check(
                cells,
                True,
                lambda c: {
                    n: it.get("spec")
                    for n, it in cast("dict[str, Any]", caps[c][1]).items()
                },
                fail,
            )
        if not gspec and cm not in (None, "off") and not mode_change:
            # an engaged drafter must have drafted in the cell: otherwise spec on == spec off compared plain rows
            for c in cells:
                f, n = ab.spec_cell_gate(
                    {
                        k: it.get("spec")
                        for k, it in cast("dict[str, Any]", caps[c][1]).items()
                    },
                    spec_on=True,
                    tiny=self.is_tiny(),
                )
                nums.setdefault("spec", {}).setdefault("cand", {})[c] = (
                    {"all items": n} if n else {}
                )
                fail += [f"{c}: {x}" for x in f]
        declared = declared_drafter(self.entry, dict(self.env, **self.cand_env))
        if (self.spec_off or mode_change) and cm not in (None, "off"):
            ok, om = self.arm_mode("candoff")
            f2, i2 = self.hard(cells, ("candoff",), timing=False)
            offs = {c: self.capture("candoff", c) for c in cells}
            if f2 or i2 or any(o is None for o in offs.values()) or not ok:
                infra.append(
                    f"the spec-off arm did not run ({'; '.join(f2 + i2) or 'no capture'})"
                )
            else:
                if om != "off":
                    fail.append(f"the spec-off arm engaged {om!r}, expected 'off'")
                if not gspec:
                    for c in cells:
                        f, _n = ab.spec_cell_gate(
                            {
                                n: it.get("spec")
                                for n, it in cast("dict[str, Any]", offs[c]).items()
                            },
                            spec_on=False,
                        )
                        fail += [f"candoff {c}: {x}" for x in f]
                if gspec:
                    nums.setdefault("spec", {})["candoff"] = self.spec_check(
                        cells,
                        False,
                        lambda c: {
                            n: it.get("spec")
                            for n, it in cast("dict[str, Any]", offs[c]).items()
                        },
                        fail,
                    )
                nums["spec_on_vs_off"] = self.compare_cells(
                    cells,
                    {c: (offs[c], caps[c][1]) for c in cells},
                    fail,
                    "spec on != spec off",
                    strict=True,
                    names=("spec_off", "cand"),
                )
        elif mode_change:
            fail.append(
                "--spec-mode-change-ok needs a candidate with speculation on to compare with its spec-off arm"
            )
            nums["spec_on_vs_off"] = (
                f"not applicable: the candidate engaged {cm!r} (no speculation to turn off)"
            )
        elif self.spec_off and declared:
            # a configured drafter that never engaged is a broken spec-on arm, not a case with nothing to compare
            fail.append(
                f"the candidate declares a drafter ({declared}) but engaged {cm!r}: spec on was not tested"
            )
        elif gspec:
            fail.append(
                f"the spec stage needs an engaged drafter but the candidate engaged {cm!r}: give the model a catalog cand_env or pass --cand-env"
            )
        elif self.spec_off and cm is None:
            inc.append("the candidate logged no engaged speculative mode")
        elif self.spec_off:
            nums["spec_on_vs_off"] = (
                f"not applicable: the candidate engaged {cm!r} (no speculation to turn off)"
            )
        return self.stage_result(name, fail, infra, nums, inc)

    def is_tiny(self) -> bool:
        """A random-weight tiny tier (catalog trait ``tiny``): its speculative head accepts nothing."""
        return "tiny" in (self.entry.get("traits") or ())

    def spec_check(self, cells, spec_on: bool, counts_of, fail: list[str]) -> dict:
        """The speculation counters of one arm, gated per cell (a failure names its cell when there are several)."""
        out = {}
        for c in cells:
            f, out[c] = ab.spec_gate(
                counts_of(c),
                spec_on=spec_on,
                expect=ab.prompt_names(self.cells[c].params),
                tiny=self.is_tiny(),
            )
            fail += [f"{c}: {x}" if len(cells) > 1 else x for x in f]
        return out

    def speed_counts(self, cell: str) -> dict:
        """The cand arm's counters per prompt, summed over every usable round's cell result."""
        tot: dict = {}
        for e in self.events("cell", timing=True, arm="cand", cell=cell):
            for n, v in (
                strip_annotations(e.get("probes_json") or {}).get("spec") or {}
            ).items():
                tot[n] = spec_sum(tot.get(n, spec_sum()), v)
        return tot

    def compare_cells(
        self, cells, pairs, fail, label, *, strict, names=("base", "cand"), **kw
    ) -> dict:
        """Digest comparison of every cell's two captures, merged: items, mismatches (cell-prefixed when several), worst drift.
        ``fail`` None records the numbers without failing (a deliberate spec-mode change)."""
        tot: dict[str, Any] = {
            "compared": 0,
            "mismatches": [],
            "max_abs_dlp": 0.0,
            "drift": 0,
            "input_changed": [],
            "arith_changed": [],
            "followup_drift": [],
        }
        for c in cells:
            r = ab.compare_digests(
                *pairs[c], strict=strict, a_name=names[0], b_name=names[1], **kw
            )
            tot["compared"] += r["compared"]
            tot["mismatches"] += [
                f"{c}: {m}" if len(cells) > 1 else m for m in r["mismatches"]
            ]
            tot["max_abs_dlp"] = max(tot["max_abs_dlp"], r["max_abs_dlp"])
            tot["drift"] += len(r["drift"])
            for k in ("input_changed", "arith_changed", "followup_drift"):
                tot[k] += list(r.get(k) or [])
            if not r["ok"] and not r["mismatches"]:
                tot["mismatches"].append(f"{c}: nothing compared")
        if fail is not None and (tot["mismatches"] or not tot["compared"]):
            fail.append(f"{label}: {tot['mismatches'][:3]}")
        return tot

    def stage_apc(self) -> dict:
        cell = "apc_hit_equals_cold"
        fail, infra = self.hard(
            list(ab.STAGES["apc"]["cells"]), ("cand",), timing=False
        )
        evs = self.events("cell", timing=False, arm="cand", cell=cell)
        nums = {
            "hits": (
                (evs[-1].get("probes_json") or {}).get("cached_tokens") if evs else None
            )
        }
        inc = [
            f"cand {cell}: {'; '.join(e.get('reasons') or [])[:300]}"
            for e in evs
            if e["status"] == "INCONCLUSIVE"
        ]
        return self.stage_result("apc", fail, infra, nums, inc)

    # -- fp32-reference KLD (capture jobs of scripts/kldcap, not arm sessions)
    def queue_tree(self) -> Path:
        return queue.TREE or REPO_ROOT

    def submit_raw(
        self,
        key: str,
        argv: list[str],
        *,
        timeout_min: float,
        mem_gb: float,
        out_name: str,
        expect_complete: bool = True,
        quiet: bool = False,
        stall_min: float | None = None,
    ) -> dict:
        """One gpuq job that is not an arm session: resumable by key; the record says whether it finished and wrote its complete row."""
        d = self.dir
        rec = self.state["jobs"].get(key, {})
        if rec.get("final"):
            return cast("dict[str, Any]", rec)
        out = d / out_name
        if not rec.get("job"):
            out.write_text("")
            run_argv = [str(a).replace("{out}", str(out)) for a in argv]
            jid = self.gq.submit(
                f"ab-{self.a.label[:30]}-{key}",
                run_argv,
                timeout_min=timeout_min,
                mem_gb=mem_gb,
                stall_min=stall_min or queue.STALL_MIN,
                priority=self.a.priority,
                quiet=quiet,
                out=out,
                expect_complete=expect_complete,
                cwd=self.queue_tree(),
            )
            rec = {"job": jid, "events": str(out)}
            self.state["jobs"][key] = rec
            save_state(d, self.state)
            self.log(f"submitted {key} -> {jid}")
        j = self.gq.wait(rec["job"])
        self.refuse_cancelled(j)
        rows = queue.read_events_any(Path(rec["events"]))
        rec = {
            **rec,
            "final": True,
            "complete": any(r.get("complete") is True for r in rows)
            or not expect_complete,
            "state": j.state,
            "rc": j.rc,
            "contended": bool(j.contended),
            "paused": bool(j.d.get("pauses") or j.d.get("paused")),
            "gpu_s": queue.job_gpu_s(j.d),
            "job": j.id,
        }
        if not rec["complete"] or j.rc != 0:
            rec["tail"] = self.gq.log_tail(j.id, 6)
        self.state["jobs"][key] = rec
        save_state(d, self.state)
        return rec

    def kld_ref_stage(self, decode: bool) -> dict:
        from . import abkld

        name = "kld_ref_decode" if decode else "kld_ref"
        why = abkld.applicable(str(self.model_dir), decode)
        arith = bool(getattr(self.a, "arith_change_ok", False))
        if why:
            note = f"n/a: {why}"
            if arith:
                return self.stage_result(
                    name,
                    [note + " (--arith-change-ok needs the reference check)"],
                    [],
                    {"applicable": False},
                )
            return self.stage_result(
                name, [], [], {"applicable": False}, [note + "; nothing was measured"]
            )
        arms, manifest, _ident, steps = abkld.arms_of(self, decode)
        from . import abkld as _k  # noqa: F401

        _, _, kstage = abkld._kld_modules()
        todo = []
        for arm_name, (arm, env, directory) in arms.items():
            if not kstage.missing_windows(directory, manifest):
                self.log(f"{name}/{arm_name}: cache complete ({directory.name})")
                continue
            shards = abkld.REF_SHARDS if arm_name == "ref" else 1
            for k in range(shards):
                key = f"{'dec-' if steps else ''}{arm_name}-{k}of{shards}"
                argv = abkld.capture_argv(
                    self,
                    arm_name,
                    arm,
                    {kk: v for kk, v in env.items() if kk != "KLD_MODE"},
                    directory,
                    f"{k}/{shards}",
                    steps,
                )
                todo.append((key, argv))
        infra = []
        for key, argv in todo:  # one after another: each owns the GPU for its capture
            if self.over_budget():
                return self.stage_result(
                    name,
                    [],
                    [],
                    {},
                    [
                        "the GPU budget (--budget-min) was used up before the reference captures finished"
                    ],
                )
            rec = self.submit_raw(
                f"k.{key}",
                argv,
                timeout_min=abkld.TIMEOUT_MIN,
                mem_gb=queue.mem_gb(self.entry, self.a.models_dir, self.long_ctx),
                out_name=f"k.{key}.jsonl",
            )
            self.gpu_s += rec["gpu_s"] if not rec.get("counted") else 0.0
            rec["counted"] = True
            self.jobs.append(rec["job"])
            if not rec["complete"] or rec["rc"] != 0:
                infra.append(
                    f"capture {key}: job {rec['job']} {rec['state']} rc={rec['rc']}: {rec.get('tail', '')[-300:]}"
                )
                break
        nums = {
            "cache": {n: d.name for n, (_a, _e, d) in arms.items()},
            "corpus_sha": manifest["corpus_sha"],
            "mode": f"decode (T=1, {steps} teacher-forced steps)"
            if steps
            else "prefill",
        }
        if infra:
            return self.stage_result(name, [], infra, nums)
        try:
            result = abkld.analyze(
                {n: d for n, (_a, _e, d) in arms.items()},
                steps,
                any_tokenizer=abkld.other_tokenizer(self.model_dir),
            )
        except RuntimeError as exc:
            return self.stage_result(name, [], [str(exc)], nums)
        nums.update(abkld.numbers_of(result))
        return self.stage_result(name, result["reasons"], [], nums)

    def stage_kld_ref(self) -> dict:
        return self.kld_ref_stage(False)

    def stage_kld_ref_decode(self) -> dict:
        return self.kld_ref_stage(True)

    def stage_kld(self) -> dict:
        cell = "ab_kld"
        fail, infra = self.hard([cell], ("base", "cand"), timing=False)
        if fail or infra:
            return self.stage_result("kld", fail, infra, {})
        b, c = self.capture("base", cell), self.capture("cand", cell)
        if b is None or c is None:
            return self.stage_result(
                "kld", [], ["the base or candidate score capture is missing"], {}
            )
        bad, metrics = ab.compare_logprobs(b, c, self.cells[cell].params)
        wins: dict[str, Any] = {}
        for m in metrics:
            w, _, what = (
                m["name"].rpartition("_mean_")
                if "_mean_" in m["name"]
                else (m["name"].rsplit("_top1", 1)[0], "", "top1")
            )
            wins.setdefault(w, {"name": w})[
                {"kld": "kld", "abs_dlogprob": "dlp"}.get(what, "top1")
            ] = m["value"]
        from . import contid

        try:  # the continuous identity measures (first divergence, max |dlogprob|, KLD per token) of the same captures, reported next to the verdict
            cont = contid.compare_windows(b, c)
        except (ValueError, KeyError, TypeError):
            cont = None
        return self.stage_result(
            "kld",
            bad,
            [],
            {
                "windows": list(wins.values()),
                "continuous": cont,
                "note": "KL(base || cand); yv's fp32 reference arm is not ported",
            },
        )

    def speed_stage(self, name: str) -> dict:
        cells = list(ab.STAGES[name]["cells"])
        tol = (
            float(ab.STAGES[name].get("tol", self.tol))
            if self.a.speed_tol is None
            else self.tol
        )
        fail, infra = (
            self.hard(cells, ("base", "cand"), timing=True)
            if any(self.rounds_state[r]["timing"] for r in self.rounds_state)
            else ([], [])
        )
        rejected = [r for st in self.rounds_state.values() for r in st["reasons"]]
        usable = [r for r, st in self.rounds_state.items() if st["timing"] is not None]
        if fail:
            return self.stage_result(name, fail, [], {})
        if len(usable) < 2:
            return self.stage_result(
                name,
                [],
                infra if not rejected else [],
                {},
                rejected or ["fewer than 2 usable rounds"],
            )
        metrics = [
            e for e in self.events("metric", timing=True) if e["cell_id"] in cells
        ]
        series = ab.series_of(metrics, cells)
        init_series = {
            k: {
                **v,
                "base": [
                    x
                    for x, r in zip(v["base"], v["rounds"], strict=True)
                    if r < self.rounds
                ],
                "cand": [
                    x
                    for x, r in zip(v["cand"], v["rounds"], strict=True)
                    if r < self.rounds
                ],
            }
            for k, v in series.items()
        }
        sp = ab.speed_compare(init_series, tol)
        nums = {"cells": sp["cells"], "rounds": len(usable), "tol_pct": tol}
        conf = None
        if sp["regressions"] and not sp["missing"] and not self.over_budget():
            sus = sorted({r["metric"] for r in sp["regressions"]})
            cell_ids = sorted({series[k]["cell"] for k in sus})
            first = self.next_round
            for _ in range(ab.CONFIRM_ROUNDS):
                rnd, self.next_round = self.next_round, self.next_round + 1
                arms = arm_plan(
                    [s for s in self.stages if s == name],
                    rnd,
                    spec_off=False,
                    only_cells=cell_ids,
                    capture=False,
                )
                self.run_round(rnd, arms, tag="c")
            metrics = [
                e for e in self.events("metric", timing=True) if e["cell_id"] in cells
            ]
            series2 = ab.series_of(metrics, cells)
            if all(
                sum(r >= first for r in series2[k]["rounds"]) == ab.CONFIRM_ROUNDS
                for k in sus
            ):
                cf = ab.speed_compare(
                    {k: series2[k] for k in sus}, tol, robust_keys=sus
                )
                keep = [r for r in sp["cells"] if r["metric"] not in set(sus)]
                nums["cells"] = keep + cf["cells"]
                conf = {
                    "extra_rounds": ab.CONFIRM_ROUNDS,
                    "cells": sus,
                    "initial_regressions": sp["regressions"],
                    "confirmed_verdict": "regression"
                    if cf["regressions"]
                    else "neutral",
                }
                nums["confirmation"] = conf
                sp = {
                    "regressions": cf["regressions"],
                    "missing": cf["missing"],
                    "cells": nums["cells"],
                }
                series = {**series, **series2}
            else:
                return self.stage_result(
                    name,
                    [],
                    [],
                    nums,
                    [
                        "the confirmation rounds were rejected or incomplete: "
                        + "; ".join(
                            r
                            for st in self.rounds_state.values()
                            for r in st["reasons"]
                        )[:400]
                    ],
                )
        fail = [
            f"{r['metric']}: {r['base_median']} -> {r['cand_median']} ({r['delta_pct']:+.1f}%, limit {r['limit_pct']:.1f}%)"
            for r in sp["regressions"]
        ]
        fail += [f"missing {m}" for m in sp["missing"]]
        if not sp["cells"]:
            fail.append("no comparable speed metrics")
        if (
            name in ab.GSPEC_STAGES
        ):  # the spec-on arm must have drafted and accepted on the copy prompts
            nums["spec"] = {
                "cand": self.spec_check(cells, True, self.speed_counts, fail)
            }
        noisy = ab.noisy_cells(sp["cells"], series) if not fail else []
        inc = [
            f"{r['metric']}: noise +-{r['noise_pct']:.1f}% is above the {ab.NOISE_MAX_PCT:.1f}% bound (rounds {r['round_deltas_pct']}); not a verdict, rerun quiet"
            for r in noisy
        ]
        if rejected and not inc:
            inc = (
                [r for r in rejected if "timing not trusted" in r][:1]
                and [
                    "some rounds were rejected as untrusted timing: "
                    + "; ".join(rejected)[:300]
                ]
                if len(usable) < self.rounds
                else []
            )
        return self.stage_result(name, fail, infra if not fail else [], nums, inc)

    def cell_est_s(self, cell_id: str, overrides: dict) -> float:
        """A cell's declared est_s, raised to the token-sized estimate for a ttft cell (its sizes come from ``--ctx`` or the spec)."""
        from . import pairedspeed as ps

        cell = self.cells[cell_id]
        if cell.params.get("mode") != "ttft":
            return cast("float", cell.est_s)
        toks = (
            (overrides.get(cell_id) or {}).get("tokens")
            or cell.params.get("tokens")
            or []
        )
        return cast(
            "float",
            max(
                cell.est_s,
                ps.ttft_cell_est_s(toks, int(cell.params.get("max_reps", 5))),
            ),
        )

    def canary(self, tag: str) -> dict | None:
        """M6: one machine-state canary (a short gpuq job); None when it did not produce a sample."""
        from . import canary

        argv = [
            "env",
            f"PYTHONPATH={self.queue_tree() / 'python'}",
            sys.executable,
            "-m",
            "yunshu_verify.canary",
            "--out",
            "{out}",
        ]
        rec = self.submit_raw(
            f"canary.{tag}",
            argv,
            timeout_min=4,
            mem_gb=8,
            out_name=f"canary.{tag}.jsonl",
            quiet=True,
            stall_min=3,
        )
        if not rec.get("complete") or rec.get("rc") != 0:
            return None
        rows = [
            e
            for e in queue.read_events_any(Path(rec["events"]))
            if e.get("t") == "canary"
        ]
        return {m: rows[-1].get(m) for m in canary.METRICS} if rows else None

    def stage_speed(self) -> dict:
        """The paired speed stage between two canaries: a machine whose speed drifted over the stage cannot give a verdict (M6)."""
        from . import canary

        pre = self.canary("pre")
        out = self.stage_speed_pairs()
        post = self.canary("post")
        ok, why = canary.in_band(pre, post)
        out["numbers"]["canary"] = {"pre": pre, "post": post, "in_band": ok, "why": why}
        if not ok and out["status"] in (
            "PASS",
            "FAIL",
        ):  # a result already INFRA / INCONCLUSIVE keeps its own reason
            return self.stage_result(
                "speed",
                [],
                [],
                out["numbers"],
                [
                    f"canary: {why}",
                    *(f"(was {out['status']}) " + r for r in out["reasons"][:3]),
                ],
            )
        return out

    def stage_speed_pairs(self, stage: str = "speed") -> dict:
        """TTFT and decode speed of base and candidate: both servers resident, interleaved single requests, engine-side numbers, an
        adaptive stop on the bootstrap interval (``pairedspeed``). One gpuq job, at the idle-gated (quiet) timing priority."""
        from . import pairedspeed as ps

        conc = (
            stage == "conc"
        )  # the conc stage: warm simultaneous streams, not TTFT sizes
        key = "conc.pairs" if conc else "speed.pairs"
        tol = (
            float(ab.STAGES[stage].get("tol", self.tol))
            if self.a.speed_tol is None
            else self.tol
        )
        sizes = (
            [ps.CONC_SIZE] if conc else ps.ctx_sizes(self.a.ctx)
        )  # token targets, fitted to the served tokenizer by the worker
        loads = (
            1 + 2 * (ps.RESIDENCIES - 1) if self.resident() else 4
        )  # every residency restart loads both arms
        plan = ps.plan_long(
            sizes, self.resident()
        )  # a 32K+ target: budget, chunk and timeout from the prefill cost, not the short-prompt constants
        budget = (
            float(self.a.budget_min) * 60
            if self.a.budget_min
            else (
                plan.get("budget_s")
                or (ps.BUDGET_S if self.resident() else ps.BUDGET_ALTERNATING_S)
            )
        )
        spec: dict[str, Any] = {
            "run_id": self.run_id,
            "model_dir": str(self.model_dir),
            "arms": [self.arm_spec({"name": n}) for n in ("base", "cand")],
            "workloads": [
                w.__dict__ | {}
                for w in (
                    ps.conc_workloads(streams=conc_streams(self.a))
                    if conc
                    else ps.default_workloads(
                        sizes,
                        bodies=sorted(ps.agent_bodies()),
                        resident=self.resident(),
                    )
                )
                if w.kind not in (getattr(self.a, "skip_ttft_prefill", None) or ())
                and w.name not in (getattr(self.a, "drop_cells", None) or ())
            ],
            "bodies_dir": os.environ.get(ps.AGENT_BODIES_ENV) or None,
            "tol_pct": tol,
            "budget_s": budget,
            "resident": self.resident(),
            "log_dir": str(self.dir / "logs"),
        }
        if plan:
            spec["chunk"] = plan["chunk"]
        job_timeout_min = (
            budget + ps.LOAD_S * loads + 2 * plan.get("block_s", 0)
        ) / 60 + 10
        spec["job_timeout_s"] = (
            job_timeout_min * 60
        )  # the worker ends itself before the queue's timeout (pairedspeed.set_deadline)
        spec_file = self.dir / f"{key}.spec.json"
        spec_file.write_text(json.dumps(spec, indent=1))
        tree = self.queue_tree()
        argv = [
            "env",
            f"PYTHONPATH={tree / 'python'}:{tree}",
            sys.executable,
            "-m",
            "yunshu_verify",
            "speed-pairs-worker",
            "--spec",
            str(spec_file),
            "--events",
            "{out}",
        ]
        mem = self.speed_mem_gb() * (2 if self.resident() else 1)
        for attempt in range(
            1 + ab.TIMING_RETRIES
        ):  # a contended or paused job is not a timing measurement: rerun it
            akey = key if attempt == 0 else f"{key}.r{attempt}"
            rec = self.submit_raw(
                akey,
                argv,
                timeout_min=job_timeout_min,
                mem_gb=mem,
                out_name=f"{akey}.events.jsonl",
                quiet=True,
                stall_min=SPEED_STALL_MIN,
            )
            self.gpu_s += float(rec.get("gpu_s") or 0)
            if not (rec.get("contended") or rec.get("paused")) or self.over_budget():
                break
        rows = [
            e
            for e in queue.read_events_any(Path(rec["events"]))
            if e.get("t") == "result"
        ]
        if not rec.get("complete") or not rows:
            why = f"the paired speed job did not finish: {rec.get('tail') or rec.get('state')}"
            part, lines = ps.rows_from_events(
                queue.read_events_any(Path(rec["events"])),
                [ps.Workload(**w) for w in spec["workloads"]],
                tol,
                spec.get("chunk", 1) if not self.resident() else 1,
            )
            if part:  # pairs were measured: report them (INCONCLUSIVE, never a verdict) instead of a bare INFRA
                return self.stage_result(
                    stage,
                    [],
                    [],
                    {
                        "pairs": part,
                        "partial": True,
                        "resident": self.resident(),
                        "tol_pct": tol,
                    },
                    [why, *lines],
                )
            return self.stage_result(stage, [], [why], {})
        res = rows[-1]
        nums = {
            "pairs": res["rows"],
            "resident": res["resident"],
            "tol_pct": tol,
            "client_wall_is_secondary": True,
        }
        if not self.resident():
            nums["excluded_cells"] = [
                f"{k}: {ps.SWAP_EXCLUDED_WHY}" for k in ps.SWAP_EXCLUDED
            ]
        arm_settings = {
            e["arm"]: e["settings"]
            for e in queue.read_events_any(Path(rec["events"]))
            if e.get("t") == "arm" and e.get("settings") is not None
        }
        if arm_settings:
            nums["settings"] = (
                arm_settings  # the non-default settings each arm's server reported running with
            )
        if res["verdict"] == "FAIL":
            return self.stage_result(stage, res["why"], [], nums)
        inc = list(res["why"])
        if rec.get("contended") or rec.get("paused"):
            inc.append("the job was CPU-contended or paused: timing not trusted")
        return self.stage_result(stage, [], [], nums, inc)

    def resident(self) -> bool:
        """Both arms fit on the GPU together (twice the model's measured peak within the resident ceiling)."""
        return 2 * self.speed_mem_gb() <= RESIDENT_MAX_GB

    def speed_mem_gb(self) -> float:
        from . import pairedspeed as ps

        """The paired speed job runs short requests: it reserves the plain measured peak, not the 128K peak a memory_long stage of the same suite needs."""
        return queue.mem_gb(
            self.entry,
            self.a.models_dir,
            "speed_long" in self.stages
            or "speed_ttft_long" in self.stages
            or any(ps.is_long(s) for s in ps.ctx_sizes(self.a.ctx)),
        )

    def stage_gspec_speed(self) -> dict:
        return self.known_spec_gap("gspec_speed") or self.speed_stage("gspec_speed")

    def stage_speed_long(self) -> dict:
        return self.speed_stage("speed_long")

    def stage_speed_ttft_long(self) -> dict:
        return self.speed_stage("speed_ttft_long")

    def stage_conc(self) -> dict:
        return self.stage_speed_pairs("conc")

    def diagnostic(self, stage: str) -> None:
        cell = ab.STAGES[stage]["cells"][0]
        for i, mode in enumerate(("gaps", "stages")):
            arms = [{"name": f"cand-{mode}", "cells": [cell]}]
            self.run_round(100 + i, arms, tag="d")

    def stage_round_profile(self) -> dict:
        cell = "ab_round_profile"
        fail, infra, nums = [], [], {"diagnostic_only": True, "candidate_only": True}
        for i in (100, 101):
            st = self.rounds_state.get(i)
            evs = [
                e
                for e in ((st or {}).get("capture") or [])
                if e["t"] == "cell" and e["cell_id"] == cell
            ]
            if not evs:
                infra.append(f"{cell} has no result in round {i}")
            for e in evs:
                if e["status"] == "FAIL":
                    fail.append(
                        f"{e['arm']}: {'; '.join(e.get('reasons') or [])[:300]}"
                    )
                elif e["status"] != "PASS":
                    infra.append(
                        f"{e['arm']}: {e['status']} {'; '.join(e.get('reasons') or [])[:200]}"
                    )
                else:
                    nums[e["arm"]] = e.get("probes_json")
        return self.stage_result("round_profile", fail, infra, nums)

    # -- the store
    def ingest(self, v: dict, started: float) -> None:
        store = ResultStore(self.results or None)
        rid = self.run_id
        from .store import runs as run_tables

        try:  # the normalized record (run, stages, every metric with its interval, the environment it ran in)
            run_tables.ingest_ab(
                store.db,
                {**v, "run_id": rid},
                env=run_tables.fingerprint(REPO_ROOT, self.cand.commit),
            )
            from . import digest

            d = digest.build(store.db, rid)
            if d:
                store.db.commit()
                digest.publish(store.root, d)  # nothing lands unread
        except (OSError, ValueError, KeyError) as exc:
            self.log(f"results store: the normalized record was not written ({exc})")
        extra = {
            "label": self.a.label,
            "base_sha": self.base.commit,
            "suite": self.suite_name,
        }
        base_run = runner.run_event(
            rid,
            "ab",
            "m5",
            started,
            commit_sha=self.cand.commit,
            branch=f"ab:{self.a.label}",
            dirty=int(bool(self.cand.dirty)),
            **extra,
        )
        store.append(rid, base_run)
        cells, seen = [], set()
        for _rnd, st in sorted(self.rounds_state.items()):
            for kind, evs in (("capture", st["capture"]), ("timing", st["timing"])):
                for e in evs or []:
                    if e["t"] not in ("cell", "metric", "session"):
                        continue  # `arm` and `complete` are the worker's own records
                    if e["t"] in ("cell", "metric") and self.is_timing(
                        e["cell_id"]
                    ) != (kind == "timing"):
                        continue
                    if id(e) in seen:
                        continue
                    seen.add(id(e))
                    if e["t"] == "metric":
                        e = {**e, "name": f"{e['name']}.{e['arm']}"}
                    store.append(rid, e)
                    if e["t"] == "cell":
                        cells.append(e)
        for s in v["stages"]:
            c = {
                "t": "cell",
                "run_id": rid,
                "cell_id": f"ab:{s['name']}",
                "session_id": f"{rid}/ab",
                "model": self.entry["id"],
                "variant": "base-vs-cand",
                "status": s["status"]
                if s["status"]
                in ("PASS", "FAIL", "INFRA", "INCONCLUSIVE", "NOT_RUN", "N/A")
                else "NOT_RUN",
                "wall_s": 0.0,
                "probes_json": {
                    k: x for k, x in (s.get("numbers") or {}).items() if k != "cells"
                },
                "reasons": s["reasons"],
            }
            store.append(rid, c)
            cells.append(c)
            for r in (
                (s.get("numbers") or {}).get("cells", [])
                if isinstance(s.get("numbers"), dict)
                else []
            ):
                if "delta_pct" not in r:
                    continue  # a memory row carries GiB, not percent: it is in the cell's evidence
                for suffix, val, unit in (
                    ("delta_pct", r["delta_pct"], "%"),
                    ("noise_pct", r["noise_pct"], "%"),
                ):
                    store.append(
                        rid,
                        {
                            "t": "metric",
                            "run_id": rid,
                            "cell_id": f"ab:{s['name']}",
                            "name": f"{r['metric'].split('@')[0]}.{suffix}",
                            "value": val,
                            "unit": unit,
                            "n": r["n"],
                            "noise": r["noise_pct"],
                            "ctx": tokensize.parse_tokens(r["metric"].split("@")[1])
                            if "@" in r["metric"]
                            else None,
                            "kind": "ab",
                        },
                    )
            for r in (
                (s.get("numbers") or {}).get("pairs", [])
                if isinstance(s.get("numbers"), dict)
                else []
            ):
                for suffix, val, unit in (
                    ("delta_pct", r.get("delta_pct"), "%"),
                    ("ci_lo_pct", (r.get("ci_pct") or [None, None])[0], "%"),
                    ("ci_hi_pct", (r.get("ci_pct") or [None, None])[1], "%"),
                    ("mde_pct", r.get("mde_pct"), "%"),
                ):
                    if val is None:
                        continue
                    store.append(
                        rid,
                        {
                            "t": "metric",
                            "run_id": rid,
                            "cell_id": f"ab:{s['name']}",
                            "name": f"{r['metric']}.{suffix}",
                            "value": val,
                            "unit": unit,
                            "n": r["n_pairs"],
                            "kind": "ab",
                        },
                    )
        by_cell: dict[str, list[str]] = {}
        for c in cells:
            by_cell.setdefault(c["cell_id"], []).append(c["status"])
        from . import manifest

        for e in report.coverage_events(
            rid, cov.evaluate_repo(manifest.build()), by_cell
        ):
            store.append(rid, e)
        for name, val in (("gpu_s", self.gpu_s), ("loads", self.loads)):
            store.append(
                rid,
                {
                    "t": "metric",
                    "run_id": rid,
                    "cell_id": "ab:budget",
                    "name": name,
                    "value": round(val, 1),
                    "unit": "s" if name == "gpu_s" else "n",
                    "kind": "budget",
                },
            )
        mapped = {
            "PASS": "PASS",
            "FAIL": "FAIL",
            "INFRA_ERROR": "INFRA",
            "INCONCLUSIVE": "INCONCLUSIVE",
            "N/A": "N/A",
        }.get(v["overall"], "NOT_RUN")
        store.append(
            rid,
            runner.run_event(
                rid,
                "ab",
                "m5",
                started,
                commit_sha=self.cand.commit,
                branch=f"ab:{self.a.label}",
                dirty=int(bool(self.cand.dirty)),
                ended=time.time(),
                verdict=mapped,
                gpu_s=round(self.gpu_s, 1),
                wall_s=round(time.time() - started, 1),
                **extra,
            ),
        )
        store.close()


def capture_stages(stages: list[str]) -> bool:
    return any(ab.STAGES[s].get("capture") or s == "apc" for s in stages)
