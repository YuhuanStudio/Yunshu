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

from . import (
    REPO_ROOT,
    ab,
    basereuse,
    diag,
    engagement,
    paths,
    queue,
    refcache,
    report,
    runner,
    target,
    tokensize,
)
from . import coverage as cov
from .abplan import (  # noqa: F401  (re-exported: tests and callers use abrun.<name>)
    _OFF_VALUES,
    DRAFTER_ENV,
    RESIDENT_MAX_GB,
    SPEED_STALL_MIN,
    ab_hash,
    arm_plan,
    conc_streams,
    declared_drafter,
    job_label,
    read_state,
    save_state,
    sha,
)
from .abstages import ExtraStages, engaged_specs
from .abstages_identity import IdentityStages
from .abstages_kld import KldStages
from .abstages_speed import SpeedStages
from .executors import Ctx, Outcome
from .session import SESSION_ENV, catalog_entry, model_dirs, resolve_model_dir
from .store import ResultStore, default_root
from .target import Server

REF_CELLS = (
    "ab_smoke",
    "ab_identity",
    "ab_kld",
)  # deterministic captures of the base: a reference may stand for them

TREES = Path(os.environ.get("YV_ROOT", paths.BUILD_ROOT / "verify")) / "trees"
CONFIRM_ENV = "no-confirm"
DYLD_TRACE = str(paths.METALRT / "libmetalrt_trace2.dylib")


from .gpuq import CancelledError, InfraError  # noqa: E402  (the tool or the queue broke: exit 2, not a verdict about the candidate)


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


def spec_off_env(env: dict) -> dict:
    """The env of the spec-off arm: no drafter of any kind, whatever the base env asked for."""
    out = {
        k: v
        for k, v in env.items()
        if k not in ("YUNSHU_DRAFT_MODEL", "YUNSHU_GEMMA4_ASSISTANT")
    }
    out.update(YUNSHU_DRAFT="off", YUNSHU_GENERIC_HEAD="off", YUNSHU_NGRAM_DEFAULT="0")
    return out


def parse_kv(items: list | None) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"expected K=V, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


# tokens kept free under the window: the notes are fitted to a target within a few tokens (131100 for 131072), plus the chat template
WINDOW_MARGIN = 512


def model_window(model_dir: Path) -> int | None:
    """The model's maximum positions from its config.json (text_config first), None when unreadable: the plan cannot check then and says nothing."""
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
    except (OSError, ValueError):
        return None
    for c in (cfg.get("text_config") or {}, cfg):
        w = c.get("max_position_embeddings")
        if isinstance(w, int) and w > 0:
            return w
    return None


# tokens per note fact: the larger of the measured 14.6 (Qwen) and 23 (Flash-Next); a plan that drops too little is the cost this guards
FACT_TOKENS = 23
FOLLOWUP_TOKENS = 64  # the follow-up turn and the chat template around it


def composed_tokens(params: dict, size: int) -> int:
    """The tokens one request of a cell can reach for a prompt of ``size`` tokens: the prompt, the generation, and for a follow-up the first reply and the new
    turn that ride along in its history, plus the margin. (A decode-long 131072-token prompt of a 131072-token model, and a 131102-token follow-up of g4 winrows,
    ended INFRA 11 minutes into a job: the first fix only looked at ``prompts``.)"""
    gen = int(params.get("max_tokens", 160 if params.get("mode") == "followup" else 8))
    history = gen + FOLLOWUP_TOKENS if params.get("mode") == "followup" else 0
    return size + gen + history + WINDOW_MARGIN


def window_overrides(
    model_dir: Path, cell_ids: list[str], overrides: dict | None = None
) -> dict:
    """Cell overrides that drop the sized prompts that cannot fit the model's window, for EVERY kind of cell that builds a prompt: named ``prompts`` (decode
    long), ``tokens`` lists (cold TTFT, follow-up, prefix + tail, whatever ``--ctx`` rewrote: ``overrides`` are applied first) and ``facts`` lists, each judged by
    ``composed_tokens``. The smallest size is kept so a cell never loses all of them (an unfit smallest size is the cell's own error at run time). {} when the
    window is unknown or everything fits."""
    window = model_window(model_dir)
    if not window:
        return {}
    out: dict = {}
    by_id = {c.id: c for c in cov.load_specs()}
    for cid in cell_ids:
        c = by_id.get(cid)
        if c is None:
            continue
        p = {**c.params, **(overrides or {}).get(cid, {})}
        prompts = p.get("prompts") or []
        if prompts and all("tokens" in k for k in prompts):
            keep = [
                k for k in prompts if composed_tokens(p, int(k["tokens"])) <= window
            ]
            if len(keep) < len(prompts):
                out[cid] = {
                    "prompts": keep or [min(prompts, key=lambda k: int(k["tokens"]))]
                }
        elif isinstance(p.get("tokens"), list) and p["tokens"]:
            keep_t = [t for t in p["tokens"] if composed_tokens(p, int(t)) <= window]
            if len(keep_t) < len(p["tokens"]):
                out[cid] = {"tokens": keep_t or [min(p["tokens"])]}
        elif isinstance(p.get("facts"), list) and p["facts"]:
            keep_f = [
                f
                for f in p["facts"]
                if composed_tokens(p, int(f) * FACT_TOKENS) <= window
            ]
            if len(keep_f) < len(p["facts"]):
                out[cid] = {"facts": keep_f or [min(p["facts"])]}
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

            rec = diag.Recorder(
                {
                    "ab_sink": sink,
                    "round_profile_mode": arm.get("round_profile_mode", "gaps"),
                }
            )
            ctx = Ctx(
                client=rec.attach(srv.client()),
                model=entry,
                vars={
                    "model": srv.model_id,
                    "nonce": uuid.uuid4().hex[:12],
                    "server_log": str(srv.log),
                    "model_dir": str(srv.model_dir),
                },
                notes=rec.notes,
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
            diag.flush(
                rec,
                None,
                run_id=run_id,
                source="ab",
                arm=name,
                model=entry["id"],
                tree=Path(arm["tree"]),
            )
            text = srv.log.read_text(errors="replace")
            matches = {
                rx: bool(re.search(rx, text)) for rx in arm.get("engaged_logs") or []
            }
            fallbacks = sorted(
                set(re.findall(r"Kernel fallback \(([\w:]+)\)", text))
            )  # yunshu_engine.fallbacks.record, logged once per kind
            out(
                {
                    "t": "arm",
                    "engaged_spec_mode": mode,
                    "settings": getattr(srv, "effective", None),
                    "load_s": round(load_s, 2),
                    "log_matches": matches,
                    "kernel_fallbacks": fallbacks,
                    # a tree before MODM P0 declares none
                    "layer_declared": "Layer blocks (" in text,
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


class ChunkPauseError(Exception):
    """The run used its per-invocation GPU-minute cap (``--chunk-min``): the finished jobs stay in state.json and the same command resumes.
    The run then exits 75 (EX_TEMPFAIL), no verdict."""

    exit_code = 75


class _OwnServerOnlyError(Exception):
    """An arm whose cells all start their own servers needs no session server."""


# -- planning ----------------------------------------------------------------------------------------------------------------


# -- orchestration -----------------------------------------------------------------------------------------------------------


def ab_args(**kw):
    """The arguments of ``yunshu-verify ab`` with their defaults (what the release gate and the tests hand to the runner)."""
    from types import SimpleNamespace

    d = dict(
        base=None, cand=None, model=None, suite=None, quick=False, label="ab", env=[], cand_env=[], base_env=[], reps=3, speed_tol=None, ctx=None, long_pairs=0,
        no_spec_off=False, base_not_ancestor_ok=False, priority=3, budget_min=None, detach=False, models_dir=None, results=None, no_snapshot=True,
        followup_drift_ok=False, input_change_ok=False, arith_change_ok=False, spec_mode_change_ok=False, engaged=[], mmlu_n=None,
        quality_thinking=False, probe_ms_tol=None,
    )  # fmt: skip
    d.update(kw)
    return SimpleNamespace(**d)


def reject(msg: str) -> int:
    """A submission refused before any gpuq job: the reason, then a last REJECTED line (ab.log of such a run must end with it) and exit 2."""
    print(f"yunshu-verify ab: {msg}", file=sys.stderr, flush=True)
    print(
        f"REJECTED: nothing was submitted to gpuq ({msg})", file=sys.stderr, flush=True
    )
    return 2


def pin_args(argv: list[str], pins: dict[str, str]) -> list[str]:
    """``argv`` with each pinned flag's value replaced (``--flag v`` and ``--flag=v``)."""
    out, i = [], 0
    while i < len(argv):
        flag = argv[i].split("=", 1)[0]
        if flag in pins:
            out.append(f"{flag}={pins[flag]}")
            i += 1 if "=" in argv[i] else 2
            continue
        out.append(argv[i])
        i += 1
    return out


class Runner(IdentityStages, KldStages, SpeedStages, ExtraStages):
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
        self.lane = "m5"  # "m3": the correctness stages run on the helper Mac (abm3)
        self.trees, self.results = trees, results
        self.gpu_s = 0.0
        self.loads = 0
        self.jobs: list[str] = []
        self.reused: list[dict] = []
        self.next_round = (
            0  # the next round number for a confirmation (after the planned rounds)
        )
        self.rounds_state: dict[
            int, dict
            # round -> {"timing": events | None, "capture": events | None, "capture_dir", "reasons": [...]}
        ] = {}

    # -- setup
    def setup(self) -> int | None:
        a = self.a
        try:
            self.suite_name, self.stages = ab.parse_suite(a.suite)
            if getattr(a, "arith_change_ok", False) and not all(
                x in ab.GSPEC_STAGES for x in self.stages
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
            for arm in (self.base, self.cand):
                target.preflight_tree(arm.path, arm.python)  # CPU, before any GPU job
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
            self.lane = "m5"
            want = getattr(a, "device", "m5")
            # the helper Mac runs the correctness stages of an allowlisted tiny checkpoint (abm3)
            if want in ("m3", "auto"):
                from . import abm3

                why = abm3.refusal(self.entry, self.stages, a, self.base, self.cand)
                if why is None:
                    self.lane = "m3"
                    # a base capture from the helper is never reused for the M5, or the other way round
                    a.no_ref_cache = a.no_base_reuse = True
                elif want == "m3":
                    raise ValueError(f"--device m3: {why}")
        except (ValueError, KeyError, FileNotFoundError, InfraError) as e:
            return reject(str(e))
        self.long_ctx = any(
            s in ("speed_long", "speed_ttft_long", "memory_long", "longqa")
            for s in self.stages
        )  # 32K-128K sessions reserve more memory
        self.rounds = int(a.reps or ab.DEFAULT_ROUNDS)
        if self.rounds < 2 and any(ab.STAGES[s].get("timing") for s in self.stages):
            return reject("speed needs at least 2 paired rounds (--reps)")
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
            self.lane,
            a.ctx,
            bool(getattr(a, "followup_drift_ok", False)),
        )
        self.state = read_state(self.dir)
        if self.state and self.state.get("fingerprint") != fp:
            return reject(
                f"{self.dir} holds a run with other parameters (base/cand/env/suite/model/reps); use another --label"
            )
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
        self.write_resume()
        save_state(self.dir, self.state)
        return None

    def write_resume(self) -> None:
        """resume.json (the exact arguments, arms pinned to their commits) exists before the first job is submitted, whoever launched the run."""
        rj = self.dir / "resume.json"
        argv = getattr(self.a, "raw_argv", None)
        if rj.exists() or not argv:
            return
        pins = {
            "--base": self.base.commit
            if not Path(self.a.base).is_dir()
            else str(self.base.path),
            "--cand": self.cand.commit
            if not Path(self.a.cand).is_dir()
            else str(self.cand.path),
        }
        rj.write_text(json.dumps(pin_args([x for x in argv if x != "--detach"], pins)))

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
        if getattr(self, "lane", "m5") == "m3":
            return self.submit_m3(key, arms, rnd, events)
        if not rec.get("job"):
            events.write_text("")
            spec = self.job_spec(key, arms, rnd)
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
            learned = "p95" in why and not force_long
            self.log(f"{key}: timeout {timeout_min:.1f} min ({why})")
            mem, mem_why = self.job_mem_gb(arms, timing)
            self.log(f"{key}: memory {mem:.0f} GB ({mem_why})")
            jid = self.gq.submit(
                job_label(self.a.label, key),
                argv,
                timeout_min=timeout_min,
                mem_gb=mem,
                stall_min=queue.STALL_MIN,
                priority=self.run_priority(),
                quiet=timing,
                out=events,
                expect_complete=True,
                cwd=tree,
                workload=str(self.entry["id"]),
            )
            rec = {
                "job": jid,
                "events": str(events),
                "timing": timing,
                "timeout_learned": learned,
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
            and (
                float(j.d.get("timeout_s") or 1e9) <= 600 or rec.get("timeout_learned")
            )
        ):
            # the queue killed a job at its declared timeout (short lane, or a p95-learned one that a genuinely slower candidate overruns): that
            # is the estimate being wrong, not a failed verdict; the resubmit declares the fixed estimate so a slow candidate gets its speed verdict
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

    def job_spec(self, key: str, arms: list[dict], rnd: int) -> dict:
        """The spec of one arm-session job (the queue job and the helper-Mac job run the same worker on it)."""
        d = self.dir
        spec = {
            "run_id": self.run_id,
            "round": rnd,
            "model": self.entry["id"],
            "model_dir": str(self.model_dir),
            "arms": [self.arm_spec(r) for r in arms],
            "capture_dir": str(d / "captures" / key),
            "log_dir": str(d / "logs"),
        }
        ctx_cells = round_cell_overrides(self.a.ctx)
        spec["cells"] = {
            **ctx_cells,
            **window_overrides(
                self.model_dir, [c for r in arms for c in r["cells"]], ctx_cells
            ),
        }
        spec["shape"] = self.job_shape()
        return spec

    def submit_m3(self, key: str, arms: list[dict], rnd: int, events: Path) -> dict:
        """The helper-Mac lane of ``--device m3``: one ``m3run`` job runs both arms (abm3), no queue job; the record has the shape a queue job's has."""
        from . import abm3

        d = self.dir
        spec = self.job_spec(key, arms, rnd)
        (d / "captures" / key).mkdir(parents=True, exist_ok=True)
        self.log(
            f"{key}: helper Mac (m3run), arms {', '.join(r['name'] for r in arms)}"
        )
        complete, rc, wall = abm3.run(
            self.entry, spec, self.base.commit, self.cand.commit, d, events, d / "captures" / key,
            queue.TREE, self.a.models_dir, key, log=self.log,
        )  # fmt: skip
        rec = {
            "job": f"m3:{key}", "events": str(events), "timing": False, "arms": [r["name"] for r in arms],
            "capture_dir": str(d / "captures" / key), "final": True, "complete": complete, "contended": False, "paused": False,
            "state": "done" if rc == 0 else "failed", "rc": rc, "gpu_s": 0.0, "device": "m3", "m3_s": round(wall, 1),
        }  # fmt: skip
        if not complete:
            rec["tail"] = f"m3run exit {rc}: see the run's ab.log"
        self.state["jobs"][key] = rec
        save_state(d, self.state)
        return rec

    def run_priority(self) -> int:
        """The priority a new job of this run is submitted at: the run's CURRENT one, i.e. the priority of its most recent job in the queue (a lead's
        ``gpuq reprioritize`` of a running run lasts across its reruns and later rounds), else the ``--priority`` the run was started with."""
        for rec in reversed(list((self.state.get("jobs") or {}).values())):
            try:
                pr = self.gq.resolve(rec["job"]).d.get("priority")
            except (InfraError, KeyError, TypeError, AttributeError):
                continue
            if isinstance(pr, int) and not isinstance(pr, bool):
                return pr
        return cast(int, self.a.priority)

    @staticmethod
    def refuse_cancelled(j) -> None:
        """A job the operator cancelled in gpuq is the operator's answer, not a failure to retry: the run ends CANCELLED (not INFRA) and never resubmits it."""
        if getattr(j, "state", None) == "cancelled":
            raise CancelledError(
                f"job {j.id} was cancelled by the operator (gpuq cancel); the run stops and does not resubmit it"
            )

    def job_shape(self) -> dict:
        """What besides the cell list sets a timing job's length: ctx overrides, long pairs and rounds (stored in the job spec)."""
        return {
            "ctx": self.a.ctx,
            "long_pairs": getattr(self.a, "long_pairs", 0) or 0,
            "rounds": self.rounds,
        }

    def job_timeout_min(
        self, arms: list[dict], timing: bool, fixed_min: float, spec_cells=None
    ) -> tuple[float, str]:
        """A correctness job (no timing cell) declares what its cells really took before (jobest), so a 2 min identity job lands in the
        queue's short lane instead of waiting behind the long speed jobs; a timing job and a cell without history keep the fixed estimate."""
        from . import jobest

        if timing:
            # a timing job declares what the same job shape (model, cells, arms) really took, not the fixed 1.5x guess
            try:
                shape = self.job_shape()
                hit = jobest.whole_job_timeout_min(
                    [list(r["cells"]) for r in arms],
                    jobest.job_history(
                        self.dir.parent.parent,
                        str(self.entry["id"]),
                        timing=True,
                        shaped=True,
                    ),
                    fixed_min,
                    shape,
                )
            except Exception:  # an unreadable store is no history
                hit = None
            return (
                (hit[0], "timing job, " + hit[1])
                if hit
                else (fixed_min, "timing job: fixed estimate")
            )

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

    def job_mem_gb(self, arms: list[dict], timing: bool) -> tuple[float, str]:
        """The memory an arm-session job declares: the catalog reservation, raised to the highest peak the same job shape (model, cells,
        arm count) held before x 1.05 (jobest.measured_mem_gb); v5-longtrend declared 70 GB and held 83-91 GB, swapping."""
        from . import jobest

        base = queue.mem_gb(self.entry, self.a.models_dir, self.long_ctx)
        try:
            peaks = jobest.peak_history(
                self.dir.parent.parent,
                self.gq.jobs_dir,
                str(self.entry["id"]),
                timing=timing,
            )
        except Exception:  # an unreadable store or queue dir is no history
            return base, "history unreadable: catalog reservation"
        return jobest.measured_mem_gb([list(r["cells"]) for r in arms], peaks, base)

    def chunk_used_up(self) -> bool:
        cap = getattr(self.a, "chunk_min", None)
        return bool(cap) and self.gpu_s / 60 >= float(cast(float, cap))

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
        # the base's deterministic captures are a cached reference: this A/B loads the candidate only
        if ref:
            arms = [r for r in arms if r["name"] != "base"]
            self.log(f"reference cache hit: the base arm is not run ({ref['key']})")
        reuse = self.reuse_lookup(arms, rnd) if tag == "a" and not ref else None
        if reuse:
            arms = [
                {**r, "cells": [c for c in r["cells"] if c not in reuse["cells"]]}
                if r["name"] == "base"
                else r
                for r in arms
            ]
            arms = [r for r in arms if r["cells"]]
            for c, rec in sorted(reuse["cells"].items()):
                self.log(
                    f"base reused from {rec.get('label')} / {rec.get('run_id')} ({basereuse.age_text(rec)}): round {rnd} cell {c} not run"
                )
            self.reused.extend(
                {
                    "cell": c,
                    "round": rnd,
                    "from": rec.get("run_id"),
                    "label": rec.get("label"),
                }
                for c, rec in sorted(reuse["cells"].items())
            )
            if not arms:  # every cell of the round came from the store
                self.accept_reuse(st, reuse, rnd, None)
                return
        timing = any(self.is_timing(c) for r in arms for c in r["cells"])
        for attempt in range(1, 2 + ab.TIMING_RETRIES):
            if self.over_budget():
                st["reasons"].append(
                    "the GPU budget (--budget-min) was used up before this round finished"
                )
                return
            key = f"{tag}{rnd}.a{attempt}"
            fresh = not self.state["jobs"].get(key, {}).get("final")
            if fresh and self.chunk_used_up():
                raise ChunkPauseError(
                    f"{self.gpu_s / 60:.1f} GPU min used (--chunk-min {self.a.chunk_min}) before {key}"
                )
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
            fresh_evs = evs
            if reuse:
                evs = [*reuse["events"], *evs]
                self.write_captures(rec["capture_dir"], reuse["captures"])
            if tag == "a" and not (timing and (rec["contended"] or rec["paused"])):
                self.reuse_store(arms, fresh_evs, rec["capture_dir"], rnd)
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
            main_sha=refcache.tree_id(self.base.path)
            or self.base.commit,  # by serving tree: a docs-only commit is a hit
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
        # a read-only or absent cache disk costs a load next time, nothing else
        except Exception as exc:
            self.log(f"reference cache not written: {exc}")

    # -- base reuse (basereuse.py): per cell of the base arm, stored by fingerprint, timing cells valid for a window
    def reuse_on(self) -> bool:
        return (
            not getattr(self.a, "no_base_reuse", True)
            and not self.base.dirty
            and self.tool_id() is not None
        )

    def reuse_root(self) -> Path:
        return Path(getattr(self.a, "base_reuse_dir", None) or basereuse.ROOT)

    def reuse_window_s(self) -> float:
        """A stored TIMING base is replayed only when the caller asks for a window (--base-reuse-h, as the long trend does): paired with a
        candidate measured now it loses the interleaved-pair drift control, so by default only deterministic cells are reused."""
        return float(getattr(self.a, "base_reuse_h", None) or 0.0) * 3600

    def tool_id(self) -> str | None:
        """The verify tool that PRODUCES the cell results (cell steps, expectations, thresholds, corpora run from the invoking tree, not the
        base tree): a tightened cell must not replay an old PASS. None for a dirty / non-git tool tree: nothing is reused from or stored for it."""
        if not hasattr(self, "_tool_id"):
            self._tool_id = refcache.tree_id(queue.TREE or REPO_ROOT)
            if self._tool_id is None and not getattr(self.a, "no_base_reuse", True):
                self.log(
                    "base reuse is off: the verify tool tree has uncommitted changes or is not a git checkout (run from a committed tree / the queue snapshot)"
                )
        return cast("str | None", self._tool_id)

    def reuse_key(self, cell: str, rnd: int) -> str:
        from . import abkld, refcache

        timing = self.is_timing(cell)
        spec = self.cells[cell]
        params = json.dumps(
            {
                "params": spec.params,
                # everything that decides the cell's result besides the params: its executor, level, env, target, timing flag, where-filters
                "cell": [
                    spec.kind,
                    spec.level,
                    spec.env,
                    spec.target,
                    spec.timing,
                    spec.where,
                    spec.where_not,
                ],
                "ctx": round_cell_overrides(self.a.ctx).get(cell),
                "rounds": self.rounds if timing else None,
            },
            sort_keys=True,
            default=str,
        )
        settings = {k: str(v) for k, v in {**self.env, **self.base_env}.items()}
        return basereuse.cell_key(
            model_identity=abkld.checkpoint_identity(self.model_dir),
            tree=(refcache.tree_id(self.base.path) or self.base.commit)
            + "+tool:"
            + str(self.tool_id()),
            device=refcache.device_exact(),
            runtime=refcache.runtime_id(self.base.python),
            cell=cell,
            params_sha=hashlib.sha256(params.encode()).hexdigest(),
            settings=settings,
            rnd=rnd if timing else None,
        )

    def reuse_lookup(self, arms: list[dict], rnd: int) -> dict | None:
        """The stored base results of this round's base cells: {"cells": {cell: record}, "events": [...], "captures": {...}} or None."""
        row = next((r for r in arms if r["name"] == "base"), None)
        if not row or not self.reuse_on():
            return None
        cells, events, arm_evs = {}, [], {}
        caps: dict[str, Any] = {}
        for c in row["cells"]:
            try:
                rec = cast(
                    "dict[str, Any]",
                    basereuse.lookup(self.reuse_root(), self.reuse_key(c, rnd)),
                )
            except Exception:  # an unreadable store is a miss, never an error
                continue
            if basereuse.valid(
                rec, c, self.is_timing(c), time.time(), self.reuse_window_s()
            ):
                cells[c] = rec
                events += [e for e in rec["events"] if e.get("t") != "arm"]
                arm_evs.update(
                    {
                        json.dumps(e, sort_keys=True): e
                        for e in rec["events"]
                        if e.get("t") == "arm"
                    }
                )
                caps.update(rec.get("captures") or {})
        if not cells:
            return None
        return {
            "cells": cells,
            "events": events + list(arm_evs.values()),
            "captures": caps,
        }

    @staticmethod
    def write_captures(capture_dir: str, caps: dict) -> None:
        if not caps:
            return
        Path(capture_dir).mkdir(parents=True, exist_ok=True)
        for name, data in caps.items():
            (Path(capture_dir) / name).write_text(json.dumps(data), encoding="utf-8")

    def accept_reuse(self, st: dict, reuse: dict, rnd: int, rec: dict | None) -> None:
        """A round whose base cells all came from the store and which has no job of its own."""
        cd = str(self.dir / "captures" / f"a{rnd}.reused")
        self.write_captures(cd, reuse["captures"])
        st["timing"] = reuse["events"]
        if st["capture"] is None:
            st["capture"], st["capture_dir"] = reuse["events"], cd

    def reuse_store(
        self, arms: list[dict], evs: list[dict], capture_dir: str, rnd: int
    ) -> None:
        """Keep every base cell of a clean finished job that passed."""
        row = next((r for r in arms if r["name"] == "base"), None)
        if not row or not self.reuse_on():
            return
        for c in row["cells"]:
            got = basereuse.base_events(evs, c)
            if not basereuse.storable(got, c):
                continue
            caps = {}
            for f in Path(capture_dir).glob(f"base.{c}.json"):
                caps[f.name] = json.loads(f.read_text())
            try:
                refcache.put(
                    self.reuse_root(),
                    self.reuse_key(c, rnd),
                    {
                        "cell": c,
                        "events": got,
                        "captures": caps,
                        "label": self.a.label,
                        "run_id": self.run_id,
                        "base": self.base.commit,
                        "round": rnd,
                        "model": str(self.entry["id"]),
                    },
                )
            # a read-only store costs a rerun next time, nothing else
            except Exception as exc:
                self.log(f"base result not stored: {exc}")
                return

    # -- the run
    def run(self) -> int:
        rc = self.setup()
        if rc is not None:
            return rc
        started = time.time()
        infra, cancelled, stages = "", "", []
        self.log(
            f"run {self.run_id}; base {self.base.key} cand {self.cand.key}; suite {self.suite_name} {self.stages}; {self.rounds} rounds; dir {self.dir}"
        )
        try:
            stages = self.execute()
        except ChunkPauseError as e:
            self.state.update(status="chunk_paused", chunk_note=str(e))
            save_state(self.dir, self.state)
            self.log(
                f"chunk paused: {e}; finished jobs are kept, rerun the same command to continue (no verdict yet)"
            )
            return ChunkPauseError.exit_code
        except CancelledError as e:
            cancelled = str(e)
        except InfraError as e:
            infra = str(e)
        except Exception as e:  # noqa: BLE001 - the tool's own bug is an infra error, never a pass
            infra = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}"
        verdict, code = ab.overall(stages, self.stages, infra, cancelled)
        # an INFRA run always carries its cause (10 of 61 in 7 days had none)
        if verdict == "INFRA_ERROR" and not infra:
            infra = ab.infra_cause(stages, self.stages)
        ld = self.layerdiff_on_failure(stages) if not infra else None
        v = {
            "label": self.a.label,
            "overall": verdict,
            "exit_code": code,
            "base": self.base.to_json(),
            "cand": self.cand.to_json(),
            "model": self.entry["id"],
            "device": self.lane,
            "suite": self.suite_name,
            "env": self.env,
            "cand_env": self.cand_env,
            "base_env": self.base_env,
            "infra_error": infra,
            "cancelled": cancelled,
            "stages": stages,
            "unported": self.unported,
            "gpu_minutes": round(
                (self.gpu_s + float(getattr(self.a, "proxy_gpu_s", 0) or 0)) / 60, 2
            ),  # the proxy gate's refequiv probe is paid GPU time of this verdict
            "layerdiff": ld,
            "dropped_underpowered": list(getattr(self.a, "drop_cells", None) or ()),
            "proxy_refequiv": getattr(self.a, "proxy_refequiv", None),
            "proxy_skipped": list(getattr(self.a, "skip_ttft_prefill", None) or ()),
            "loads": self.loads,
            "base_reused": self.reused,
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
                # no capture evidence at all: the later rounds cannot rescue the comparison
                break
            # --engaged-stage: the stage's own log is judged after it runs
            if (
                rnd == 0
                and engagement.perf_stages(main)
                and getattr(self.a, "engaged", None)
                and not getattr(self.a, "engaged_stage", None)
            ):
                # canary time: the candidate's own server log of the first arm session says whether the path under test ran; a
                # timing round on a path that never engaged is hours of GPU for an INCONCLUSIVE (VERIFY-ROWS: both arms mtp, change DFlash-only)
                refused = self.engagement_failures(need_arm=True)
                if refused:
                    self.engagement_refused = refused
                    self.log(
                        "engagement refused before any timing round: "
                        + "; ".join(refused)
                    )
                    break
        for s in diag:
            self.diagnostic(s)
        self.next_round = max(self.next_round, n_rounds)
        out = []
        # M24: what each stage cost (wall seconds and the queue's GPU seconds), so a verdict's minutes can be attributed
        for s in self.stages:
            t0, g0 = time.time(), self.gpu_s
            if s in engagement.PERF_STAGES and getattr(
                self, "engagement_refused", None
            ):
                r = self.stage_result(
                    s, list(self.engagement_refused), [], {"engagement_refused": True}
                )
            else:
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

    # -- fp32-reference KLD (capture jobs of scripts/kldcap, not arm sessions)

    # -- the store
    def ingest(self, v: dict, started: float) -> None:
        store = ResultStore(self.results or None)
        rid = self.run_id
        from .store import runs as run_tables

        # the normalized record (run, stages, every metric with its interval, the environment it ran in)
        try:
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
            from . import trend

            trend.report_regressions(
                store.root, REPO_ROOT
            )  # the history follows every verdict; a new REGRESSION flag wakes the lead
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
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
                    # a memory row carries GiB, not percent: it is in the cell's evidence
                    continue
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
            "CANCELLED": "NOT_RUN",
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
