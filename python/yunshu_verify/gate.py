"""``yunshu-verify gate``: scripts/release/gate.sh through gpuq, one job per stage, persisted per commit.

A rerun on the same commit skips stages that already passed (the 68-minute gate that failed
at its last stage used to start over). A stage passes when its check rows (results-*.jsonl)
have no FAIL / CONTENDED, at least one PASS, and the job exited 0.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import socket
import subprocess
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from . import REPO_ROOT, runner
from .gpuq import MAIN_CHECKOUT, Gpuq, InfraError
from .store import default_root

REPO = REPO_ROOT
RUNS = default_root() / "gate"
VENV_PY = os.environ.get("VERIFY_PY") or str(MAIN_CHECKOUT / ".venv/bin/python")


def now() -> float:
    return time.time()


def sha(*parts: object, n: int = 12) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:n]


def git(*args: str, cwd: Path | str | None = None) -> str:
    r = subprocess.run(
        ["git", *args], cwd=str(cwd or REPO), capture_output=True, text=True
    )
    if r.returncode != 0:
        raise InfraError(f"git {' '.join(args)}: {r.stderr.strip()[:300]}")
    return r.stdout.strip()


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # torn last line from a killed writer
            continue
    return rows


def write_json_atomic(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str))
    os.replace(tmp, path)


class RunDir:
    """Evidence of one gate run: ``<stage>.jsonl`` rows per stage and the verdict."""

    def __init__(self, path: Path):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)

    def append(self, stage: str, row: dict) -> None:
        row = dict(row, t=round(now(), 1))
        with (self.path / f"{stage}.jsonl").open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def rows(self, stage: str) -> list[dict]:
        return read_jsonl(self.path / f"{stage}.jsonl")


def checkpoint_identity(model: object) -> str:
    from .abkld import checkpoint_identity as ident

    return ident(str(model))


# stage -> (check-row prefix, timeout min, mem GB, stall min)
def _load_stage_table() -> tuple[dict[str, tuple[str, float, int, int]], list[str]]:
    with open(Path(__file__).with_name("gate_stages.toml"), "rb") as fh:
        table = tomllib.load(fh)
    stages = {
        name: (s["prefix"], s["timeout_min"], s["mem_gb"], s["stall_min"])
        for name, s in table["stage"].items()
        if s["runner"] in ("both", "verify")
    }
    return stages, list(table["default"])


# prefix of a stage's check rows, timeout (min), memory (GB), stall (min): python/yunshu_verify/gate_stages.toml, the one
# stage table gate.sh reads too. "long" is not a gate.sh stage: `yunshu-verify quality` (its own gpuq jobs).
GATE_STAGES, DEFAULT_STAGES = _load_stage_table()
# what the long stage does NOT check, written into its report, the verdict and the log so nobody reads it as covered
LONG_NOT_COVERED = (
    "NOT COVERED: contexts above 65K (the quality corpus ends at 65K windows); "
    "64K-128K is unverified by this stage"
)


def _free_port(first: int = 18990, last: int = 18998) -> int:
    """A free port of the shared range 18990-18998 at submit time; raises when all are busy."""
    for p in range(first, last + 1):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
            except OSError:
                continue
        return p
    raise RuntimeError(f"no free port in {first}-{last} (all busy)")


def local_env() -> dict:
    """KEY=VALUE lines of the main checkout's scripts/research/local.env (model paths etc.)."""
    out: dict[str, str] = {}
    p = MAIN_CHECKOUT / "scripts/research/local.env"
    try:
        text = p.read_text()
    except OSError:  # absent, or unreadable from a sandboxed CI clone
        return out
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v.strip().strip('"')
    return out


_ENV_PREFIXES = ("M_", "GATE_", "AGENT_", "MMLU_", "SOAK_")
_ENV_NAMES = (
    "M", "FAMILIES", "CLIENT", "PULL_REPO", "MODELS_DIR", "WHEEL", "YENV", "YP",
    "BA", "BV", "RESULTS", "URL", "GH",
)  # fmt: skip


def stage_fingerprint(
    name: str, env: dict, commit: str, repo: Path, base: str = ""
) -> str:
    """Everything a stage's result depends on besides HEAD: the env the gate reads (job env and
    process env), the checkpoint identity of every model path it names, the long reference, and
    the tracked tree's uncommitted changes (the install builds the working tree): the same
    edits reuse, any other edit reruns."""
    merged = {
        k: v
        for k, v in os.environ.items()
        if k in _ENV_NAMES or k.startswith(_ENV_PREFIXES)
    }
    merged.update(env)
    merged.pop("OUT", None)
    models: dict[str, Any] = {}
    for k, v in merged.items():
        if k == "M" or k.startswith("M_"):
            models[k] = checkpoint_identity(v)
        elif k.endswith("MODELS_DIR") and Path(str(v)).is_dir():
            models[k] = {
                d.name: checkpoint_identity(d)
                for d in sorted(Path(str(v)).iterdir())
                if d.is_dir()
            }
    dirty = git("diff", "HEAD", cwd=repo)
    return sha(name, commit, merged, models, base, dirty, n=16)


def judge_rows(rows: list, prefix: str) -> tuple[bool, list]:
    """(passed, reasons) for the check rows of one gate stage (pure; unit-tested).

    A SKIP row fails the stage unless the row is marked optional."""
    mine = [r for r in rows if str(r.get("check", "")).startswith(prefix)]
    bad = [
        f"{r['check']}: {r.get('status')} {str(r.get('detail', ''))[:200]}"
        for r in mine
        if r.get("status") != "PASS"
        and not (r.get("status") == "SKIP" and r.get("optional") is True)
    ]
    if not mine:
        return False, ["no check rows recorded (stage did not run to completion)"]
    if not any(r.get("status") == "PASS" for r in mine):
        bad.append("no PASS rows")
    return not bad, bad


def long_base(repo: Path) -> str:
    """The release reference for the long suite: the newest v* tag before HEAD (HEAD itself
    being tagged means the release under test, so the tag before it), else origin/main."""
    for rev in ("HEAD", "HEAD^"):
        try:
            tag = git(
                "describe", "--tags", "--abbrev=0", "--match", "v*", rev, cwd=repo
            )
        except Exception:  # noqa: BLE001 - no tag reachable
            continue
        if tag and git("rev-parse", tag + "^{commit}", cwd=repo) != git(
            "rev-parse", "HEAD", cwd=repo
        ):
            return _after_mlx_pin(repo, tag)
    return "origin/main"


def _after_mlx_pin(repo: Path, ref: str) -> str:
    """``ref``, or the MLX main pin merge when ``ref`` predates it: such a base cannot compile its own Metal
    kernels against the shared venv's MLX (yunshu-verify ab refuses it), so the oldest comparable base is the pin."""
    from .mlxpin import PIN_MERGE

    try:
        git("cat-file", "-e", PIN_MERGE + "^{commit}", cwd=repo)
    except Exception:  # noqa: BLE001 - a repo without the pin commit (a test repo, a shallow clone): keep ref
        return ref
    try:
        git("merge-base", "--is-ancestor", PIN_MERGE, ref, cwd=repo)
    except Exception:  # noqa: BLE001 - not an ancestor: the tag predates the pin
        return PIN_MERGE
    return ref


def run_long_stage(a, log, runs, priority) -> tuple[bool, list, str]:
    """The quality gate (user decision 2026-12-05; token identity is not a gate): candidate = the commit under test, base = long_base.
    Its own gpuq capture jobs, waited for; only exit 0 (PASS) passes: FAIL, INCONCLUSIVE (a missing calibration, a failed job, a path
    that did not engage) and an infra error all fail the stage."""
    from . import quality

    ns = argparse.Namespace(  # the `yunshu-verify quality` defaults
        model=a["model"],
        base=a["base"],
        cand=a["cand"],
        cand_mode="base",
        cand_env=[],
        calibrate=False,
        controls=False,
        paths="",
        no_wait=False,
        boot=1000,
        mem_gb=0.0,
        timeout=20.0,
        priority=priority,
    )
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            rc = quality.run(ns)
    except InfraError as exc:
        out.write(f"infra error: {exc}\n")
        rc = quality.EXIT["INCONCLUSIVE"]
    text = out.getvalue().rstrip() + "\n" + LONG_NOT_COVERED + "\n"
    report = Path(runs or RUNS) / f"quality-long-{a['cand'][:12]}.txt"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text)
    log(text.rstrip())
    if rc == 0:
        return True, [], str(report)
    verdict = {v: k for k, v in quality.EXIT.items()}.get(rc, f"exit {rc}")
    tail = [x for x in out.getvalue().splitlines() if x.strip()][-1:]
    return False, [f"quality {verdict}", *tail], str(report)


def read_stage_rows(out_dir: Path) -> list:
    rows: list = []
    for f in sorted(out_dir.glob("results-*.jsonl")):
        rows += read_jsonl(f)
    return rows


def run_gate(
    stages: list | None = None,
    resume: bool = True,
    gq: Gpuq | None = None,
    log: Callable[[str], None] = print,
    runs: Path | None = None,
    repo: Path | None = None,
    extra_env: dict | None = None,
    priority: int = 0,
    label_prefix: str | None = None,
    cell_timeout_min: float | None = None,
    waive: dict | None = None,
    waived_by: str = "",
) -> int:
    """Every requested stage runs even after another failed, so one run reports them all; a rerun on the same commit reuses the
    stages that passed. ``waive`` = {stage: reason}, signed by ``waived_by``, records that a stage is not run or judged for this
    commit; the verdict lists every waiver."""
    if cell_timeout_min is not None and (
        not math.isfinite(cell_timeout_min) or cell_timeout_min <= 0
    ):
        raise InfraError("cell timeout must be finite and positive")
    label_prefix = (
        label_prefix
        or os.environ.get("VERIFY_LABEL_PREFIX")
        or os.environ.get("YV_LABEL_PREFIX")
        or os.environ.get("GPUQ_OWNER")
        or "infra"
    )
    gq = gq or Gpuq()
    gq.gate = (
        True  # every job of the gate (incl. the long suite's cells) is a verdict job
    )
    repo = repo or REPO
    stages = stages or list(DEFAULT_STAGES)
    unknown = [s for s in stages if s not in GATE_STAGES]
    if unknown:
        raise InfraError(f"unknown gate stage {unknown}; {sorted(GATE_STAGES)}")
    waive = dict(waive or {})
    if waive:
        bad = sorted(set(waive) - set(stages))
        if bad:
            raise InfraError(f"cannot waive a stage that is not requested: {bad}")
        if not waived_by.strip() or not all(str(v).strip() for v in waive.values()):
            raise InfraError("a waiver needs a reason and who grants it")
    commit = git("rev-parse", "HEAD", cwd=repo)
    if git("status", "--porcelain", "--untracked-files=no", cwd=repo):
        log(
            "warning: tracked changes in the tree; stages reuse only results of this same diff"
        )
    rd = RunDir((runs or RUNS) / f"gate-{commit[:12]}")
    env = dict(local_env())
    env.update(extra_env or {})
    if cell_timeout_min is not None:
        env["GATE_CELL_TIMEOUT_MIN"] = str(cell_timeout_min)
    # the install root is on an external disk (never the internal one); the stages see the same root through their job env
    gate_root = env.setdefault("GATE_ROOT", str(default_root().parent / "gate-root"))
    marker = Path(gate_root) / ".verify-install-commit"
    results = []
    for name in stages:
        prefix, timeout, mem, stall = GATE_STAGES[name]
        if name in waive:
            rd.append(
                name,
                {
                    "ev": "waived",
                    "reason": waive[name],
                    "by": waived_by,
                    "ts": time.time(),
                },
            )
        stored = [r for r in rd.rows(name) if r.get("ev") == "waived"]
        if stored and (resume or name in waive):
            w = stored[-1]
            results.append(
                {"name": name, "status": "WAIVED", "reason": w["reason"], "by": w["by"]}
            )
            log(f"gate {name}: WAIVED by {w['by']}: {w['reason']}")
            continue
        if cell_timeout_min is not None and name != "long":
            timeout = cell_timeout_min
        prior = [r for r in rd.rows(name) if r.get("ev") == "stage_complete"]
        marker_ok = marker.exists() and marker.read_text().strip() == commit
        # the tools under $GATE_ROOT must still be this commit's install, else a pass is stale
        # (also for partial-stage runs; the long suite builds its own arms and needs no install)
        fresh = marker_ok or name in ("long", "blocks")
        base_ref = ""
        if name == "long":
            base_ref = env.get("GATE_LONG_BASE") or long_base(repo)
            with contextlib.suppress(InfraError):
                base_ref += "@" + git("rev-parse", base_ref + "^{commit}", cwd=repo)
        fp = stage_fingerprint(name, env, commit, repo, base_ref)
        if (
            resume
            and prior
            and prior[-1].get("passed")
            and fresh
            and prior[-1].get("fp") == fp
        ):
            log(
                f"gate {name}: passed earlier on {commit[:12]} (job {prior[-1].get('job')}), skipped"
            )
            results.append(
                {
                    "name": name,
                    "status": "PASS",
                    "reused": True,
                    "job": prior[-1].get("job"),
                }
            )
            continue
        if not fresh and name != "install":
            # the tools under $GATE_ROOT are another commit's (install failed, was waived or was not run): a stage
            # would test that old wheel and record its PASS for this commit
            reasons = [
                f"no install of {commit[:12]} under {gate_root}: run the install stage"
            ]
            rd.append(
                name,
                {
                    "ev": "stage_complete",
                    "passed": False,
                    "reasons": reasons,
                    "job": "-",
                    "fp": fp,
                },
            )
            results.append({"name": name, "status": "NOT_RUN", "reasons": reasons})
            log(f"gate {name}: NOT_RUN {reasons[0]}")
            continue
        if name == "blocks":
            from . import blocksrun

            models = [
                m for m in env.get("GATE_BLOCKS_MODELS", "").split(",") if m
            ] or list(blocksrun.TIER1)
            log(
                f"gate blocks: per-block contracts of {', '.join(models)} at {commit[:12]}"
            )
            try:
                ok, reasons, where = blocksrun.run(
                    models,
                    commit,
                    env.get("MODELS_DIR"),
                    runs and str(runs),
                    priority,
                    g=gq,
                    log=log,
                )
            except (InfraError, KeyError) as exc:
                ok, reasons, where = False, [f"blocks: {exc}"], "-"
            rd.append(
                name,
                {
                    "ev": "stage_complete",
                    "passed": ok,
                    "reasons": reasons,
                    "job": where,
                    "fp": fp,
                },
            )
            results.append(
                {
                    "name": name,
                    "status": "PASS" if ok else "FAIL",
                    "reasons": reasons,
                    "job": where,
                }
            )
            log(f"gate blocks: {'PASS' if ok else 'FAIL'} {'; '.join(reasons)[:300]}")
            continue
        if name == "long":
            model = env.get("M", "")
            base = env.get("GATE_LONG_BASE") or long_base(repo)
            log(f"gate long: yunshu-verify quality base {base} cand HEAD {commit[:12]}")
            if not model or not Path(model).is_dir():
                ok, reasons, where = (
                    False,
                    [f"M (Qwen3.8-27B) not set or missing: {model!r}"],
                    "-",
                )
            else:
                ok, reasons, where = run_long_stage(
                    {"base": base, "model": model, "cand": commit},
                    log,
                    runs,
                    priority,
                )
            rd.append(
                name,
                {
                    "ev": "stage_complete",
                    "passed": ok,
                    "reasons": reasons,
                    "job": where,
                    "fp": fp,
                },
            )
            results.append(
                {
                    "name": name,
                    "status": "PASS" if ok else "FAIL",
                    "reasons": reasons,
                    "job": where,
                }
            )
            log(f"gate long: {'PASS' if ok else 'FAIL'} {'; '.join(reasons)[:300]}")
            continue
        out_dir = rd.path / f"gate-{name}"
        out_dir.mkdir(exist_ok=True)
        for f in out_dir.glob("results-*.jsonl"):
            f.unlink()  # a stage's rows are all from this attempt
        stage_sel = {"soak-mmlu": "soak-mmlu", "soak-realistic": "soak-realistic"}.get(
            name, name
        )
        job_env = {
            "STAGE": stage_sel,
            "OUT": str(out_dir),
            "PORT": str(_free_port()),
            "PY": VENV_PY,
            "MMLU_DATA": str(
                MAIN_CHECKOUT / "reference/omlx/omlx/eval/data/mmlu_pro_test.jsonl"
            ),
            **env,
        }
        argv = [
            "env",
            *[f"{k}={v}" for k, v in sorted(job_env.items())],
            "zsh",
            str(repo / "scripts/release/gate.sh"),
        ]
        label = (
            f"{label_prefix}-gate-{commit[:8]}-{name}-t{int(now()) % 100000 + 10000}"
        )
        jid = gq.submit(
            label,
            argv,
            timeout_min=timeout,
            stall_min=stall,
            mem_gb=mem,
            priority=priority,
            cwd=repo,
            quiet=name == "serve-27b",
            # a newer head of the same gate stage on this line replaces the older one that has not started (MS-139: stale heads started)
            supersede=True,
        )
        rd.append(name, {"ev": "cell_submitted", "cell": name, "job": jid})
        log(f"gate {name}: job {jid}")
        job = gq.wait(jid)
        ok, reasons = judge_rows(read_stage_rows(out_dir), prefix)
        if job.state != "done" or job.rc not in (0, None):
            if ok and job.state == "done" and job.rc == 1:
                # rc 1 only reflects FAIL rows of other prefixes (none selected): rows decide
                pass
            else:
                ok = False
                reasons.append(f"job {jid} {job.state} rc={job.rc}")
        rd.append(
            name,
            {
                "ev": "stage_complete",
                "passed": ok,
                "reasons": reasons,
                "job": jid,
                "fp": fp,
            },
        )
        if ok and name == "install":
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(commit)
        results.append(
            {
                "name": name,
                "status": "PASS" if ok else "FAIL",
                "reasons": reasons,
                "job": jid,
            }
        )
        log(f"gate {name}: {'PASS' if ok else 'FAIL'} {'; '.join(reasons)[:300]}")
    failed = [r["name"] for r in results if r["status"] in ("FAIL", "NOT_RUN")]
    waived = [r for r in results if r["status"] == "WAIVED"]
    statuses = [r["status"] for r in results]
    # every stage waived, or none asked for: nothing was checked
    passed = "PASS" if "PASS" in statuses else runner.NOTHING
    overall = "FAIL" if failed else passed
    green = overall == "PASS"
    v: dict[str, Any] = {
        "schema": 1,
        "kind": "gate",
        "commit": commit,
        "overall": overall,
        "exit_code": 0 if green else 1,
        "counts": runner.tally(statuses),
        "stages": results,
        "failed": failed,
        "waived": waived,
        "ended": time.time(),
    }
    write_json_atomic(rd.path / "verdict.json", v)
    zh = "通過" if green else "失敗" if failed else "什麼都沒量到"
    md = [
        f"# 發布關卡：{zh}（{commit[:12]}）",
        "",
        runner.tally_line(statuses, "stages"),
        "",
    ]
    for r in results:
        md.append(
            f"- {r['name']}：{r['status']}"
            + (f"（{r['by']}：{r['reason']}）" if r["status"] == "WAIVED" else "")
            + (
                f"（{'；'.join(r.get('reasons', []))[:200]}）"
                if r.get("reasons")
                else ""
            )
            + (" [沿用先前結果]" if r.get("reused") else "")
        )
        if r["name"] == "long":
            md.append(f"  - {LONG_NOT_COVERED}")
    md += (
        ["", "```", f"release gate {commit[:12]}: {overall}"]
        + [f"  {r['name']}: {r['status']} job {r.get('job', '-')}" for r in results]
        + ["```"]
    )
    (rd.path / "verdict.md").write_text("\n".join(md) + "\n")
    log(f"gate {overall}: {rd.path / 'verdict.md'}")
    return cast("int", v["exit_code"])
