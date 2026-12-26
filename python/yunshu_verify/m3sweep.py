"""The M3 helper's correctness sweep: one job per plan key, run on the helper Mac through ``scripts/dev/m3run``.

``yunshu-verify m3sweep [--only KEY,...] [--commit REF] [--dry-run]`` replaces the retired ``scripts/dev/m3sweep``. The
jobs are the same ones (``scripts/research/m3sweep_jobs.py``, one argv per key, see ``job_argv``); what changed is the
lane: each key is one m3run session of the committed ``REF`` (a clean detached worktree), and the helper side runs the
job through ``python -m yunshu_verify.m3sweep worker``, which reports one ``VERIFY-M3SWEEP`` record with the job's exit
code, its output and the device it ran on. The local side judges that record and fails closed: a missing record, a
nonzero exit, an incomplete or failed output, or a device other than m3 is FAIL; a stall or a timeout is INFRA.

The M3 is portability and correctness evidence only: no tok/s, no timing verdict. Verdict: ``<BUILD>/<sha7>-<time>/verdict.json``
(same keys as before: ``verdict``, ``sha``, ``jobs``, ``note``); every key's cell is stored as ``m3sweep:<key>`` in a run of
tier ``m3`` in the result store.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import REPO_ROOT, paths
from .runner import NOTHING, tally, tally_line

MODELS = paths.MODELS_PRIMARY
BUILD = paths.M3SWEEP
JOBS_PY = "scripts/research/m3sweep_jobs.py"
M3RUN = "scripts/dev/m3run"
RECORD = "VERIFY-M3SWEEP "
INFRA_RC = (
    124,
    255,
)  # the helper's stall guard / a dropped ssh session: no evidence about the commit
ROUTE_KEYS = (
    "routes",
    "routes-speech",
    "routes-ocr",
    "routes-image",
    "routes-embed",
    "routes-embed2",
)

# key -> (job kind, checkpoints under MODELS, declared GB (the old queue's admission; the helper lane has none), timeout min).
# The 14 keys of the retired scripts/dev/m3sweep (their names keep the retired checkpoints: q25-3b is now the second
# model family, Gemma 4 E4B, and q35-2b the 9B (the 0.8B answers the strict session's question wrongly); B-577); legacy:m3sweep.<key> in sources/legacy.py reads this dict.
PLAN = {
    "env": ("env", [], 1, 20),
    "wire-q25-3b": ("wire", ["mlx-community/gemma-4-e4b-it-4bit"], 8, 30),
    "wire-q35-08b": ("wire", ["Qwen3.5-0.8B-MLX-bf16"], 5, 25),
    "wire-q35-9b": ("wire", ["Qwen3.5-9B-MLX-4bit"], 12, 40),
    # one job, servers one after the other (the lane has three ports for them: 18994-18996)
    "routes": (
        "routes",
        ["Qwen3.5-0.8B-MLX-bf16", "mlx-community/Llama-3.1-8B-Instruct-4bit"],
        16,
        45,
    ),
    # input omni on a real server: Gemma 4 E2B (audio / image / video in), then Gemma + ASR + TTS
    # for the Realtime voice cascade; the spoken fixture comes from the TTS (servers one at a time)
    "omni-gemma": (
        "omni",
        [
            "gemma-4-e2b-it-4bit",  # E4B 4 bit misses the spoken word here (B-595)
            "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
            "Qwen3-ASR-1.7B-bf16",
        ],
        14,
        40,
    ),
    # one server per modality (served-path checks); TTS and ASR share a job: the speech is transcribed
    "routes-speech": ("routes", [], 14, 20),
    "routes-ocr": ("routes", [], 8, 20),
    "routes-image": ("routes", [], 14, 20),
    "routes-embed": ("routes", [], 6, 20),
    "routes-embed2": ("routes", [], 8, 20),
    "agent-q35-2b": ("agent", ["Qwen3.5-9B-MLX-4bit"], 12, 40),
    "agent-q25-3b": ("agent", ["mlx-community/gemma-4-e4b-it-4bit"], 8, 35),
    "units": (
        "units",
        ["mlx-community/gemma-4-e4b-it-4bit", "Qwen3.5-0.8B-MLX-bf16"],
        3,
        20,
    ),
}

# the multi-model server (model load / unload routes) of a routes job: models it serves
MEDIA = {
    "routes-speech": [
        "tts=Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
        "asr=Qwen3-ASR-1.7B-bf16",
        "translate=whisper-large-v3-mlx",
    ],
    "routes-ocr": ["ocr=GLM-OCR-bf16"],
    "routes-image": ["image=Z-Image-Turbo-mflux-4bit"],
    "routes-embed": ["embed=Qwen3-Embedding-0.6B"],
    # EmbeddingGemma 2: text / image / audio / video; its reference is the transformers-only recipe
    "routes-embed2": ["embed2=google/embeddinggemma-2"],
}
MULTI = {
    "routes": ["Qwen3.5-0.8B-MLX-bf16", "mlx-community/Llama-3.1-8B-Instruct-4bit"]
}
STRICT = {
    "agent-q35-2b"
}  # models that must follow the one-Read-per-turn protocol exactly

# the checkpoints the helper may hold (the same list as scripts/dev/gpuq_remote.py M3_MODELS; a test keeps them equal)
M3_MODELS = frozenset(
    {
        "Qwen3.5-0.8B-MLX-bf16",
        "Qwen3.5-9B-MLX-4bit",
        "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
        "Qwen3-ASR-1.7B-bf16",
        "GLM-OCR-bf16",
        "Z-Image-Turbo-mflux-4bit",
        "Qwen3-Embedding-0.6B",
        "embeddinggemma-2",
        "gemma-4-e4b-it-4bit",
        "gemma-4-e2b-it-4bit",
        "Llama-3.1-8B-Instruct-4bit",
        "whisper-large-v3-mlx",
    }
)


def referenced_models(name: str) -> list[str]:
    """Checkpoint names (relative to MODELS) a key's job reads, in argv order, without repeats."""
    kind, models, _gb, _tmo = PLAN[name]
    named = [*models]
    if kind == "routes":
        named += [m.partition("=")[2] for m in MEDIA.get(name, [])]
        named += MULTI.get(name, [])
    out: list[str] = []
    for m in named:
        if m not in out:
            out.append(m)
    return out


def allowlist_problems(name: str) -> list[str]:
    """Checkpoints of a key that the helper may not hold (refused before anything is synced or run)."""
    return [
        f"{Path(m).name}: not on the helper allowlist"
        for m in referenced_models(name)
        if Path(m).name not in M3_MODELS
    ]


def job_argv(name: str, model_path, out: str) -> list[str]:
    """The job's argv after the interpreter (pure). ``model_path(m)`` gives the path of a checkpoint name: the
    local MODELS directory for a dry run, $M3_MODELS/<basename> on the helper (m3run syncs it there)."""
    kind, models, _gb, _tmo = PLAN[name]
    cmd = [JOBS_PY, kind, "--out", out]
    if kind == "env":
        cmd.append("--sync")
    if kind == "omni":
        return [
            JOBS_PY, "omni", "--mode", "small", "--out", out,
            "--model", model_path(models[0]), "--tts", model_path(models[1]),
            "--asr", model_path(models[2]),
        ]  # fmt: skip
    if kind == "agent" and name in STRICT:
        cmd.append("--strict")
    for m in models:
        cmd += ["--model", model_path(m)]
    for m in MEDIA.get(name, []) if kind == "routes" else []:
        needs, _, mod = m.partition("=")
        cmd += ["--media", f"{needs}={model_path(mod)}"]
    for m in MULTI.get(name, []) if kind == "routes" else []:
        cmd += ["--multi", model_path(m)]
    return cmd


def local_argv(name: str, out: str) -> list[str]:
    """The argv of a key's job on this machine (dry run and the plan's record)."""
    return ["python", *job_argv(name, lambda m: str(MODELS / m), out)]


def helper_argv(name: str, out: str) -> list[str]:
    """The argv the helper runs: checkpoints under its M3_MODELS directory, by basename (as m3run syncs them)."""
    root = os.environ.get("M3_MODELS", "")
    return ["python", *job_argv(name, lambda m: os.path.join(root, Path(m).name), out)]


def judge_output(d) -> list[str]:
    """Problems with one job's output dict (pure). Empty list = the job passed."""
    if d is None:
        return ["output missing"]
    if not isinstance(d, dict):
        return ["output not a JSON object"]
    bad = []
    if d.get("complete") is not True:
        bad.append("output not complete")
    if d.get("pass") is not True:
        bad += [str(f)[:300] for f in d.get("failures", [])] or ["pass is not true"]
    dev = d.get("device") or d.get("execution_device")
    if dev not in (None, "m3"):
        bad.append(f"ran on {dev!r}, not the M3")
    return bad


def judge_record(rc: int, records: list[str]) -> tuple[str, list[str], dict | None]:
    """(status, problems, output) of one key from the m3run exit code and its VERIFY-M3SWEEP records (pure).

    PASS only when exactly one record came back, the job exited 0 and its output judges clean on the m3.
    INFRA when the helper never finished (the stall guard, a dropped ssh, a job timeout); FAIL otherwise."""
    if len(records) != 1:
        status = "INFRA" if rc in INFRA_RC else "FAIL"
        return (
            status,
            [f"no worker record ({len(records)} seen; m3run exited {rc})"],
            None,
        )
    try:
        rec = json.loads(records[0])
    except ValueError as e:
        return "FAIL", [f"worker record not JSON: {e}"], None
    if not isinstance(rec, dict):
        return "FAIL", ["worker record not an object"], None
    out = rec.get("output")
    if rec.get("timed_out"):
        return "INFRA", [f"timed out after the job's limit (rc {rec.get('rc')})"], out
    if rc in INFRA_RC:
        return "INFRA", [f"m3run exited {rc}"], out
    problems = []
    if rec.get("device") != "m3":
        problems.append(f"worker ran on {rec.get('device')!r}, not the m3")
    if rc != 0:
        problems.append(f"m3run exited {rc}")
    if rec.get("rc") != 0:
        problems.append(f"job exited {rec.get('rc')}")
    problems += judge_output(out)
    return ("PASS" if not problems else "FAIL"), problems, out


def route_coverage(outputs: dict, selected) -> list[str]:
    """Problems with route coverage (pure over the routes outputs): every served route of the registry must have a
    passing SERVED check in one of the routes keys. Judged only over the complete routes set; a run that selected
    part of it cannot judge coverage and says nothing here."""
    if not set(ROUTE_KEYS) <= set(selected):
        return []
    verified: set = set()
    for k in ROUTE_KEYS:
        verified |= set((outputs.get(k) or {}).get("verified_served_routes", []))
    sys.path.insert(0, str(REPO_ROOT / "scripts/research"))
    import route_checks as rc

    # "native" checks (Qwen3-Omni, 20 GB) and "video" (MiniMax H3, video_served in route_checks_media.py: ~27 GiB peak,
    # run in a production window, 04f9cfb51) are M5 jobs, never on the laptop
    want = rc.served_routes(exclude_needs=("native", "video"))
    return [f"route has no passing SERVED check: {r}" for r in sorted(want - verified)]


def known_gaps(outputs: dict) -> dict:
    """Open known gaps the jobs reported (carried with every verdict, never silently dropped)."""
    seen: dict = {}
    for k, d in outputs.items():
        for g, v in ((d or {}).get("known_gaps") or {}).items():
            seen.setdefault(g, {"what": v["what"], "jobs": {}})["jobs"][k] = v["count"]
    return seen


def env_versions(outputs: dict):
    """SDK / MLX versions the M3 venv had (from the env job's output)."""
    return (outputs.get("env") or {}).get("versions")


def select(only) -> list[str]:
    """The keys to run: the whole plan, or the named keys (comma lists or repeated), in plan order."""
    if not only:
        return list(PLAN)
    want = {k.strip() for o in only for k in o.split(",") if k.strip()}
    unknown = sorted(want - set(PLAN))
    if unknown:
        raise ValueError(f"unknown m3sweep key(s) {unknown}; the keys are {list(PLAN)}")
    return [k for k in PLAN if k in want]


def m3run_argv(name: str, tree: Path) -> list[str]:
    """The m3run session of one key: the committed tree at ``tree``, the key's checkpoints synced, the worker runs."""
    cmd = [str(tree / M3RUN), "--committed"]
    for m in referenced_models(name):
        cmd += ["--model", str(MODELS / m)]
    return [
        *cmd,
        "--",
        "python",
        "-m",
        "yunshu_verify.m3sweep",
        "worker",
        "--key",
        name,
    ]


def drop_models(top: str, names: list[str]) -> None:
    """The sweep's checkpoints leave the helper when the sweep ends: its disk is the user's, and a copy over the local
    network costs a minute. The 0.8B stays (m3run keeps it, as every tiny checkpoint)."""
    if names:
        sh([str(Path(top) / M3RUN), "--drop", *names])


def run_m3run(cmd: list[str], cwd: Path) -> tuple[int, list[str]]:
    """Run one m3run session; returns (exit code, the VERIFY-M3SWEEP records it printed). Other output is echoed."""
    proc = subprocess.Popen(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    records: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        if line.startswith(RECORD):
            records.append(line[len(RECORD) :].strip())
        else:
            print(line, end="", flush=True)
    return proc.wait(), records


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def clean_worktree(top, sha, path):
    """A detached worktree of the committed ``sha`` at ``path``: exactly the commit, no edits of the checkout
    (tracked or untracked). Fail closed: refuses a worktree that is not clean."""
    r = sh(["git", "-C", str(top), "worktree", "add", "-q", "--detach", str(path), sha])
    if r.returncode:
        raise SystemExit(
            f"m3sweep: cannot create a worktree of {sha[:7]}: {r.stderr.strip()}"
        )
    dirty = sh(["git", "-C", str(path), "status", "--porcelain"]).stdout.strip()
    if dirty:
        raise SystemExit(f"m3sweep: worktree of {sha[:7]} is not clean:\n{dirty}")
    return str(path)


def run(commit="HEAD", only=None, results=None, dry_run=False) -> int:
    keys = select(only)
    top = sh(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--show-toplevel"]
    ).stdout.strip()
    if not top:
        raise SystemExit("m3sweep: run inside a Yunshu checkout")
    sha = sh(
        ["git", "-C", top, "rev-parse", "--verify", "-q", f"{commit}^{{commit}}"]
    ).stdout.strip()
    if not sha:
        raise SystemExit(f"m3sweep: unknown ref {commit}")
    if dry_run:
        plan = [
            {
                "key": k,
                "argv": local_argv(k, "<OUT>"),
                "models": [str(MODELS / m) for m in referenced_models(k)],
            }
            for k in keys
        ]
        print(json.dumps(plan, indent=1))
        return 0
    outdir = BUILD / f"{sha[:7]}-{time.strftime('%m%d-%H%M%S')}"
    outdir.mkdir(parents=True)
    tree = Path(clean_worktree(top, sha, outdir / "src"))
    started = time.time()
    results_by_key: dict = {}
    outputs: dict = {}
    timing: dict = {}
    try:
        for k in keys:
            problems = allowlist_problems(k)
            if problems:
                results_by_key[k] = ("FAIL", problems)
                continue
            t0 = time.monotonic()
            print(f"m3sweep: {k} on the helper", flush=True)
            rc, records = run_m3run(m3run_argv(k, tree), tree)
            timing[k] = round(time.monotonic() - t0, 1)
            status, problems, out = judge_record(rc, records)
            results_by_key[k] = (status, problems)
            outputs[k] = out
            if out is not None:
                (outdir / f"{k}.json").write_text(json.dumps(out, indent=1))
    finally:
        sh(["git", "-C", top, "worktree", "remove", "--force", str(tree)])
        drop_models(
            top, sorted({Path(n).name for k in timing for n in referenced_models(k)})
        )
    coverage_problems = route_coverage(outputs, keys)
    if coverage_problems:
        results_by_key["route-coverage"] = ("FAIL", coverage_problems)
    statuses = [s for s, _ in results_by_key.values()]
    if not results_by_key:
        overall = "NOT_RUN"
    elif "FAIL" in statuses:
        overall = "FAIL"
    elif "INFRA" in statuses:
        overall = "INFRA"
    elif "PASS" in statuses:
        overall = "PASS"
    else:
        overall = NOTHING
    v = {
        "verdict": overall if overall in ("PASS", "INFRA", NOTHING) else "FAIL",
        "counts": tally(statuses),
        "sha": sha,
        "jobs": {
            k: {"label": f"m3run-{sha[:7]}-{k}", "status": s, "problems": p}
            for k, (s, p) in results_by_key.items()
        },
        "known_gaps": known_gaps(outputs),
        "env_versions": env_versions(outputs),
        "note": "M3 portability/correctness evidence only; no timing verdict",
    }
    (outdir / "verdict.json").write_text(json.dumps(v, indent=1))
    store_run(results or None, sha, started, results_by_key, timing, overall, only)
    print(f"m3sweep {sha[:7]}: {v['verdict']}  ({outdir / 'verdict.json'})")
    print(f"  {tally_line(statuses, 'keys')}")
    for g, info in v["known_gaps"].items():
        print(f"  known gap {g}: {info['what']} {info['jobs']}")
    for k, info in v["jobs"].items():
        for p in info["problems"]:
            print(f"  {k}: {p}")
    return 0 if v["verdict"] == "PASS" else 1


def store_run(results, sha, started, results_by_key, timing, overall, only) -> None:
    """One run of tier m3 in the result store: a cell per key (m3sweep:<key>), the coverage rows, the run's verdict."""
    from . import coverage as cov
    from . import manifest, report, runner
    from .store import ResultStore

    store = ResultStore(results)
    run_id = runner.new_run_id(sha, "m3sweep")
    extra = {"commit_sha": sha, "branch": "m3sweep"}
    store.append(run_id, runner.run_event(run_id, "m3", "m3", started, **extra))
    cells = []
    for k, (status, problems) in results_by_key.items():
        cell_id = f"m3sweep:{k}"
        cells.append(
            {
                "t": "cell",
                "run_id": run_id,
                "cell_id": cell_id,
                "session_id": f"{run_id}/m3",
                "model": ",".join(referenced_models(k)) if k in PLAN else "-",
                "variant": "default",
                "status": status,
                "wall_s": timing.get(k, 0.0),
                "probes_json": {},
                "reasons": problems,
            }
        )
        store.append(run_id, cells[-1])
    by_cell: dict = {}
    for c in cells:
        by_cell.setdefault(c["cell_id"], []).append(c["status"])
    for e in report.coverage_events(
        run_id, cov.evaluate_repo(manifest.build()), by_cell
    ):
        store.append(run_id, e)
    verdict = overall if overall in ("PASS", "INFRA", "NOT_RUN", NOTHING) else "FAIL"
    store.append(
        run_id,
        runner.run_event(run_id, "m3", "m3", started, ended=time.time(), verdict=verdict,
                         wall_s=round(time.time() - started, 1), **extra),
    )  # fmt: skip
    store.close()


def worker(key: str, timeout_min: float | None = None) -> int:
    """Helper side: run one key's job from this tree (the m3run session's command) and report one record.

    The job runs in its own process group so a timeout kills its servers too. The record carries the exit code, the
    output JSON the job wrote and the device m3run set (GPUQ_DEVICE); the local side judges it."""
    import tempfile

    if key not in PLAN:
        raise SystemExit(f"m3sweep worker: unknown key {key}")
    if not os.environ.get("M3_MODELS"):
        raise SystemExit(
            "m3sweep worker: M3_MODELS is not set (run it through scripts/dev/m3run)"
        )
    limit = (timeout_min or PLAN[key][3]) * 60
    fd, out = tempfile.mkstemp(
        prefix=f"m3sweep-{key}-", suffix=".json", dir=os.environ.get("TMPDIR") or None
    )
    os.close(fd)
    proc = subprocess.Popen(
        helper_argv(key, out), cwd=REPO_ROOT, start_new_session=True
    )
    timed_out = False
    try:
        rc = proc.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            rc = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            rc = proc.wait()
    try:
        output = json.loads(Path(out).read_text())
    except (OSError, ValueError):
        output = None
    finally:
        Path(out).unlink(missing_ok=True)
    rec = {
        "key": key,
        "rc": 124 if timed_out else rc,
        "timed_out": timed_out,
        "device": os.environ.get("GPUQ_DEVICE"),
        "output": output,
    }
    print(RECORD + json.dumps(rec, sort_keys=True), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="m3sweep")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser(
        "worker", help="helper side: run one key's job and report its record"
    )
    w.add_argument("--key", required=True, choices=sorted(PLAN))
    w.add_argument("--timeout-min", type=float)
    a = ap.parse_args(argv)
    return worker(a.key, a.timeout_min)


if __name__ == "__main__":
    sys.exit(main())
