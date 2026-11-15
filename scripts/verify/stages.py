"""The verification ladder: one function per stage, each returns a StageResult.

A stage writes its final `stage_complete` record only when its analysis finished
(fail closed: missing evidence = fail). Cells are gpuq jobs run by execute.Executor.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import analyze
from . import probe as probe_mod
from .core import (
    PREFLIGHT_ALLOWLIST,
    REPO,
    VENV_PY,
    Arm,
    InfraError,
    RunDir,
    changed_files,
    checkpoint_identity,
    load_preflight_allowlist,
    read_jsonl,
    related_tests,
    unmapped_python_files,
)
from .core import sha as _sha
from .execute import Cell, Executor, timing_rejected
from .snapshot import stage_snapshot

DRAFTER_27B = "/Volumes/P5Plus/models/incoai/Qwen3.8-27B-DFlash2"


def _hidden_size(path) -> int | None:
    try:
        cfg = json.loads((Path(path) / "config.json").read_text())
    except (OSError, ValueError):
        return None
    for c in (cfg, cfg.get("text_config") or {}):
        if c.get("hidden_size"):
            return int(c["hidden_size"])
    return None


def has_mtp_head(model) -> bool:
    """A checkpoint with indexed native MTP weights (config mtp_num_hidden_layers > 0 and an indexed mtp.* tensor);
    the file-level twin of the engine's is_mtp_capable (a harness interpreter cannot import the engine)."""
    try:
        cfg = json.loads((Path(model) / "config.json").read_text())
        idx = json.loads((Path(model) / "model.safetensors.index.json").read_text())
    except (OSError, ValueError, TypeError):
        return False
    tc = cfg.get("text_config") or cfg
    if int(tc.get("mtp_num_hidden_layers", 0) or 0) <= 0:
        return False
    wm = idx.get("weight_map", idx)
    prefixes = ("mtp.", "language_model.mtp.", "model.mtp.")
    return isinstance(wm, dict) and any(k.startswith(prefixes) for k in wm)


def default_drafter(model) -> str:
    """Same rule as scripts/research/tfbench.py default_drafter (a parity test keeps them equal):
    the 27B DFlash2 drafter only for a target of its hidden size; any other target: "mtp"."""
    if model is None:
        return DRAFTER_27B
    want = _hidden_size(model)
    if want is not None and want == _hidden_size(DRAFTER_27B):
        return DRAFTER_27B
    return "mtp" if has_mtp_head(model) else "off"


def tfbench_script(tree: Path) -> Path:
    """The tfbench of one arm: the file at that arm's commit (its bench_engines and
    gpuq_contention siblings come with it), never the main checkout's working copy."""
    p = tree / "scripts/research/tfbench.py"
    if not p.is_file():
        raise InfraError(f"arm tree has no scripts/research/tfbench.py: {tree}")
    return p


MEMORY_AB = REPO / "scripts/research/memory_ab.py"
PAIRED = REPO / "scripts/research/accuracy/paired_eval.py"
PROMPTS = Path("/Volumes/P5Plus/yunshu-build/tfnew/prompts")
PORT_LAST = "18996"  # servers of this tool stay inside 18990-18996


@dataclass
class StageResult:
    name: str
    passed: bool
    reasons: list = field(default_factory=list)
    numbers: dict = field(default_factory=dict)
    jobs: list = field(default_factory=list)
    # not passed, and not a failure of the change: the evidence is untrusted
    inconclusive: bool = False

    def to_json(self) -> dict:
        status = (
            "PASS" if self.passed else ("INCONCLUSIVE" if self.inconclusive else "FAIL")
        )
        return {
            "name": self.name,
            "status": status,
            "reasons": self.reasons,
            "numbers": self.numbers,
            "jobs": self.jobs,
        }


@dataclass
class Ctx:
    run: RunDir
    exe: Executor
    base: Arm
    cand: Arm
    env: dict  # both arms
    cand_env: dict  # candidate only
    base_env: dict
    model: str
    model_name: str
    suite: dict
    mem_gb: float
    engaged: list = field(default_factory=list)
    observe: bool = False  # --observe: timing stages run observe mode too
    py: str = VENV_PY
    log: object = print

    def arm_env(self, arm: str, extra: dict | None = None) -> dict:
        e = dict(self.env)
        e.update(self.cand_env if arm == "cand" else self.base_env)
        e.update(extra or {})
        return e

    def tree(self, arm: str) -> Arm:
        return self.cand if arm == "cand" else self.base

    @property
    def big(self) -> bool:
        return self.mem_gb >= 40


# Stages that judge correctness, not speed: the engine runs in observe mode (YUNSHU_OBSERVE=1:
# debug routes, telemetry, serve/audit logs, token ids, capture file), so what the lead watches is
# always inspectable. Timing stages keep it off (telemetry costs ~1.8% follow-up TTFT) unless --observe.
OBSERVE_STAGES = frozenset({"smoke", "identity", "apc", "toolparse", "client_compat"})


def observe_for(ctx: Ctx, stage: str) -> bool:
    return ctx.observe or stage in OBSERVE_STAGES


def with_observe(ctx: Ctx, stage: str, env: dict) -> dict:
    """``env`` plus YUNSHU_OBSERVE for this stage; an explicit value wins. Always explicit ("0" for
    timing stages) so the bench harness default cannot turn it on behind a speed number."""
    if "YUNSHU_OBSERVE" in env:
        return env
    return dict(env, YUNSHU_OBSERVE="1" if observe_for(ctx, stage) else "0")


def _env_flags(env: dict) -> list:
    out = []
    for k, v in sorted(env.items()):
        out += ["--env", f"{k}={v}"]
    return out


def _tfbench_argv(
    ctx: Ctx, arm: str, stage: str, key: str, extra: list, env: dict | None = None
) -> list:
    tfb_out = ctx.run.path / "tfb" / f"{stage}.{key}"
    return [
        "env",
        f"TFB_YUNSHU_SRC={ctx.tree(arm).path / 'python'}",
        f"TFB_OUT={tfb_out}",
        f"TFB_PORT_LAST={PORT_LAST}",
        ctx.py,
        str(tfbench_script(ctx.tree(arm).path)),
        "--engine",
        "yunshu",
        "--model",
        ctx.model,
        "--out",
        "{out}",
        f"--tag=-{stage}-{key}",
        *_env_flags(with_observe(ctx, stage, ctx.arm_env(arm) if env is None else env)),
        *extra,
    ]


def _tfb_log(ctx: Ctx, stage: str, key: str, rep: int = 0) -> Path:
    out = ctx.run.path / "tfb" / f"{stage}.{key}" / "out"
    exact = out / f"server-yunshu-decode-{rep}-{stage}-{key}.log"
    if exact.exists():
        return exact
    # tfbench names a server log after the gpuq job label too (per-job HOME, 2026-11-08):
    # server-yunshu-decode-0-probe-base-<job label>.log; take the newest such log
    found = sorted(
        out.glob(f"server-yunshu-decode-{rep}-{stage}-{key}-*.log"),
        key=lambda p: p.stat().st_mtime,
    )
    return found[-1] if found else exact


def _units(ctx: Ctx) -> list:
    """Server cells of the decode-style stages: [(tag, ctxs, kinds)]. A long suite splits per
    (ctx, kind) so every job stays under the 20 minute queue limit."""
    cfg = ctx.suite
    if not cfg.get("split_cells"):
        return [("", list(cfg["ctx"]), list(cfg["kinds"]))]
    return [(f"c{c}{k}", [c], [k]) for c in cfg["ctx"] for k in cfg["kinds"]]


def _dec_args(ctx: Ctx, stage_logprobs: bool = False) -> list:
    out = ["--decode-tokens", str(int(ctx.suite.get("decode_tokens", 256)))]
    if stage_logprobs:
        out.append("--logprobs")
        out.append(
            "--allow-eos"
        )  # identity: a model-ended reply counts; arms must end at the same token
    if ctx.suite.get("long_ask"):
        out.append("--long-ask")
    if ctx.suite.get("turn2_tokens"):
        out += ["--turn2-tokens", str(int(ctx.suite["turn2_tokens"]))]
    if ctx.suite.get("think_s"):
        out += ["--think-s", str(float(ctx.suite["think_s"]))]
    return out


def _unit_args(ctxs: list, rep: int = 0) -> list:
    return ["--part", "decode", "--rep", str(rep)] + [
        x for c in ctxs for x in ("--only-ctx", str(c))
    ]


TFBENCH_DEFAULT_KINDS = ["prose", "code"]  # what tfbench runs without --only-kind


def _kind_args(kinds: list, all_kinds: list) -> list:
    """--only-kind flags, omitted only when they would name exactly tfbench's own default.

    Before 2026-11-09 the flags were dropped whenever ``kinds`` was the suite's full list, so
    the zh suite (all kinds = zhcn, zhtw) ran tfbench's default prose/code and every Chinese
    cell came back 'missing'."""
    del all_kinds
    if list(kinds) == TFBENCH_DEFAULT_KINDS:
        return []
    return [x for k in kinds for x in ("--only-kind", k)]


def _decode_est_min(
    ctx: Ctx, ctxs: list, kinds: int, n_dec: int = 256, n_t2: int = 0
) -> float:
    if ctx.suite.get("cell_timeout_min") is not None:
        return float(ctx.suite["cell_timeout_min"])
    start = 2.5 if ctx.big else 0.7
    secs = 0.0
    for c in ctxs:
        per = (3 + c / 1000 * (1.4 if ctx.big else 0.15)) * 3  # cold, warm, follow-up
        secs += per * kinds
        secs += kinds * (2 * n_dec + (n_t2 or n_dec)) / (15.0 if ctx.big else 60.0)
    return min(20.0, max(5.0, (start * 60 + secs) * 1.6 / 60))


def _check_prompts(ctxs: list, kinds: list) -> None:
    missing = [
        f"{k}-{c}"
        for c in ctxs
        for k in kinds
        if not (PROMPTS / f"{k}-{c}.txt").exists()
    ]
    if missing:
        raise InfraError(f"tfbench prompt files missing in {PROMPTS}: {missing}")


def _finish(ctx: Ctx, res: StageResult) -> StageResult:
    res.jobs = [j for j in ctx.exe.jobs if j[0] == res.name]
    ctx.run.append(res.name, {"ev": "stage_complete", **res.to_json()})
    return res


def _failed_cells(results: dict) -> list:
    return [f"{k}: {r.reason}" for k, r in results.items() if not r.ok]


def _split_failures(results: dict) -> tuple[list, list]:
    """(failures of the change, timing rejections): a contended or paused measurement that stayed
    rejected after its retries says nothing about the change (INCONCLUSIVE, not FAIL)."""
    hard = [
        f"{k}: {r.reason}"
        for k, r in results.items()
        if not r.ok and not timing_rejected(r)
    ]
    timing = [f"{k}: {r.reason}" for k, r in results.items() if timing_rejected(r)]
    return hard, timing


# pytest for the related tests: no -x (every failure is collected), short summary of failures
def _preflight_base_cmd(py: str) -> list:
    return [
        "nice",
        "-n",
        "15",
        py,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-rfE",
    ]


def _failed_test_ids(lines: list) -> list:
    """Full ids of the FAILED / ERROR lines of a pytest short summary (order kept, no duplicates)."""
    ids: list = []
    for ln in lines:
        if ln.startswith(("FAILED ", "ERROR ")):
            tid = ln.split(" ", 1)[1].split(" - ")[0].strip()
            if tid and tid not in ids:
                ids.append(tid)
    return ids


_PREFLIGHT_CHILD = """import json, subprocess, sys
from pathlib import Path
spec = json.loads(Path(sys.argv[1]).read_text())
import os
env = dict(os.environ, **spec["env"])
env.pop("YV_PREFLIGHT_GPUQ", None)  # verifier unit tests must not nest queue admission
r = subprocess.run(spec["cmd"], env=env, capture_output=True, text=True)
Path(sys.argv[-1]).write_text(json.dumps(dict(complete=True, rc=r.returncode,
    stdout=r.stdout, stderr=r.stderr)))
sys.exit(0 if r.returncode in (0, 5) else r.returncode)
"""


def _run_preflight_tests(ctx, cmd, env, key):
    if os.environ.get("YV_PREFLIGHT_GPUQ") != "1":
        return subprocess.run(
            cmd,
            cwd=str(ctx.cand.path),
            env=env,
            capture_output=True,
            text=True,
            timeout=30 * 60,
        )
    # Dependency-upgrade tests can execute Metal: keep them in the shared
    # queue while the controller remains free to submit later GPU stages.
    stamp = f"{key}-{time.time_ns()}"
    spec = ctx.run.path / f"preflight-{stamp}.command.json"
    out = ctx.run.path / f"preflight-{stamp}.result.json"
    delta = {k: v for k, v in env.items() if os.environ.get(k) != v}
    spec.write_text(json.dumps({"cmd": cmd, "env": delta}))
    jid = ctx.exe.gq.submit(
        label=f"{ctx.exe.label}-preflight-{stamp}",
        argv=[
            ctx.cand.python(ctx.py),
            "-c",
            _PREFLIGHT_CHILD,
            str(spec),
            "--out",
            str(out),
        ],
        timeout_min=10,
        priority=ctx.exe.priority,
        mem_gb=24,
        out=out,
        expect_complete=True,
        cwd=ctx.cand.path,
    )
    ctx.exe.jobs.append(("preflight", key, jid))
    job = ctx.exe.gq.wait(jid)
    if not out.exists():
        raise InfraError(f"preflight {jid} ended without test evidence")
    data = json.loads(out.read_text())
    if data.get("complete") is not True or job.rc not in (0, 1, 2, 3, 4, 5):
        raise InfraError(f"preflight {jid} has incomplete test evidence")
    rc = int(data["rc"])
    if job.rc != 0 and rc in (0, 5):
        rc = int(job.rc)
    return subprocess.CompletedProcess(cmd, rc, data["stdout"], data["stderr"])


# ── a. preflight (optional gpuq for MLX dependency tests) ─────────────────────────────────────
def stage_preflight(ctx: Ctx) -> StageResult:
    name, reasons, numbers = "preflight", [], {}
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    for arm in (ctx.base, ctx.cand):
        e = dict(env, PYTHONPATH=str(arm.path / "python"))
        r = subprocess.run(
            [
                arm.python(ctx.py),
                "-c",
                "import yunshu_engine, yunshu_gateway, yunshu_kv; print('ok')",
            ],
            cwd=str(arm.path),
            env=e,
            capture_output=True,
            text=True,
        )
        ok = r.returncode == 0
        numbers[f"import_{arm.name}"] = ok
        ctx.run.append(
            name, {"ev": "import", "arm": arm.name, "ok": ok, "err": r.stderr[-400:]}
        )
        if not ok:
            reasons.append(
                f"{arm.name} tree does not import: {r.stderr.strip().splitlines()[-1:]}"
            )
    changed = changed_files(ctx.base, ctx.cand)
    tests = related_tests(changed, ctx.cand.path)
    numbers.update(changed_files=len(changed), related_tests=len(tests))
    ctx.run.append(name, {"ev": "mapping", "changed": changed, "tests": tests})
    if not reasons and tests:
        test_py = ctx.cand.python(ctx.py)
        numbers["pytest_python"] = test_py
        base_cmd = _preflight_base_cmd(test_py)
        run_env = dict(env, PYTHONPATH=str(ctx.cand.path / "python"))
        workers = int(os.environ.get("YV_PREFLIGHT_WORKERS", "6"))
        has_xdist = workers > 1 and (
            subprocess.run(
                [test_py, "-c", "import xdist"],
                cwd=str(ctx.cand.path),
                env=run_env,
                capture_output=True,
            ).returncode
            == 0
        )
        if has_xdist:
            # as ci-local: one test file per worker, then the tests marked serial on their own
            # (was single-process: ~8 min for ~1000 files, ~1 min this way)
            runs = [
                base_cmd
                + [
                    "-n",
                    str(workers),
                    "--dist",
                    "loadfile",
                    "-m",
                    # the fullcmp e2e chains (11-30 min each) are the harness's own preflight, not a
                    # per-change gate (docs/guides/FULLCOMPARE.md section 7), as in ci-local
                    "not serial and not fullcmp_e2e",
                    *tests,
                ],
                base_cmd + ["-m", "serial and not fullcmp_e2e", *tests],
            ]
        else:
            runs = [base_cmd + tests]
        out, rc = "", 0
        for i, cmd in enumerate(runs):
            r = _run_preflight_tests(ctx, cmd, run_env, f"tests-{i}")
            out += r.stdout + r.stderr
            # 5 = nothing collected (no serial-marked test among the related ones)
            if r.returncode not in (0, 5) and rc == 0:
                rc = r.returncode
        lines = out.strip().splitlines()
        failed = _failed_test_ids(lines)
        flaky, still = [], failed
        if rc != 0 and failed:
            # every failure is named in full; each failed test gets one isolated rerun
            rerun = _run_preflight_tests(
                ctx, [*_preflight_base_cmd(test_py), "-rA", *failed], run_env, "rerun"
            )
            passed = {
                ln.split(" ", 1)[1].strip()
                for ln in (rerun.stdout + rerun.stderr).splitlines()
                if ln.startswith("PASSED ")
            }
            # an id the rerun did not report as passed (crash, skip, missing) still fails
            flaky = [t for t in failed if t in passed]
            still = [t for t in failed if t not in passed]
            ctx.run.append(
                name,
                {
                    "ev": "pytest_rerun",
                    "rc": rerun.returncode,
                    "flaky": flaky,
                    "still": still,
                },
            )
        tail = "\n".join(lines[-8:])
        ctx.run.append(
            name,
            {
                "ev": "pytest",
                "rc": rc,
                "failed": failed,
                "flaky": flaky,
                "tail": tail,
                "tests": tests,
            },
        )
        numbers["pytest_rc"] = rc
        if flaky:
            numbers["flaky"] = flaky
        if rc != 0 and not failed:
            # nonzero exit with no failed test id to name (crash, internal error): fail closed
            reasons.append(f"related unit tests failed (rc {rc}): {tail[-600:]}")
        elif still:
            reasons.append(
                f"related unit tests failed (rc {rc}, {len(still)} still failing after isolated rerun): "
                + "; ".join(f"FAILED {t}" for t in still)
            )
    try:
        allow = load_preflight_allowlist(ctx.cand.path)
    except ValueError as e:
        allow = {}
        reasons.append(str(e))
    unmapped = unmapped_python_files(changed, ctx.cand.path, allow)
    numbers["unmapped_python"] = unmapped
    if unmapped:
        reasons.append(
            "changed python modules with no related unit test (add one, or allowlist with a "
            f"reason in {PREFLIGHT_ALLOWLIST}): " + ", ".join(unmapped)
        )
    elif not tests and any(f.endswith(".py") for f in changed):
        numbers["note"] = "no related unit tests found for the changed python files"
    return _finish(ctx, StageResult(name, not reasons, reasons, numbers))


# ── b. smoke ─────────────────────────────────────────────────────────────
def engaged_checks(specs: list, rows: list, log_text: str) -> list:
    """Evaluate --engaged specs on the candidate's evidence; returns failure reasons.
    log:REGEX (server log), field:KEY=REGEX (x_yunshu response field), spec:MODE (engaged spec mode)."""
    bad = []
    sess = analyze.session_info(rows)
    for s in specs:
        kind, _, arg = s.partition(":")
        if kind == "log":
            if not re.search(arg, log_text):
                bad.append(f"candidate path not engaged: log has no match for /{arg}/")
        elif kind == "field":
            k, _, rx = arg.partition("=")
            vals = [
                str((r.get("xy") or {}).get(k))
                for r in rows
                if r.get("part") == "decode"
            ]
            if not any(re.search(rx, v) for v in vals):
                bad.append(
                    f"candidate path not engaged: x_yunshu.{k} never matched /{rx}/ (saw {sorted(set(vals))[:4]})"
                )
        elif kind == "spec":
            if sess.get("engaged_spec_mode") != arg:
                bad.append(
                    f"candidate spec mode {sess.get('engaged_spec_mode')!r} != {arg!r}"
                )
        else:
            bad.append(f"unknown --engaged kind {s!r} (use log:, field:, spec:)")
    return bad


def _smoke_valid(path: Path):
    rows = read_jsonl(path)
    dec = [r for r in rows if r.get("part") == "decode"]
    if not any(r.get("complete") is True for r in rows):
        return False, "no complete record"
    if not dec:
        return False, "no decode records"
    if any(
        not (r.get("ct") or 0) > 0 or not (r.get("text") or "").strip() for r in dec
    ):
        return False, "a smoke request returned no tokens"
    return True, ""


def client_routes_valid(path: Path):
    import json

    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return False, f"missing/invalid route evidence: {exc}"
    required = {
        "agent-custom-tools",
        "agent-shell-search",
        "agent-documents-citations",
        "agent-anthropic-client-tools",
        "agent-continuous-usage",
        "agent-template-props",
        "agent-http-video",
    }
    rows = data.get("checks", {})
    seen = {key.split("@")[0] for key in rows}
    if (
        data.get("complete") is not True
        or data.get("pass") is not True
        or required - seen
    ):
        return False, str(
            data.get("failures") or sorted(required - seen) or "incomplete routes"
        )
    if any(row.get("status") not in ("pass", "skip") for row in rows.values()):
        return False, "a route check failed"
    return True, ""


def stage_client_compat(ctx: Ctx) -> StageResult:
    import json

    stage = "client_compat"
    device = ctx.suite.get("client_compat_device", "m3")
    jobs, numbers, reasons = (
        [],
        {"device": device, "candidate_commit": ctx.cand.key},
        [],
    )
    tree_sha = subprocess.check_output(
        ["git", "-C", str(ctx.cand.path), "rev-parse", "HEAD^{tree}"], text=True
    ).strip()
    numbers["tree_sha"] = tree_sha
    # One successful pilot before the second model; both use the commit-pinned tree.
    for model in ("Qwen3.5-0.8B-MLX-bf16", "Qwen2.5-3B-Instruct-4bit"):
        cell = Cell(
            stage,
            model,
            [
                ctx.py,
                str(ctx.cand.path / "scripts/research/client_compat_routes.py"),
                "--model",
                str(Path("/Volumes/P5Plus/models") / model),
                "--tree-sha",
                tree_sha,
                "--device",
                device,
                "--out",
                "{out}",
            ],
            mem_gb=8,
            timeout_min=35,
            stall_min=10,
            validate=client_routes_valid,
            device=device,
            cwd=ctx.cand.path,
        )
        result = ctx.exe.run_cells([cell])[cell.key]
        jobs.append(result.job)
        if result.evidence and result.evidence.exists():
            data = json.loads(result.evidence.read_text())
            numbers[model] = {
                "checks": data.get("checks"),
                "tree_sha": data.get("tree_sha"),
                "device": data.get("device"),
            }
            if data.get("tree_sha") != tree_sha or data.get("device") != device:
                reasons.append(f"{model}: wrong source tree/device")
        if not result.ok:
            reasons.append(f"{model}: {result.reason}")
        if reasons:
            break
    return _finish(ctx, StageResult(stage, not reasons, reasons, numbers, jobs))


# ── b0. probe ────────────────────────────────────────────────────────────
def _probe_ctxs(ctx: Ctx) -> list:
    cfg = ctx.suite
    return (
        list(cfg["ctx"])
        if cfg.get("name") == "probe"
        else list(cfg.get("probe_ctx", [1024]))
    )


def _probe_key(ctx: Ctx, ctxs: list, kinds: list) -> str:
    """Base counters are deterministic: cache per (base sha, env, model, checkpoint, cells, runtime)."""
    return _sha(
        "probe",
        "ttft-stages-1",  # the cached summary carries the per-request stage records
        ctx.base.key,
        ctx.arm_env("base"),
        ctx.model,
        checkpoint_identity(ctx.model),
        ctxs,
        kinds,
        _prompt_hashes(ctxs, kinds),
        _runtime_key(ctx, "base"),
        _dec_args(ctx),
        _harness_hash(ctx.base.path),
    )


def round_profile_evidence(text: str, mode: str) -> dict:
    """Fail closed: synchronized stage sums and normal timeline gaps are distinct evidence."""
    if mode == "stages":
        records = [
            json.loads(line.split("YUNSHU_LAYER2 ", 1)[1])
            for line in text.splitlines()
            if "YUNSHU_LAYER2 " in line
        ]
        records = [r for r in records if r.get("rounds", 0) >= 10]
        if not records or any(not r.get("dispatches_per_round") for r in records):
            raise ValueError("missing stage dispatch census")
        return {"synchronized_stage_records": records}
    import ast

    idle, host = [], []
    for line in text.splitlines():
        for marker, dest in (
            ("GPU idle by host segment (ms/round, gaps > 20 us): ", idle),
            ("Host time by segment (ms/round): ", host),
        ):
            if marker in line:
                dest.append(ast.literal_eval(line.split(marker, 1)[1]))
    if (
        not idle
        or not host
        or not any(k.startswith(("dflash.", "mtp.", "plain.")) for r in idle for k in r)
    ):
        raise ValueError("missing normal timeline host-gap evidence")
    return {"idle_ms_per_round": idle, "host_ms_per_round": host}


def _m3_prompts(argv: list, device: str) -> list:
    """The laptop cannot see BUILD (an output-only dir there): tfbench's prompts travel as a job input."""
    if device != "m3":
        return argv
    prompts = os.environ.get("TFB_WORK", "/Volumes/P5Plus/yunshu-build/tfnew")
    return [argv[0], f"TFB_WORK={prompts}", *argv[1:]]


def stage_round_profile(ctx: Ctx) -> StageResult:
    """Candidate-only diagnostics; PASS means complete evidence, never a speed or identity win."""
    cells = []
    keys = []
    device = ctx.suite.get("device", "")  # "m3": the laptop lane (yv ab --device m3)
    for size in ctx.suite["ctx"]:
        for mode in ("gaps", "stages"):
            key = f"cand-c{size}-{mode}"
            keys.append((key, mode))
            env = dict(
                ctx.arm_env("cand"),
                DYLD_INSERT_LIBRARIES="/Volumes/P5Plus/yunshu-build/metalrt/libmetalrt_trace2.dylib",
                YUNSHU_DEBUG_TREE_PROFILE="1" if mode == "stages" else "0",
            )
            cells.append(
                Cell(
                    "round_profile",
                    key,
                    _m3_prompts(
                        _tfbench_argv(
                            ctx,
                            "cand",
                            "round_profile",
                            key,
                            _unit_args([size])
                            + _dec_args(ctx)
                            + _kind_args(ctx.suite["kinds"], TFBENCH_DEFAULT_KINDS),
                            env,
                        ),
                        device,
                    ),
                    mem_gb=ctx.mem_gb,
                    timeout_min=30 if device == "m3" else 15,
                    stall_min=6,
                    quiet=device
                    in ("", "m5"),  # gpuq admits --quiet on the M5 lane only
                    device=device,
                )
            )
    results = ctx.exe.run_cells(cells)
    reasons = _failed_cells(results)
    numbers = {"diagnostic_only": True, "candidate_only": True}
    for key, mode in keys:
        if reasons:
            break
        try:
            numbers[key] = round_profile_evidence(
                _tfb_log(ctx, "round_profile", key).read_text(), mode
            )
        except (ValueError, OSError, SyntaxError) as exc:
            reasons.append(f"{key}: {exc}")
    return _finish(ctx, StageResult("round_profile", not reasons, reasons, numbers))


def stage_probe(ctx: Ctx) -> StageResult:
    """One server per arm, short greedy cold decode; compare engine round counters (docs/guides/VERIFY.md)."""
    cfg = ctx.suite
    ctxs, kinds = _probe_ctxs(ctx), ["code", "prose"]
    _check_prompts(ctxs, kinds)
    key = _probe_key(ctx, ctxs, kinds)
    cached = (
        None if cfg.get("fresh_probe") else probe_mod.cache_load(ctx.exe.cache_dir, key)
    )
    arms = ["cand"] if cached else ["base", "cand"]
    cells = [
        Cell(
            "probe",
            arm,
            _tfbench_argv(ctx, arm, "probe", arm, _unit_args(ctxs) + _dec_args(ctx)),
            mem_gb=ctx.mem_gb,
            timeout_min=_decode_est_min(
                ctx, ctxs, len(kinds), int(cfg.get("decode_tokens", 256))
            ),
            stall_min=12 if ctx.big else 4,
            quiet=True,
        )
        for arm in arms
    ]
    res = ctx.exe.run_cells(cells)
    reasons = _failed_cells(res)
    if reasons:
        return _finish(ctx, StageResult("probe", False, reasons))
    summ = {}
    try:
        for arm in arms:
            lg = _tfb_log(ctx, "probe", arm)
            summ[arm] = probe_mod.summarize(
                lg.read_text(errors="replace") if lg.exists() else "",
                read_jsonl(res[arm].evidence),
            )
    except ValueError as e:  # no counter line: no evidence, no counter verdict
        if "speed" in cfg["stages"]:
            # an arm that prints no round counters (e.g. main's Flash-Next MTP lane) cannot be compared by
            # counters; the suite's own speed stage decides, so the probe hands over instead of failing
            reason = f"no counter evidence ({arm}): {e}; the speed stage decides"
            ctx.log(reason)
            return _finish(
                ctx, StageResult("probe", True, [], {"inconclusive": reason})
            )
        return _finish(
            ctx, StageResult("probe", False, [f"no counter evidence ({arm}): {e}"])
        )
    if cached:
        summ["base"] = cached
    else:
        probe_mod.cache_store(ctx.exe.cache_dir, key, summ["base"])
    if not (summ["base"].get("stage_lines") or summ["cand"].get("stage_lines")):
        # neither arm prints per-request stage lines (fn_ttft / turn stages): no TTFT attribution
        reason = (
            "no TTFT stage evidence (neither arm prints fn_ttft / turn stages lines)"
        )
        if "speed" in cfg["stages"]:
            ctx.log(reason + "; the speed stage decides")
            return _finish(
                ctx, StageResult("probe", True, [], {"inconclusive": reason})
            )
        return _finish(ctx, StageResult("probe", False, [reason]))
    tol = {k: float(cfg[f"probe_{k}"]) for k in probe_mod.TOL if f"probe_{k}" in cfg}
    cmp = probe_mod.compare(summ["base"], summ["cand"], tol)
    numbers = dict(cmp["numbers"], base_cached=bool(cached), moved=cmp["moved"])
    text = probe_mod.verdict_text(cmp)
    ctx.log(text)
    if cmp["ok"]:
        return _finish(ctx, StageResult("probe", True, [], numbers))
    reasons = list(cmp["moved"]) + ["run the speed stage"]
    if cfg.get("then_speed") and "speed" not in cfg["stages"]:
        ctx.suite = {
            **cfg,
            "reps": max(3, int(cfg.get("reps", 1))),
            "ctx": ctxs,
            "kinds": kinds,
        }
        sp = stage_speed(ctx)  # the speed verdict is final once the probe asked for it
        numbers["speed_passed"] = sp.passed
        reasons = [f"counters moved: {'; '.join(cmp['moved'])}"] + [
            f"speed: {r}" for r in sp.reasons
        ]
        return _finish(ctx, StageResult("probe", sp.passed, reasons, numbers))
    return _finish(ctx, StageResult("probe", False, reasons, numbers))


def stage_smoke(ctx: Ctx) -> StageResult:
    cells = []
    for arm in ("base", "cand"):
        cells.append(
            Cell(
                "smoke",
                arm,
                _tfbench_argv(
                    ctx,
                    arm,
                    "smoke",
                    arm,
                    ["--part", "decode", "--smoke", "--rep", "0"],
                ),
                mem_gb=ctx.mem_gb,
                # measured 10-16 s with a resident 27B load: honest short-lane declaration
                timeout_min=9 if ctx.big else 5,
                stall_min=6 if ctx.big else 2,
                validate=_smoke_valid,
                device="" if ctx.big else "any",
            )
        )
    res = ctx.exe.run_cells(cells)
    reasons = _failed_cells(res)
    numbers = {}
    if not reasons and ctx.engaged:
        rows = read_jsonl(res["cand"].evidence)
        lg = _tfb_log(ctx, "smoke", "cand")
        reasons += engaged_checks(
            ctx.engaged, rows, lg.read_text(errors="replace") if lg.exists() else ""
        )
        numbers["engaged"] = list(ctx.engaged)
        numbers["engaged_ok"] = not reasons
    for k, r in res.items():
        if r.ok and r.evidence:
            numbers[f"engaged_spec_mode_{k}"] = analyze.session_info(
                read_jsonl(r.evidence)
            ).get("engaged_spec_mode")
    return _finish(ctx, StageResult("smoke", not reasons, reasons, numbers))


# ── c. identity ──────────────────────────────────────────────────────────
def _drafter_path() -> str:
    from .gate import local_env

    return os.environ.get("YV_DRAFTER") or local_env().get("D", "")


def mode_env(mode: str) -> dict:
    """Server env that selects a speculative-decoding method for an identity cell."""
    if mode == "default":
        return {}
    if mode in ("mtp", "off"):
        return {"YUNSHU_VLM_DRAFT": mode}
    if mode == "dflash":
        d = _drafter_path()
        if not d:
            raise InfraError(
                "--spec-modes dflash needs the drafter path (D in local.env)"
            )
        return {"YUNSHU_VLM_DRAFT": d}
    raise InfraError(f"unknown spec mode {mode!r} (default, mtp, dflash)")


def identity_cell_key(arm: str, mode: str, tag: str = "") -> str:
    # arm: base | cand | candoff; one server covers every context unless the suite splits cells
    return f"{arm}.{mode}" + (f"@{tag}" if tag else "")


def _identity_cells(ctx: Ctx) -> list:
    cfg = ctx.suite
    modes = cfg.get("spec_modes") or ["default"]
    cells = []
    for mode in modes:
        menv = mode_env(mode)
        variants = [("base", "base", menv), ("cand", "cand", menv)]
        eff = ctx.arm_env("cand", menv).get("YUNSHU_VLM_DRAFT", "").lower()
        if (cfg["spec_off"] or cfg.get("spec_mode_change_ok")) and eff not in (
            "off",
            "none",
        ):
            variants.append(("candoff", "cand", dict(menv, YUNSHU_VLM_DRAFT="off")))
        for tag, ctxs, kinds in _units(ctx):
            for name, tree_arm, extra in variants:
                key = identity_cell_key(name, mode, tag)
                cells.append(
                    Cell(
                        "identity",
                        key,
                        _tfbench_argv(
                            ctx,
                            tree_arm,
                            "identity",
                            key,
                            _unit_args(ctxs)
                            + _kind_args(kinds, cfg["kinds"])
                            + _dec_args(ctx, stage_logprobs=True),
                            env=ctx.arm_env(tree_arm, extra),
                        ),
                        mem_gb=ctx.mem_gb,
                        timeout_min=cfg.get("cell_timeout_min")
                        or cfg.get("identity_timeout_min")
                        or _decode_est_min(
                            ctx,
                            ctxs,
                            len(kinds),
                            int(cfg.get("decode_tokens", 256)),
                            int(cfg.get("turn2_tokens", 0)),
                        ),
                        stall_min=12 if ctx.big else 4,
                        share_key=_share_key(ctx, tree_arm, extra, ctxs, tag)
                        if name == "base"
                        else "",
                    )
                )
    return cells


def _harness_hash(tree: Path) -> str:
    """Hash of the tfbench that the arm at ``tree`` runs (shares and verdicts key on it)."""
    return _file_hash(tfbench_script(tree))


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def _prompt_hashes(ctxs, kinds) -> list:
    """Content hashes of the tfbench prompt files a cell reads (not their locations)."""
    return [
        _file_hash(PROMPTS / f"{k}-{c}.txt")
        for c in sorted(ctxs)
        for k in sorted(kinds)
    ]


def _runtime_key(ctx: Ctx, arm: str) -> str:
    """Marked arms carry their wheel receipts; an unmarked arm runs ctx.py, so key its packages."""
    from .core import runtime_identity

    return ctx.tree(arm).runtime_fingerprint or runtime_identity(ctx.py)


def _share_key(ctx: Ctx, arm: str, extra: dict, c, tag: str = "") -> str:
    """Greedy digests of the base arm are deterministic: reuse them across runs. The key holds
    everything that could change them (code, env, model, harness, device) and no run path."""
    from .core import sha as _sha

    return _sha(
        "identity",
        ctx.tree(arm).key,
        ctx.arm_env(arm, extra),
        ctx.model,
        checkpoint_identity(ctx.model),
        c,
        ctx.suite["kinds"],
        _prompt_hashes(c, ctx.suite["kinds"]),
        _runtime_key(ctx, arm),
        tag,
        _dec_args(ctx, stage_logprobs=True),
        _harness_hash(ctx.tree(arm).path),
        os.environ.get("GPUQ_DEVICE", "m5"),
        n=24,
    )


def _rows_for(res: dict, arm: str, mode: str) -> list:
    out = []
    for k, r in sorted(res.items()):
        if (
            (k == f"{arm}.{mode}" or k.startswith(f"{arm}.{mode}@"))
            and r.ok
            and r.evidence
        ):
            out += read_jsonl(r.evidence)
    return out


def _spec_depth_valid(rows: list, mode: str) -> tuple[bool, str]:
    specs = [(row.get("xy") or {}).get("speculative") for row in rows]
    specs = [spec for spec in specs if isinstance(spec, dict) and spec.get("drafted")]
    if not specs:
        return False, "no speculative draft telemetry recorded"
    for spec in specs:
        # "default" is the suite's name for whatever the server engages (dflash, mtp, ...).
        if (mode != "default" and spec.get("mode") != mode) or not spec.get("rounds"):
            return False, "speculative mode or rounds missing"
        depths = spec.get("per_depth") or []
        if not depths or any(not isinstance(row, dict) for row in depths):
            return False, "per-depth counters missing"
        if any(
            row.get("position") != pos
            or not isinstance(row.get("drafted"), int)
            or not isinstance(row.get("accepted"), int)
            or not 0 <= row["accepted"] <= row["drafted"]
            for pos, row in enumerate(depths)
        ):
            return False, "invalid per-depth counter"
        if sum(row["drafted"] for row in depths) != spec["drafted"] or sum(
            row["accepted"] for row in depths
        ) != spec.get("accepted"):
            return False, "per-depth counters do not sum to request totals"
    return True, ""


def expected_spec_mode(suite: dict, env: dict) -> str | None:
    """The speculative mode an arm must engage: an explicit YUNSHU_VLM_DRAFT (mtp / off / a drafter path =
    dflash), else the suite's ``expect_spec_mode`` or $YV_EXPECT_SPEC; None when nothing is expected."""
    draft = (env.get("YUNSHU_VLM_DRAFT") or "").strip().lower()
    if draft in ("mtp", "off"):
        return draft
    if draft == "none":
        return "off"
    if draft:
        return "dflash"
    return suite.get("expect_spec_mode") or os.environ.get("YV_EXPECT_SPEC") or None


def _engaged_modes(base, cand, cell):
    """(modes, reasons): the engaged speculative mode of base and cand; a missing or ambiguous mode fails."""
    modes = []
    for arm, rows in (("base", base), ("cand", cand)):
        sessions = [r for r in rows if r.get("part") == "session"]
        values = {r.get("engaged_spec_mode") for r in sessions}
        if not sessions or len(values) != 1 or not all(values):
            return None, [f"{cell}: missing or ambiguous {arm} engaged spec mode"]
        modes.append(next(iter(values)))
    return modes, []


def spec_mode_note(base, cand):
    """The verdict line for an expected spec mode change (None when the modes cannot be read)."""
    modes, _ = _engaged_modes(base, cand, "")
    if modes is None:
        return None
    return f"spec mode: base={modes[0]} cand={modes[1]} (expected)"


def spec_mode_failures(base, cand, cfg, cell, expect=None):
    """A paired cell must prove both engines engaged the same speculative path, and the path the run expects
    (``expect``: {"base": mode, "cand": mode}; a plain-mode fallback in both arms must not pass). With
    cfg ``spec_mode_change_ok`` (yv ab --spec-mode-change-ok) a difference is expected, and equal modes fail."""
    modes, reasons = _engaged_modes(base, cand, cell)
    if reasons:
        return reasons
    want = expect or {}
    for arm, got in zip(("base", "cand"), modes, strict=True):
        if want.get(arm) and got != want[arm]:
            return [f"{cell}: {arm} engaged spec mode {got!r}, expected {want[arm]!r}"]
    if cfg.get("spec_mode_change_ok"):
        if modes[0] == modes[1]:
            return [
                f"{cell}: --spec-mode-change-ok given but base and cand both engaged {modes[0]!r}; no spec mode change to excuse"
            ]
        return []
    if modes[0] != modes[1]:
        return [f"{cell}: engaged spec mode mismatch base={modes[0]} cand={modes[1]}"]
    return []


def stage_identity(ctx: Ctx) -> StageResult:
    _check_prompts(ctx.suite["ctx"], ctx.suite["kinds"])
    res = ctx.exe.run_cells(_identity_cells(ctx))
    reasons = _failed_cells(res)
    numbers: dict = {}
    mode_change = bool(ctx.suite.get("spec_mode_change_ok"))
    if not reasons:
        for mode in ctx.suite.get("spec_modes") or ["default"]:
            tag = "" if mode == "default" else f"[{mode}] "
            base, cand = _rows_for(res, "base", mode), _rows_for(res, "cand", mode)
            if ctx.suite.get("require_spec_depth"):
                depth_ok, why = _spec_depth_valid(cand, mode)
                numbers[f"{tag}per_depth".strip()] = depth_ok
                if not depth_ok:
                    reasons.append(f"{tag}{why}")
            reasons += spec_mode_failures(
                base,
                cand,
                ctx.suite,
                f"identity {mode}",
                {
                    arm: expected_spec_mode(ctx.suite, ctx.arm_env(arm, mode_env(mode)))
                    for arm in ("base", "cand")
                },
            )
            planned = analyze.planned_identity(ctx.suite["ctx"], ctx.suite["kinds"])
            if mode_change:
                numbers[f"{tag}spec_mode".strip()] = spec_mode_note(base, cand)
            else:
                cmp_ = analyze.compare_identity(
                    base,
                    cand,
                    "base",
                    "cand",
                    planned=planned,
                    input_change_ok=bool(ctx.suite.get("input_change_ok")),
                    followup_drift_ok=bool(ctx.suite.get("followup_drift_ok")),
                    arith_change_ok=bool(ctx.suite.get("arith_change_ok")),
                )
                if cmp_.get("arith_changed"):
                    numbers[f"{tag}arith_changed".strip()] = {
                        "cells": cmp_["arith_changed"],
                        "note": "arith_change_ok: digests differ, excused only if kld and kld_decode pass",
                    }
                if ctx.suite.get("followup_drift_ok"):
                    # printed in the verdict so the allowance is never silent
                    numbers[f"{tag}followup_allowance".strip()] = (
                        "followup_drift_ok: turn2 digest differences with equal token counts are "
                        f"excused (cells excused: {len(cmp_['followup_drift'])})"
                    )
                if cmp_.get("followup_drift"):
                    numbers[f"{tag}followup_drift".strip()] = cmp_["followup_drift"]
                if cmp_["input_changed"]:
                    numbers[f"{tag}input_changed".strip()] = cmp_["input_changed"]
                numbers[f"{tag}base_vs_cand".strip()] = {
                    "compared": cmp_["compared"],
                    "mismatches": len(cmp_["mismatches"]),
                }
                numbers[f"{tag}cross_version_drift".strip()] = {
                    "cells": len(cmp_["drift"]),
                    "max_abs_dlp": max(
                        [d["max_abs_dlp"] for d in cmp_["drift"]] or [0.0]
                    ),
                    "note": "tokens equal, logprobs differ (information; see the accuracy-gate decision)",
                }
                if not cmp_["ok"]:
                    reasons.append(f"{tag}base != cand: {cmp_['mismatches'][:3]}")
            offrows = _rows_for(res, "candoff", mode)
            if mode_change and not offrows:
                reasons.append(
                    f"{tag}spec mode change needs a cand spec-on arm and a cand spec-off arm (none)"
                )
            if offrows:
                if analyze.session_info(offrows).get("engaged_spec_mode") != "off":
                    reasons.append(
                        f"{tag}spec-off arm engaged {analyze.session_info(offrows).get('engaged_spec_mode')!r}, expected 'off'"
                    )
                c2 = analyze.compare_identity(
                    offrows,
                    cand,
                    "spec_off",
                    "cand",
                    planned=planned,
                    strict_logprobs=True,
                )
                numbers[f"{tag}spec_on_vs_off".strip()] = {
                    "compared": c2["compared"],
                    "mismatches": len(c2["mismatches"]),
                    "max_abs_dlp": c2["max_abs_dlp"],
                }
                if not c2["ok"]:
                    reasons.append(f"{tag}spec on != spec off: {c2['mismatches'][:3]}")
            numbers[f"{tag}engaged_spec_mode".strip()] = {
                "base": analyze.session_info(base).get("engaged_spec_mode"),
                "cand": analyze.session_info(cand).get("engaged_spec_mode"),
            }
    return _finish(ctx, StageResult("identity", not reasons, reasons, numbers))


# ── d. apc (analysis of the candidate's cold/warm pairs from the identity cells) ──
def stage_apc(ctx: Ctx) -> StageResult:
    per_mode = {}
    for mode in ctx.suite.get("spec_modes") or ["default"]:
        rows = []
        for tag, _c, _k in _units(ctx):
            rows += read_jsonl(
                ctx.run.cell_path("identity", identity_cell_key("cand", mode, tag))
            )
        per_mode[mode] = rows
    if not any(per_mode.values()):
        # identity ran and failed (its cell evidence is partial) or never ran: say which
        ident = [r for r in ctx.run.rows("identity") if r.get("ev") == "stage_complete"]
        if ident and ident[-1].get("status") != "PASS":
            why = "; ".join(map(str, ident[-1].get("reasons") or []))[:600]
            reason = f"identity stage failed, apc not evaluated: {why}"
        else:
            reason = "no candidate identity evidence (identity stage not run)"
        return _finish(ctx, StageResult("apc", False, [reason]))
    reasons, compared, hits = [], 0, []
    for mode, rows in per_mode.items():
        if not rows:
            reasons.append(f"{mode}: no candidate identity evidence")
            continue
        a = analyze.check_apc(rows, require_hit=ctx.suite.get("apc_require_hit", True))
        reasons += [f"{mode} {m['cell']}: {m['why']}" for m in a["mismatches"]]
        compared += a["compared"]
        hits += [{"mode": mode, **h} for h in a["hits"]]
    return _finish(
        ctx,
        StageResult(
            "apc",
            not reasons and compared > 0,
            reasons,
            {"compared": compared, "hits": hits},
        ),
    )


# ── e. quality ───────────────────────────────────────────────────────────
def _quality_arm_file(ctx: Ctx, arm: str) -> Path:
    return ctx.run.path / "quality" / "mmlu_pro" / f"{arm}.jsonl"


def _quality_counts(ctx: Ctx, n: int) -> dict:
    out = {}
    for arm in ("base", "cand"):
        ids = {
            r["id"]
            for r in read_jsonl(_quality_arm_file(ctx, arm))
            if r.get("kind") == "q"
            and not r.get("error")
            and r.get("correct") is not None
        }
        out[arm] = len(ids)
    return out


def _quality_cache(ctx: Ctx, n: int) -> Path:
    key = _sha(
        "quality",
        ctx.base.key,
        ctx.arm_env("base"),
        ctx.model,
        n,
        ctx.suite.get("quality_max_tokens", 2048),
        hashlib.sha256(PAIRED.read_bytes()).hexdigest() if PAIRED.exists() else "",
        n=24,
    )
    return ctx.exe.cache_dir / f"quality-{key}.jsonl"


_MISSING_DEPS = r"""
import re, sys, tomllib
from importlib import metadata
deps = tomllib.load(open(sys.argv[1], "rb"))["project"]["dependencies"]
names = [re.split(r"[ <>=!~;\[]", d.strip(), maxsplit=1)[0] for d in deps]
missing = []
for name in names:
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        missing.append(name)
print(" ".join(missing))
"""


def missing_deps(py: str, tree: Path) -> list:
    """The tree's runtime dependencies (pyproject [project].dependencies) that ``py`` lacks.

    The quality server runs on a pinned interpreter (not the main venv). When the project
    gains a dependency that interpreter lacks, every quality job dies at import (2026-11-02:
    xxhash, fn-ple-memory-1102b), so the stage refuses before it queues GPU work. A missing
    interpreter or pyproject is left to the job itself (it fails with that error)."""
    if not Path(py).is_file() or not (tree / "pyproject.toml").is_file():
        return []
    out = subprocess.run(
        [py, "-I", "-c", _MISSING_DEPS, str(tree / "pyproject.toml")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if out.returncode != 0:
        raise InfraError(f"quality: cannot check {py}'s packages: {out.stderr[-300:]}")
    return out.stdout.split()


def stage_quality(ctx: Ctx, max_rounds: int = 6) -> StageResult:
    for arm in ("base", "cand"):
        py = ctx.tree(arm).python(
            os.environ.get(
                "PAIRED_PY", "/Volumes/P5Plus/yunshu-test-envs/paired-eval/bin/python"
            )
        )
        lacking = missing_deps(py, ctx.tree(arm).path)
        if lacking:
            raise InfraError(
                f"quality: {py} lacks {', '.join(lacking)} that the {arm} tree needs; "
                "sync it to the tree's lock (uv export --frozen --no-dev --no-hashes "
                "--no-emit-project --extra vision --extra compression | uv pip sync --python PY -)"
            )
    n = int(ctx.suite["mmlu_n"])
    budget = 14
    reasons: list = []
    cache = _quality_cache(ctx, n)
    base_file = _quality_arm_file(ctx, "base")
    if cache.exists() and _quality_counts(ctx, n)["base"] < n:
        base_file.parent.mkdir(parents=True, exist_ok=True)
        base_file.write_bytes(
            cache.read_bytes()
        )  # base answers from an earlier verdict
        ctx.run.append("quality", {"ev": "base_cached", "file": cache.name})
    for _ in range(max_rounds):
        counts = _quality_counts(ctx, n)
        todo = [a for a in ("base", "cand") if counts[a] < n]
        if not todo:
            break
        cells = []
        for arm in todo:
            py = ctx.tree(arm).python(
                os.environ.get(
                    "PAIRED_PY",
                    "/Volumes/P5Plus/yunshu-test-envs/paired-eval/bin/python",
                )
            )
            cells.append(
                Cell(
                    "quality",
                    _round_key(ctx, arm),
                    [
                        "env",
                        f"PAIRED_TREE={ctx.tree(arm).path}",
                        f"PAIRED_OUT={ctx.run.path / 'quality'}",
                        f"PAIRED_PORT_LAST={PORT_LAST}",
                        f"PAIRED_MAX_TOKENS={ctx.suite.get('quality_max_tokens', 2048)}",
                        f"PAIRED_THINKING={1 if ctx.suite.get('quality_thinking') else 0}",
                        f"PAIRED_PY={py}",
                        py,
                        str(PAIRED),
                        "run",
                        "--bench",
                        "mmlu_pro",
                        "--mmlu-n",
                        str(n),
                        "--arm",
                        arm,
                        "--model",
                        ctx.model,
                        "--model-name",
                        ctx.model_name,
                        "--budget-min",
                        str(budget),
                        "--concurrency",
                        "8",
                        "--port",
                        "18990",
                        *_env_flags(ctx.arm_env(arm)),
                    ],
                    mem_gb=ctx.mem_gb + (8 if ctx.big else 0),
                    timeout_min=20,
                    stall_min=12,
                    needs_out=False,
                )
            )
        res = ctx.exe.run_cells(cells)
        reasons = _failed_cells(res)
        if reasons:
            break
    counts = _quality_counts(ctx, n)
    if counts["base"] >= n and not cache.exists():
        ctx.exe.cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(base_file.read_bytes())
    q = analyze.quality_compare(
        read_jsonl(_quality_arm_file(ctx, "base")),
        read_jsonl(_quality_arm_file(ctx, "cand")),
        n,
        ctx.suite["quality_allowed"],
    )
    numbers = dict(q, counts=counts)
    if not reasons:
        if not q["complete"]:
            reasons.append(
                f"incomplete after {max_rounds} rounds: scored {q['n']}/{n} paired items"
            )
        elif not q["ok"]:
            reasons.append(
                f"net {q['net']:+d} correct (base {q['base_correct']}, cand {q['cand_correct']}) outside +-{q['allowed']}"
            )
    return _finish(ctx, StageResult("quality", not reasons, reasons, numbers))


def _round_key(ctx: Ctx, arm: str) -> str:
    """The in-flight round of `arm` (a resume re-attaches to it), else the next round number."""
    rounds: dict = {}
    for r in ctx.run.rows("quality"):
        c = str(r.get("cell", ""))
        if not c.startswith(arm + "-r"):
            continue
        if r.get("ev") == "cell_submitted":
            rounds[c] = "open"
        elif r.get("ev") in ("cell_done", "cell_cancelled"):
            rounds[c] = "closed"
    for c, st in rounds.items():
        if st == "open":
            return c
    return f"{arm}-r{len(rounds) + 1}"


# ── f. speed ─────────────────────────────────────────────────────────────
def _speed_cells(ctx: Ctx, rep: int, units: list, only: set | None = None) -> list:
    """The cells of one rep, arms interleaved (A B). `only` limits a confirmation rep to the
    regressing (ctx, kind) cells; its keys always carry the cell tag."""
    cfg = ctx.suite
    cells = []
    for arm in ("base", "cand"):
        for tag, ctxs, kinds in units:
            key = f"{arm}-r{rep}" + (f"@{tag}" if tag else "")
            cells.append(
                Cell(
                    "speed",
                    key,
                    _tfbench_argv(
                        ctx,
                        arm,
                        "speed",
                        key,
                        _unit_args(ctxs, rep)
                        + _kind_args(kinds, cfg["kinds"])
                        + _dec_args(ctx),
                    ),
                    mem_gb=ctx.mem_gb,
                    timeout_min=_decode_est_min(
                        ctx,
                        ctxs,
                        len(kinds),
                        int(cfg.get("decode_tokens", 256)),
                        int(cfg.get("turn2_tokens", 0)),
                    ),
                    stall_min=12 if ctx.big else 4,
                    quiet=True,
                    share_key=_sha(
                        "speed",
                        ctx.base.key,
                        ctx.arm_env("base"),
                        ctx.model,
                        checkpoint_identity(ctx.model),
                        ctxs,
                        kinds,
                        _prompt_hashes(ctxs, kinds),
                        _runtime_key(ctx, "base"),
                        _dec_args(ctx),
                        rep,
                        _harness_hash(ctx.base.path),
                    )
                    if arm == "base" and cfg.get("reuse_base_speed") and only is None
                    else "",
                )
            )
    return cells


def _speed_reason(r: dict) -> str:
    return (
        f"{r['kind']}@{r['ctx']} {r['metric']}: {r['base_median']} -> {r['cand_median']} "
        f"({r['delta_pct']:+.1f}%, limit {r['limit_pct']:.1f}%)"
    )


def _noise_reason(r: dict) -> str:
    return (
        f"{r['kind']}@{r['ctx']} {r['metric']}: noise +-{r['noise_pct']:.1f}% is above the "
        f"{analyze.SPEED_NOISE_MAX_PCT:.1f}% bound (reps {r['rep_deltas_pct']}); not a verdict, rerun quiet"
    )


def _speed_expect(ctx: Ctx) -> dict:
    return {
        arm: expected_spec_mode(ctx.suite, ctx.arm_env(arm)) for arm in ("base", "cand")
    }


def stage_speed(ctx: Ctx) -> StageResult:
    cfg = ctx.suite
    _check_prompts(cfg["ctx"], cfg["kinds"])
    cells = []
    units = _units(ctx)
    for rep in range(int(cfg["reps"])):
        cells += _speed_cells(ctx, rep, units)
    res = ctx.exe.run_cells(cells)
    hard, timing = _split_failures(res)
    reasons = hard
    numbers: dict = {}
    if timing and not hard:
        return _finish(
            ctx, StageResult("speed", False, timing, numbers, inconclusive=True)
        )
    if not reasons:
        reps = int(cfg["reps"])

        def arm_rep(arm: str, i: int) -> list:
            rows: list = []
            for k, r in res.items():
                if k == f"{arm}-r{i}" or k.startswith(f"{arm}-r{i}@"):
                    rows += read_jsonl(r.evidence)
            return rows

        for key, result in res.items():
            if key.startswith("base-"):
                paired = res.get("cand-" + key[len("base-") :])
                reasons += spec_mode_failures(
                    read_jsonl(result.evidence),
                    read_jsonl(paired.evidence) if paired else [],
                    cfg,
                    f"speed {key}",
                    _speed_expect(ctx),
                )
        if reasons:
            return _finish(ctx, StageResult("speed", False, reasons, numbers))

        tol = float(cfg["speed_tol_pct"])
        base = [arm_rep("base", i) for i in range(reps)]
        cand = [arm_rep("cand", i) for i in range(reps)]
        sp = analyze.speed_compare(
            base, cand, tol, planned=[(c, k) for c in cfg["ctx"] for k in cfg["kinds"]]
        )
        numbers = {k: sp[k] for k in ("cells", "reps", "tol_pct")}
        k_extra = int(cfg.get("speed_confirm_reps", 2))
        if sp["regressions"] and not sp["missing"] and k_extra > 0:
            # A stalled GPU request can spike both cand reps and look like a regression: rerun
            # only the regressing cells for K more paired reps, judge on all with robust stats.
            sus = sorted({(r["ctx"], r["kind"]) for r in sp["regressions"]})
            cunits = [(f"c{c}{k}", [c], [k]) for c, k in sus]
            ccells = []
            for rep in range(reps, reps + k_extra):
                ccells += _speed_cells(ctx, rep, cunits, set(sus))
            cres = ctx.exe.run_cells(ccells)
            hard, timing = _split_failures(cres)
            reasons = hard
            if timing and not hard:
                return _finish(
                    ctx, StageResult("speed", False, timing, numbers, inconclusive=True)
                )
            if not reasons:
                allres = {**res, **cres}
                res = allres
                base = [arm_rep("base", i) for i in range(reps + k_extra)]
                cand = [arm_rep("cand", i) for i in range(reps + k_extra)]
                for key, result in cres.items():
                    if key.startswith("base-"):
                        paired = cres.get("cand-" + key[len("base-") :])
                        reasons += spec_mode_failures(
                            read_jsonl(result.evidence),
                            read_jsonl(paired.evidence) if paired else [],
                            cfg,
                            f"speed confirmation {key}",
                            _speed_expect(ctx),
                        )
                if reasons:
                    return _finish(ctx, StageResult("speed", False, reasons, numbers))
                cf = analyze.speed_compare(
                    base, cand, tol, robust=True, only=sus, planned=sus
                )
                keep = [c for c in sp["cells"] if (c["ctx"], c["kind"]) not in set(sus)]
                numbers = {
                    "cells": keep + cf["cells"],
                    "reps": reps,
                    "tol_pct": tol,
                    "confirmation": {
                        "extra_reps": k_extra,
                        "cells": [list(x) for x in sus],
                        "initial_verdict": "regression",
                        "initial_regressions": sp["regressions"],
                        "confirmed_verdict": "regression"
                        if cf["regressions"]
                        else "neutral",
                        "confirmed_cells": cf["cells"],
                    },
                }
                sp = {
                    "regressions": cf["regressions"],
                    "missing": cf["missing"],
                    "cells": numbers["cells"],
                }
        for r in sp["regressions"]:
            reasons.append(_speed_reason(r))
        reasons += [f"missing {m}" for m in sp["missing"]]
        if not sp["cells"]:
            reasons.append("no comparable speed cells")
        if cfg.get("spec_mode_change_ok") and base and cand:
            numbers["spec_mode"] = spec_mode_note(base[0], cand[0])
        if not reasons:
            noisy = analyze.noisy_cells(sp["cells"])
            if noisy:
                return _finish(
                    ctx,
                    StageResult(
                        "speed",
                        False,
                        [_noise_reason(r) for r in noisy],
                        numbers,
                        inconclusive=True,
                    ),
                )
    return _finish(ctx, StageResult("speed", not reasons, reasons, numbers))


# ── g. memory ────────────────────────────────────────────────────────────
def stage_memory(ctx: Ctx) -> StageResult:
    cfg = ctx.suite
    reps = int(cfg.get("mem_reps", 2))
    all_sizes = [str(s) for s in cfg["mem_sizes"]]
    groups = [[x] for x in all_sizes] if cfg.get("split_cells") else [all_sizes]
    cells = []
    for rep, sizes in [(r, g) for r in range(reps) for g in groups]:
        order = ("base", "cand") if rep % 2 == 0 else ("cand", "base")
        for arm in order:
            e = ctx.arm_env(arm)
            cells.append(
                Cell(
                    "memory",
                    f"{arm}-r{rep}" + (f"@{sizes[0]}" if len(groups) > 1 else ""),
                    [
                        ctx.py,
                        str(MEMORY_AB),
                        "--arm",
                        f"{arm}={ctx.tree(arm).path}",
                        *sum(
                            (
                                ["--arm-env", f"{arm}:{k}={v}"]
                                for k, v in sorted(e.items())
                            ),
                            [],
                        ),
                        "--model",
                        ctx.model,
                        "--reps",
                        "1",
                        "--rep-offset",
                        str(rep),
                        "--sizes",
                        *sizes,
                        "--out",
                        "{out}",
                    ],
                    mem_gb=ctx.mem_gb + (8 if ctx.big else 0),
                    timeout_min=20 if ctx.big else 8,
                    stall_min=12 if ctx.big else 4,
                    validate=_memory_valid,
                    quiet=False,
                    share_key=_sha(
                        "memory",
                        ctx.base.key,
                        e,
                        ctx.model,
                        checkpoint_identity(ctx.model),
                        sizes,
                        rep,
                        _file_hash(MEMORY_AB),
                        _runtime_key(ctx, "base"),
                    )
                    if arm == "base"
                    else "",
                )
            )
    res = ctx.exe.run_cells(cells)
    reasons = _failed_cells(res)
    numbers: dict = {}
    if not reasons:
        rows = []
        for r in res.values():
            rows += read_jsonl(r.evidence)
        m = analyze.memory_compare(rows, "base", "cand", float(cfg["mem_tol_pct"]))
        numbers = {"cells": m["cells"], "reps": m["reps"]}
        for r in m["regressions"]:
            reasons.append(
                f"{r['metric']}: {r['base_gib']} -> {r['cand_gib']} GiB (+{r['delta_gib']}, limit {r['limit_gib']})"
            )
        reasons += [f"missing {x}" for x in m["missing"]]
    return _finish(ctx, StageResult("memory", not reasons, reasons, numbers))


# ── h. longqa: long-context retrieval (needle) answers, base vs candidate ──
NEEDLE_COLD_S = {
    32768: 36.0,
    65536: 87.0,
    131072: 216.0,
}  # measured cold prefill per request


def needle_slices(ctxs: list) -> list:
    """[(ctx, lo, hi, timeout_min)]: every needle item may be a cold prefill (the prefix cache
    keeps few hybrid checkpoints), so a job takes only as many items as fit well inside the
    20 minute queue limit: start 150 s + items x cold prefill, times 1.5."""
    out = []
    for c in ctxs:
        cold = NEEDLE_COLD_S.get(c, 216.0 * c / 131072)
        per = max(1, min(10, int((20 * 60 / 1.5 - 150) // cold)))
        for lo in range(0, 10, per):
            hi = min(10, lo + per)
            out.append((c, lo, hi, min(20.0, (150 + (hi - lo) * cold) * 1.5 / 60)))
    return out


def _longqa_share_key(ctx: Ctx, arm: str, c: int, lo: int, hi: int) -> str:
    """Base needle answers (greedy, scored for correctness only) are reusable across runs on the same
    base commit, env, checkpoint, prompt bytes, runtime and harness; the candidate is always re-run."""
    if arm != "base":
        return ""
    return _sha(
        "longqa",
        ctx.base.key,
        ctx.arm_env("base"),
        ctx.model,
        checkpoint_identity(ctx.model),
        c,
        lo,
        hi,
        _prompt_hashes([c], ["prose"]),
        _runtime_key(ctx, "base"),
        _harness_hash(ctx.base.path),
        os.environ.get("GPUQ_DEVICE", "m5"),
        n=24,
    )


def stage_longqa(ctx: Ctx) -> StageResult:
    cfg = ctx.suite
    ctxs = list(cfg.get("needle_ctx") or [32768, 65536, 131072])
    _check_prompts(ctxs, ["prose"])
    cells = []
    for arm in ("base", "cand"):
        for c, lo, hi, tmo in needle_slices(ctxs):
            key = f"{arm}@c{c}i{lo}-{hi}"
            cells.append(
                Cell(
                    "longqa",
                    key,
                    _tfbench_argv(
                        ctx,
                        arm,
                        "longqa",
                        key,
                        ["--part", "needle", "--rep", "0", "--only-ctx", str(c)]
                        + ["--items", f"{lo}:{hi}"],
                    ),
                    mem_gb=ctx.mem_gb,
                    timeout_min=tmo if ctx.big else 6,
                    stall_min=12 if ctx.big else 4,
                    quiet=True,
                    share_key=_longqa_share_key(ctx, arm, c, lo, hi),
                )
            )
    res = ctx.exe.run_cells(cells)
    reasons = _failed_cells(res)
    numbers: dict = {}
    if not reasons:

        def arm_rows(arm: str) -> list:
            rows: list = []
            for k, r in res.items():
                if k.startswith(f"{arm}@"):
                    rows += read_jsonl(r.evidence)
            return rows

        cmp_ = analyze.needle_compare(
            arm_rows("base"), arm_rows("cand"), int(cfg.get("quality_allowed", 1))
        )
        numbers = {
            k: cmp_[k]
            for k in ("items", "base_correct", "cand_correct", "net", "per_ctx")
        }
        if cmp_["missing"]:
            reasons += [f"missing {m}" for m in cmp_["missing"]]
        elif not cmp_["ok"]:
            reasons.append(
                f"retrieval base {cmp_['base_correct']} vs cand {cmp_['cand_correct']} "
                f"of {cmp_['items']} (allowed +-{cmp_['allowed']})"
            )
    return _finish(ctx, StageResult("longqa", not reasons, reasons, numbers))


# ── i. conc: two concurrent sub-agents, each with a warm 32K prefix + a ~2K new turn ──
def _median(xs: list) -> float:
    xs = sorted(x for x in xs if x is not None)
    return (
        xs[len(xs) // 2]
        if len(xs) % 2
        else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2
    )


def conc_summary(rows: list) -> dict:
    trials = [r for r in rows if r.get("part") == "conc32"]
    return {
        "trials": trials,
        "ttft_med": _median([t for r in trials for t in r["ttfts"]])
        if trials
        else None,
        "dec_med": _median([t for r in trials for t in r["per_req_dec"]])
        if trials
        else None,
    }


def stage_conc(ctx: Ctx) -> StageResult:
    _check_prompts([32768], ["prose", "code"])
    _check_prompts([8192], ["prose", "code"])
    commands = {
        arm: [
            arg.replace("{out}", "{arm_out}")
            for arg in _tfbench_argv(
                ctx, arm, "conc", arm, ["--part", "conc32", "--rep", "0"]
            )
        ]
        for arm in ("base", "cand")
    }
    cells = [
        Cell(
            "conc",
            "pair",
            [
                ctx.py,
                str(REPO / "scripts/verify/conc_pair.py"),
                "--out",
                "{out}",
                "--commands",
                json.dumps(commands),
            ],
            mem_gb=ctx.mem_gb,
            timeout_min=20 if ctx.big else 12,
            stall_min=12 if ctx.big else 8,
            quiet=True,
        )
    ]
    res = ctx.exe.run_cells(cells)
    reasons = _failed_cells(res)
    numbers: dict = {}
    if not reasons:
        rows = read_jsonl(res["pair"].evidence)
        sb = conc_summary([r for r in rows if r.get("arm") == "base"])
        sc = conc_summary([r for r in rows if r.get("arm") == "cand"])
        numbers = {
            "trials": {"base": sb["trials"], "cand": sc["trials"]},
            "ttft_med": [sb["ttft_med"], sc["ttft_med"]],
            "dec_med": [sb["dec_med"], sc["dec_med"]],
        }
        tol = float(ctx.suite.get("conc_tol_pct", 10.0))
        if not sb["trials"] or not sc["trials"]:
            reasons.append("no conc32 records")
        else:
            if sc["ttft_med"] > sb["ttft_med"] * (1 + tol / 100):
                reasons.append(f"ttft {sb['ttft_med']} -> {sc['ttft_med']} s")
            if sc["dec_med"] < sb["dec_med"] * (1 - tol / 100):
                reasons.append(f"decode {sb['dec_med']} -> {sc['dec_med']} tok/s")
    return _finish(ctx, StageResult("conc", not reasons, reasons, numbers))


def _memory_valid(path: Path):
    rows = read_jsonl(path)
    if not any(r.get("complete") is True for r in rows):
        return False, "memory_ab did not finish (no complete=true)"
    if not any(r.get("step") == "idle-after" and "footprint_gib" in r for r in rows):
        return False, "no idle-after record"
    return True, ""


def _ttft_profile_valid(path: Path):
    rows = read_jsonl(path)
    if not rows or rows[-1].get("complete") is not True:
        return False, "missing final complete record"
    requests = rows[:-1]
    phases = [r.get("phase") for r in requests]
    if phases != ["cold", "warm", "warm", "warm", "followup"]:
        return False, "unexpected diagnostic request phases"
    if any(not r.get("call_spans") or not r.get("engaged") for r in requests[1:]):
        return False, "missing diagnostic spans or engaged mode"
    for row in requests[1:]:
        if not row.get("copy_index_gc_engaged"):
            return False, "missing runtime proof of copy-index GC policy"
        if not any(r.get("stage") == "gpu_wait" for r in row["call_spans"]):
            return False, "missing native evaluation spans"
        if row.get("http", {}).get("first_sse_submit_ms") is None:
            return False, "missing first nonempty SSE marker"
        if not row.get("cached") or not row.get("followup_apc_required"):
            return False, "diagnostic did not require and exercise APC"
    return True, ""


def _ssd_ttft_valid(path: Path):
    rows = read_jsonl(path)
    if not rows or rows[-1].get("complete") is not True:
        return False, "missing final complete record"
    requests = [
        r
        for r in rows
        if "ctx" in r
        and r.get("phase")
        not in ("spill", "eviction_fill", "rehearsal_source", "next_turn")
    ]
    for size in {r["ctx"] for r in requests}:
        group = {r["phase"]: r for r in requests if r["ctx"] == size}
        phases = (
            "cold",
            "ram_before_restart",
            "ssd",
            "ram_after_restart",
            "followup",
            "followup_rehearsed",
        )
        if set(group) != set(phases):
            return False, "missing SSD matrix phase"
        if len({group[p].get("sha") for p in phases[:4]}) != 1:
            return False, "cold/RAM/SSD output mismatch"
        if group["followup"].get("sha") != group["followup_rehearsed"].get("sha"):
            return False, "rehearsal output mismatch"
        for phase, tier in (
            ("ram_before_restart", "ram"),
            ("ssd", "ssd"),
            ("ram_after_restart", "ram"),
        ):
            row = group[phase]
            if (
                not row.get("cached")
                or (row.get("xy") or {}).get("cache", {}).get("tier") != tier
            ):
                return False, "missing cache tier proof"
    proof = [r for r in rows if r.get("event") == "next_turn_proof"]
    if (
        not proof
        or proof[-1].get("completed_delta", 0) < 1
        or proof[-1].get("cached", 0) <= proof[-1].get("source_prompt_tokens", 0)
    ):
        return False, "missing automatic post-restart rehearsal proof"
    if not requests:
        return False, "empty SSD matrix"
    return True, ""


def stage_ssd_ttft(ctx: Ctx) -> StageResult:
    cells = []
    for rep, arm in ((0, "base"), (0, "cand"), (1, "cand"), (1, "base")):
        key = f"{arm}-r{rep}"
        env = ctx.arm_env(arm)
        root = f"/Volumes/Micron/yunshu-apc/ssdttft-{ctx.exe.label}-{key}"
        env = dict(env, YUNSHU_VLM_APC_DISK_DIR=root, YUNSHU_VLM_APC_MEMORY_GB="18")
        cells.append(
            Cell(
                "ssd_ttft",
                key,
                [
                    ctx.py,
                    str(REPO / "scripts/research/ssd_ttft_probe.py"),
                    "--src",
                    str(ctx.tree(arm).path / "python"),
                    "--model",
                    ctx.model,
                    "--tag",
                    f"{ctx.exe.label}-{key}",
                    "--out",
                    "{out}",
                    "--contexts",
                    *map(str, ctx.suite["ctx"]),
                    *_env_flags(env),
                    "--cleanup-apc",
                    "--check-next-turn",
                ],
                mem_gb=ctx.mem_gb,
                timeout_min=45,
                stall_min=12,
                quiet=True,
                validate=_ssd_ttft_valid,
            )
        )
    # gpuq may reorder equal-priority pending jobs; submit the next arm only
    # after its predecessor completes to preserve the requested interleave.
    results = {}
    for cell in cells:
        batch = ctx.exe.run_cells([cell])
        results.update(batch)
        if _failed_cells(batch):
            break
    reasons = _failed_cells(results)
    evidence = {
        key: read_jsonl(r.evidence) for key, r in results.items() if r.ok and r.evidence
    }
    digests = []
    cached_signatures = []
    numbers = {}
    for key, rows in evidence.items():
        requests = [
            r
            for r in rows
            if "ctx" in r and r.get("phase") not in ("spill", "eviction_fill")
        ]
        digests.append({(r["ctx"], r["phase"]): r.get("sha") for r in requests})
        cached_signatures.append(
            {(r["ctx"], r["phase"]): r.get("cached") for r in requests}
        )
        numbers[key] = [
            {
                k: r.get(k)
                for k in ("ctx", "phase", "cached", "pt", "ttft_s", "dec_tps", "xy")
            }
            for r in requests
        ]
    if cached_signatures and any(
        d != cached_signatures[0] for d in cached_signatures[1:]
    ):
        reasons.append(
            "base/candidate cached token counts differ; timings not comparable"
        )
    if digests and any(d != digests[0] for d in digests[1:]):
        reasons.append("base/candidate output digests differ")
    return _finish(ctx, StageResult("ssd_ttft", not reasons, reasons, numbers))


def _ssd_ttft_profile_valid(path: Path):
    rows = read_jsonl(path)
    if not rows or rows[-1].get("complete") is not True:
        return False, "missing final complete record"
    requests = [r for r in rows[:-1] if r.get("phase") != "eviction_fill"]
    if [r.get("phase") for r in requests] != [
        "cold",
        "warm",
        "spill",
        "ssd",
        "warm",
        "followup",
    ]:
        return False, "unexpected SSD diagnostic phases"
    for row, tier in ((requests[1], "ram"), (requests[3], "ssd"), (requests[4], "ram")):
        if (row.get("xy") or {}).get("cache", {}).get("tier") != tier:
            return False, f"expected {tier} provenance"
        if not row.get("cached") or not row.get("call_spans"):
            return False, "missing hit or diagnostic spans"
    if len({requests[i].get("sha") for i in (0, 1, 3, 4)}) != 1:
        return False, "cold/RAM/SSD output mismatch"
    if not requests[-1].get("rehearsal_usage") or not requests[-1].get("cached"):
        return False, "missing post-restart rehearsal/followup evidence"
    return True, ""


def stage_ttft_profile(ctx: Ctx, *, ssd: bool = False) -> StageResult:
    """Locate TTFT work with a profiled server. Never infer a speed win here."""
    stage_name = "ssd_ttft_profile" if ssd else "ttft_profile"
    cells = []
    for size in ctx.suite["ctx"]:
        for kind in ctx.suite["kinds"]:
            for arm in ("base", "cand"):
                key = f"{arm}-c{size}-{kind}"
                env = ctx.arm_env(arm)
                if ssd:
                    env = dict(
                        env,
                        YUNSHU_VLM_APC_DISK_DIR=f"/Volumes/Micron/yunshu-apc/ssdttft-profile-{ctx.exe.label}-{key}",
                        YUNSHU_VLM_APC_MEMORY_GB="18",
                    )
                cells.append(
                    Cell(
                        stage_name,
                        key,
                        [
                            ctx.py,
                            str(REPO / "scripts/research/ttft_warm_probe.py"),
                            "--model",
                            ctx.model,
                            "--src",
                            str(ctx.tree(arm).path / "python"),
                            "--ctx",
                            str(size),
                            "--kind",
                            kind,
                            "--warm",
                            "1" if ssd else "3",
                            *(
                                [
                                    "--spill-context",
                                    "131072",
                                    "--max-tokens",
                                    "512",
                                    "--followup-tokens",
                                    "512",
                                    "--rehearse",
                                    "--cleanup-apc",
                                ]
                                if ssd
                                else []
                            ),
                            "--calls",
                            "--no-stacks",
                            "--tag",
                            f"{ctx.exe.label}-{key}",
                            "--out",
                            "{out}",
                            *_env_flags(env),
                        ],
                        mem_gb=ctx.mem_gb,
                        # measured 117 s at 32K (27B); only 128K needs the long lane
                        timeout_min=45 if ssd else (9 if size <= 32768 else 30),
                        stall_min=6 if size <= 32768 else 12,
                        quiet=True,
                        validate=_ssd_ttft_profile_valid
                        if ssd
                        else _ttft_profile_valid,
                    )
                )
    results = ctx.exe.run_cells(cells)
    reasons = _failed_cells(results)
    return _finish(
        ctx,
        StageResult(
            stage_name,
            not reasons,
            reasons,
            {
                "diagnostic_only": True,
                "method": "profiled Python/C spans; run long for identity and speed",
            },
        ),
    )


def _multimodal_valid(
    path: Path, sizes: list, require_hit: bool, require_anthropic=True
):
    rows = read_jsonl(path)
    if not rows or not rows[-1].get("complete"):
        return False, "incomplete multimodal evidence"
    requests = {
        (r.get("size"), r.get("kind")): r for r in rows if r.get("event") == "request"
    }
    expected = {
        (n, k)
        for n in sizes
        for k in ("cold", "warm", "turn2-hit", "turn2-miss", "other-image")
    }
    if require_anthropic:
        expected.update(
            (0, k)
            for k in (
                "anthropic-cold",
                "anthropic-warm",
                "anthropic-turn2-hit",
                "anthropic-turn2-miss",
            )
        )
    if set(requests) != expected:
        return False, "missing multimodal requests"
    controls = [(n, [("cold", "warm"), ("turn2-miss", "turn2-hit")]) for n in sizes]
    if require_anthropic:
        controls += [
            (
                0,
                [
                    ("anthropic-cold", "anthropic-warm"),
                    ("anthropic-turn2-miss", "anthropic-turn2-hit"),
                ],
            )
        ]
    for n, pairs in controls:
        for miss, hit in pairs:
            a, b = requests[n, miss], requests[n, hit]
            if not a.get("ids") or a["ids"] != b.get("ids") or a.get("cached") != 0:
                return False, "raw token hit/miss identity failed"
            skipped = hit == "turn2-hit" and b.get("restore_skipped") is True
            if require_hit and b.get("cached", 0) <= 0 and not skipped:
                return False, "media APC not engaged"
    if any(requests[n, "other-image"].get("cached") != 0 for n in sizes):
        return False, "different image reused state"
    return True, ""


def _multimodal_quality_valid(path, sizes, n):
    ok, reason = _multimodal_valid(path, sizes, True)
    if not ok:
        return ok, reason
    rows = read_jsonl(path)
    items = [r for r in rows if r.get("event") == "parity_item"]
    if len(items) != n or {r.get("i") for r in items} != set(range(n)):
        return False, "incomplete paired image set"
    if any(
        not r.get("cached")
        or not r.get("cold_ids")
        or r["cold_ids"] != r.get("hit_ids")
        for r in items
    ):
        return False, "paired image raw-ID drift"
    summary = next((r for r in rows if r.get("event") == "quality"), {})
    scores = summary.get("scores", {})
    counts = {
        "cold": sum(bool(r.get("cold_correct")) for r in items),
        "hit": sum(bool(r.get("hit_correct")) for r in items),
    }
    if (
        summary.get("n") != n
        or any(scores.get(k) != v for k, v in counts.items())
        or abs(counts["cold"] - counts["hit"]) > 1
    ):
        return False, "invalid paired quality scores"
    return True, ""


def _multimodal_speed(numbers, reps, tolerance):
    def timing(arm, rep):
        phases = {"cold": "cold", "warm": "warm", "turn2-hit": "turn2"}
        return [
            dict(
                part="decode",
                ctx=r["size"],
                kind="media",
                phase=phases[r["kind"]],
                ttft_s=r["ttft_s"],
                dec_tps=1.0,
            )
            for r in numbers[f"{arm}-r{rep}"]
            if r["kind"] in phases
        ]

    return analyze.speed_compare(
        [timing("base", i) for i in range(reps)],
        [timing("cand", i) for i in range(reps)],
        tolerance,
        robust=True,
    )


def _multimodal_env(arm_env: dict, scratch) -> dict:
    """Server env of a multimodal cell: pinned defaults (no disk APC, bf16 KV, drafting off),
    then the arm's own env on top, so ``--cand-env YUNSHU_VLM_DRAFT=default`` serves the
    candidate with the engine's default drafter (spec on images) against a spec-off base and
    the stage's raw-token identity check becomes spec on == spec off for media requests."""
    env = {
        "YUNSHU_VLM_APC_DISK": "0",
        "YUNSHU_VLM_APC_WARM": "off",
        "YUNSHU_KV_PRECISION": "bf16",
        "YUNSHU_VLM_DRAFT": "off",
        "HF_HUB_OFFLINE": "1",
    }
    env.update(arm_env)
    env["YUNSHU_MEDIA_DIR"] = str(scratch)
    if env.get("YUNSHU_VLM_DRAFT") == "default":
        del env["YUNSHU_VLM_DRAFT"]
    return env


def stage_multimodal(ctx: Ctx) -> StageResult:
    """Pinned media sessions: raw IDs, pixel isolation, short + long TTFT."""

    def cell(arm, rep):
        key = f"{arm}-r{rep}"
        scratch = ctx.run.path / "media" / key
        scratch.mkdir(parents=True, exist_ok=True)
        env = _multimodal_env(ctx.arm_env(arm), scratch)
        argv = ["env", f"PYTHONPATH={ctx.tree(arm).path / 'python'}"]
        argv += [f"{k}={v}" for k, v in env.items()]
        remote = (
            "gemma-4-e2b" in ctx.model
            and int(ctx.suite.get("reps", 3)) == 1
            and ctx.env.get("GPUQ_DEVICE") != "m5"
        )
        script = ctx.cand.path / "scripts/research/multimodal_apc.py"
        if remote:
            # gpuq snapshots cwd, not arbitrary external pinned trees. Run
            # the committed common harness in each arm's own snapshot; the
            # old arm need not contain this new measurement script.
            source = script.read_text()
            compile(source, str(script), "exec")  # CPU preflight before submit
            entry = [
                ctx.py,
                "-c",
                "import sys; __file__='scripts/research/multimodal_apc.py'; sys.path.insert(0, 'scripts/research'); "
                + f"exec(compile({source!r}, 'multimodal_apc.py', 'exec'))",
            ]
        else:
            entry = [ctx.py, str(script)]
        argv += [
            *entry,
            "--model",
            ctx.model,
            "--out",
            "{out}",
            "--sizes",
        ]
        argv += [str(n) for n in ctx.suite["ctx"]]
        if ctx.env.get("APC_PROBE_IMAGE_AUDIO") == "1":
            argv += ["--image-audio"]
        if arm == "cand":
            argv += ["--require-hit"]
        else:
            argv += ["--skip-anthropic"]
        cells = [
            Cell(
                "multimodal",
                key,
                argv,
                mem_gb=ctx.mem_gb,
                quiet=int(ctx.suite.get("reps", 3)) >= 3,
                timeout_min=20,
                device="m3" if remote else "m5",
                cwd=ctx.tree(arm).path if remote else None,
                validate=lambda path, hit=arm == "cand": _multimodal_valid(
                    path, ctx.suite["ctx"], hit, require_anthropic=hit
                ),
            )
        ]
        return cells[0]

    parity_n = (
        int(ctx.suite.get("mmlu_n", 200)) if ctx.suite.get("media_quality_items") else 0
    )
    quality_result = None
    if parity_n:
        quality_cell = cell("cand", "quality")
        quality_cell.argv += ["--parity-items", str(parity_n)]
        quality_cell.quiet = False
        quality_cell.validate = lambda path: _multimodal_quality_valid(
            path, ctx.suite["ctx"], parity_n
        )
        quality_result = ctx.exe.run_cells([quality_cell])[quality_cell.key]
        if not quality_result.ok:
            return _finish(
                ctx, StageResult("multimodal", False, [quality_result.reason])
            )
    cells = [
        cell(arm, rep)
        for rep in range(int(ctx.suite.get("reps", 3)))
        for arm in ("base", "cand")
    ]
    results = ctx.exe.run_cells(cells)
    reasons = _failed_cells(results)
    numbers = {}
    if quality_result is not None:
        numbers["paired_quality"] = next(
            r
            for r in read_jsonl(quality_result.evidence)
            if r.get("event") == "quality"
        )
    if not reasons:
        for key, result in results.items():
            rows = [
                r for r in read_jsonl(result.evidence) if r.get("event") == "request"
            ]
            numbers[key] = [
                {k: r[k] for k in ("kind", "size", "pt", "cached", "ttft_s", "sha")}
                for r in rows
            ]
        for rep in range(int(ctx.suite.get("reps", 3))):
            b, c = numbers[f"base-r{rep}"], numbers[f"cand-r{rep}"]
            c = [r for r in c if not r["kind"].startswith("anthropic-")]
            if [(r["kind"], r["size"], r["sha"]) for r in b] != [
                (r["kind"], r["size"], r["sha"]) for r in c
            ]:
                reasons.append(f"raw token identity differs base/cand rep {rep}")
            br = read_jsonl(results[f"base-r{rep}"].evidence)
            cr = read_jsonl(results[f"cand-r{rep}"].evidence)
            bv = next(
                (r.get("versions") for r in br if r.get("event") == "engaged"), None
            )
            cv = next(
                (r.get("versions") for r in cr if r.get("event") == "engaged"), None
            )
            if not bv or bv != cv:
                reasons.append(
                    f"dependencies changed across paired arms rep {rep}: {bv} / {cv}"
                )
            bd, cd = {r.get("device") for r in br}, {r.get("device") for r in cr}
            if len(bd) != 1 or bd != cd or not bd <= {"m3", "m5"}:
                reasons.append(f"mixed or missing devices rep {rep}: {bd} / {cd}")
    if not reasons and int(ctx.suite.get("reps", 3)) >= 3:
        speed = _multimodal_speed(
            numbers, int(ctx.suite["reps"]), float(ctx.suite["speed_tol_pct"])
        )
        numbers["speed"] = speed
        reasons.extend(_speed_reason(r) for r in speed["regressions"])
        reasons.extend(speed["missing"])
    return _finish(ctx, StageResult("multimodal", not reasons, reasons, numbers))


def _toolparse_valid(path: Path):
    records = read_jsonl(path)
    if not records or records[-1].get("complete") is not True:
        return False, "toolparse probe did not complete"
    rows = records[-1].get("rows", [])
    if {r.get("kind") for r in rows} != {
        "forced",
        "stream",
        "structural",
        "structural_tool",
    } or not all(r.get("ok") is True for r in rows):
        return False, "missing or failed tool/structural-tag checks"
    return True, ""


def stage_toolparse(ctx: Ctx) -> StageResult:
    """Candidate-only capability checks; base need not implement the new API.

    Exact candidate checkout is the job cwd, including on the M3 transport.
    Parser-only families remain covered by preflight fixtures.
    """
    cell = Cell(
        "toolparse",
        "cand",
        [
            "env",
            f"PYTHONPATH={ctx.cand.path / 'python'}",
            f"YUNSHU_SSD_CACHE_DIR={ctx.run.path / 'toolparse-cache'}",
            ctx.py,
            str(ctx.cand.path / "scripts/research/toolparse_smoke.py"),
            "--model",
            ctx.model,
            "--out",
            "{out}",
        ],
        mem_gb=ctx.mem_gb,
        timeout_min=6,
        stall_min=3,
        validate=_toolparse_valid,
        device="" if ctx.big else "any",
        cwd=ctx.cand.path,
    )
    results = ctx.exe.run_cells([cell])
    reasons = _failed_cells(results)
    numbers = {}
    result = results.get("cand")
    if result is not None and result.ok and result.evidence:
        row = read_jsonl(result.evidence)[-1]
        numbers["checks"] = row["rows"]
    return _finish(ctx, StageResult("toolparse", not reasons, reasons, numbers))


def stage_modelprobe(ctx: Ctx) -> StageResult:
    """Candidate-only absolute reserve/serving pilot; no relative-model verdict."""
    script = ctx.cand.path / "scripts/research/bigmoe_probe.py"
    cell = Cell(
        "modelprobe",
        "cand-pilot",
        [
            ctx.py,
            str(script),
            "--model",
            ctx.model,
            "--src",
            str(ctx.cand.path / "python"),
            "--out",
            "{out}",
        ],
        mem_gb=ctx.mem_gb,
        timeout_min=15,
        stall_min=8,
    )
    result = ctx.exe.run_cells([cell])
    reasons = _failed_cells(result)
    numbers = {
        "scope": "candidate-only absolute reserve and generic serving; not model superiority"
    }
    evidence = result["cand-pilot"].evidence
    if evidence:
        rows = read_jsonl(evidence)
        if rows:
            numbers.update(rows[-1])
    return _finish(ctx, StageResult("modelprobe", not reasons, reasons, numbers))


def _websearch_valid(path: Path):
    rows = read_jsonl(path)
    if not rows or rows[-1].get("complete") is not True:
        return False, "missing final complete record"
    checks = [r for r in rows if r.get("check")]
    if not checks or any(r.get("pass") is not True for r in checks):
        return False, "missing or failed web tool checks"
    return True, ""


def stage_websearch(ctx: Ctx) -> StageResult:
    # Candidate harness checks old search contract on base; new page actions on candidate.
    script = ctx.cand.path / "scripts/research/websearch_probe.py"
    cells = []
    for arm in ("base", "cand"):
        cells.append(
            Cell(
                "websearch",
                arm,
                [
                    "env",
                    *[
                        f"{key}={value}"
                        for key, value in sorted(ctx.arm_env(arm).items())
                    ],
                    "PYTHONPATH="
                    + str(ctx.tree(arm).path / "python")
                    + os.pathsep
                    + os.environ.get("PYTHONPATH", ""),
                    ctx.py,
                    str(script),
                    "--src",
                    str(ctx.tree(arm).path / "python"),
                    "--model",
                    ctx.model,
                    "--out",
                    "{out}",
                    *(
                        ["--baseline"]
                        if arm == "base"
                        else [
                            "--embedding-model",
                            "/Volumes/P5Plus/models/Qwen3-Embedding-0.6B",
                            "--eval-snapshot",
                            str(
                                ctx.cand.path
                                / "scripts/research/data/websearch_adversarial.jsonl"
                            ),
                        ]
                    ),
                ],
                mem_gb=14,
                timeout_min=8,
                stall_min=4,
                validate=_websearch_valid,
                device="m5",
            )
        )
    results = ctx.exe.run_cells(cells)
    reasons = _failed_cells(results)
    numbers = {
        key: read_jsonl(r.evidence) if r.evidence else [] for key, r in results.items()
    }
    return _finish(ctx, StageResult("websearch", not reasons, reasons, numbers))


def stage_rerank(ctx: Ctx) -> StageResult:
    """New capabilities: candidate HTTP output vs independent Transformers oracle.

    The baseline commit is recorded by yv, but cannot serve these trained heads;
    the numerical baseline for this stage is the original checkpoint on CPU.
    """
    import json

    tree = ctx.cand.path
    root = Path(ctx.env.get("RERANK_MODEL_ROOT", "/Volumes/P5Plus/models"))
    names = [
        "Qwen3-Reranker-0.6B",
        "bge-reranker-base",
        "ms-marco-MiniLM-L-6-v2",
        "bert-tiny-finetuned-sst2",
    ]
    import runpy

    cases = runpy.run_path(str(tree / "scripts/research/rerank_parity.py"))
    pairs, texts = cases["PAIRS"], cases["TEXTS"]
    numbers, reasons = {}, []
    for name in names:
        model = root / name
        if not (model / "config.json").exists():
            reasons.append(f"missing checkpoint {model}")
            break
        items = ctx.run.path / f"{name}.items.json"
        reference = ctx.run.path / f"{name}.reference.json"
        items.write_text(
            json.dumps(
                {"texts": texts} if name.startswith("bert-tiny") else {"pairs": pairs}
            )
        )
        # CPU oracle runs before occupying a GPU slot and stays under nice 15.
        if not reference.exists():
            result = subprocess.run(
                [
                    "nice",
                    "-n",
                    "15",
                    ctx.py,
                    str(tree / "scripts/research/rerank_reference.py"),
                    str(model),
                    "--items",
                    str(items),
                    "--out",
                    str(reference),
                ],
                capture_output=True,
                text=True,
                timeout=600,
            )
            if result.returncode:
                reasons.append(f"{name} oracle: {result.stderr[-1000:]}")
                break
        cell = Cell(
            "rerank",
            name,
            [
                "env",
                f"PYTHONPATH={tree / 'python'}",
                "HF_HUB_OFFLINE=1",
                ctx.py,
                str(tree / "scripts/research/rerank_parity.py"),
                "--model",
                str(model),
                "--reference",
                str(reference),
                "--out",
                "{out}",
            ],
            mem_gb=6,
            timeout_min=5,
            stall_min=3,
            priority=-1,
            device="m5",
        )
        results = ctx.exe.run_cells([cell])
        reasons += _failed_cells(results)
        if reasons:
            break
        rows = read_jsonl(results[name].evidence)
        numbers[name] = rows[-1]
        if not rows[-1].get("passed"):
            reasons.append(f"{name} oracle parity failed")
            break
    return _finish(ctx, StageResult("rerank", not reasons, reasons, numbers))


def stage_embedding(ctx: Ctx) -> StageResult:
    """Published-format loader and independent same-device upstream invocation."""
    reference = ctx.env.get(
        "EMBEDDING_REFERENCE",
        "/Volumes/P5Plus/yunshu-build/codex/priorfix/gemma-ref/ref.json",
    )
    root = Path(ctx.env.get("EMBEDDING_MODEL_ROOT", "/Volumes/P5Plus/models"))
    reasons, numbers = [], {}
    for name in (
        "embeddinggemma-2-bf16",
        "embeddinggemma-2-4bit",
        "embeddinggemma-2-bf16-multishard",
    ):
        cell = Cell(
            "embedding",
            name,
            [
                "env",
                f"PYTHONPATH={ctx.cand.path / 'python'}",
                "HF_HUB_OFFLINE=1",
                ctx.py,
                str(ctx.cand.path / "scripts/research/priorfix_embedding_parity.py"),
                "--model",
                str(root / name),
                "--reference",
                reference,
                "--out",
                "{out}",
            ],
            mem_gb=8,
            timeout_min=10,
            stall_min=5,
            priority=-1,
            device="m5",
        )
        results = ctx.exe.run_cells([cell])
        reasons += _failed_cells(results)
        if reasons:
            break
        rows = read_jsonl(results[name].evidence)
        numbers[name] = rows[-1]
        if not rows[-1].get("passed"):
            reasons.append(f"{name} parity failed")
            break
    return _finish(ctx, StageResult("embedding", not reasons, reasons, numbers))


def stage_priorart(ctx: Ctx) -> StageResult:
    reasons, numbers = [], {}
    kinds = ctx.env.get("PRIORART_KINDS", "retrieval,classifier,diffusion,omni").split(
        ","
    )
    for kind in kinds:
        prefix = str(ctx.cand.path / "python")
        if kind.startswith("diffusion") or kind == "capabilities":
            prefix += ":/Volumes/P5Plus/yunshu-build/codex/priorfix/mflux-deps"
        extra = []
        if kind in ("retrieval", "capabilities"):
            import urllib.request

            reference = ctx.run.path / "aperepel-cfe20b0-server.py"
            if not reference.exists():
                url = "https://raw.githubusercontent.com/aperepel/mlx-rerank/cfe20b0b0e2505240be91dbcf6e5575b8a8d7388/server.py"
                with urllib.request.urlopen(url, timeout=30) as response:
                    reference.write_bytes(response.read())
            compile(reference.read_text(), str(reference), "exec")
            extra = ["--rerank-reference", str(reference)]
        script = ctx.cand.path / "scripts/research/priorfix_runtime_parity.py"
        mode_args = ["--kind", kind]
        if kind == "diffusion-timing":
            script = ctx.cand.path / "scripts/research/priorfix_diffusion_timing.py"
            mode_args = []
        elif kind == "capabilities":
            script = ctx.cand.path / "scripts/research/priorfix_capabilities.py"
            mode_args = [
                "--model-root",
                ctx.env.get("EMBEDDING_MODEL_ROOT", "/Volumes/P5Plus/models"),
                "--reference",
                ctx.env.get(
                    "EMBEDDING_REFERENCE",
                    "/Volumes/P5Plus/yunshu-build/codex/priorfix/gemma-ref/ref.json",
                ),
            ]
        cell = Cell(
            "priorart",
            kind,
            [
                "env",
                f"PYTHONPATH={prefix}",
                "HF_HUB_OFFLINE=1",
                ctx.py,
                str(script),
                *mode_args,
                *extra,
                "--out",
                "{out}",
            ],
            # The floating two-runtime image pilot peaked at 57.3 (M5 gpuq RSS).
            mem_gb=64 if kind.startswith("diffusion") or kind == "capabilities" else 8,
            quiet=kind == "diffusion-timing",
            timeout_min=10,
            stall_min=5,
            priority=-1,
            device="m5",
        )
        results = ctx.exe.run_cells([cell])
        reasons += _failed_cells(results)
        if reasons:
            break
        rows = read_jsonl(results[kind].evidence)
        numbers[kind] = rows[-1]
        if not rows[-1].get("passed"):
            reasons.append(f"{kind} parity failed")
            break
    return _finish(ctx, StageResult("priorart", not reasons, reasons, numbers))


def stage_evals(ctx: Ctx) -> StageResult:
    """SDK shape + local engine route coverage; CPU probe tests run in preflight."""
    tree = ctx.tree("cand").path
    cell = Cell(
        "evals",
        "sdk-routes",
        [
            "env",
            f"PYTHONPATH={tree / 'python'}",
            "HF_HUB_OFFLINE=1",
            ctx.py,
            str(tree / "scripts/research/evals_verify.py"),
            "--model",
            ctx.model,
            "--src",
            str(tree / "python"),
            "--out",
            "{out}",
        ],
        mem_gb=6,
        timeout_min=10,
        stall_min=5,
        priority=-1,
        device="m5",
    )
    results = ctx.exe.run_cells([cell])
    reasons = _failed_cells(results)
    numbers = {}
    if not reasons:
        rows = read_jsonl(results["sdk-routes"].evidence)
        numbers = rows[-1]
        if not numbers.get("passed"):
            reasons.append("Evals SDK route smoke failed")
    return _finish(ctx, StageResult("evals", not reasons, reasons, numbers))


def stage_tavily(ctx: Ctx) -> StageResult:
    cells = [
        Cell(
            "tavily",
            arm,
            [
                "env",
                *[f"{key}={value}" for key, value in sorted(ctx.arm_env(arm).items())],
                "PYTHONPATH=" + str(ctx.tree(arm).path / "python"),
                ctx.py,
                str(ctx.cand.path / "scripts/research/tavily_probe.py"),
                "--src",
                str(ctx.tree(arm).path / "python"),
                "--model",
                ctx.model,
                "--out",
                "{out}",
                *(["--baseline"] if arm == "base" else []),
            ],
            mem_gb=ctx.mem_gb or 14,
            timeout_min=8,
            stall_min=4,
            validate=_websearch_valid,
            device="m5",
        )
        for arm in ("base", "cand")
    ]
    results = ctx.exe.run_cells(cells)
    reasons = _failed_cells(results)
    return _finish(
        ctx,
        StageResult(
            "tavily",
            not reasons,
            reasons,
            {
                key: read_jsonl(result.evidence) if result.evidence else []
                for key, result in results.items()
            },
        ),
    )


def _searchrank_valid(path):
    rows = read_jsonl(path)
    arms = {row.get("backend"): row for row in rows if "backend" in row}
    ok = bool(
        rows
        and rows[-1].get("complete") is True
        and all(
            arms.get(name, {}).get("status") == "ok"
            for name in ("cpu", "coreml_cpu_ne", "mlx")
        )
    )
    return ok, "All CPU/Core ML/MLX backends must finish with finite scores"


def stage_searchrank(ctx: Ctx) -> StageResult:
    interpreter = ctx.env.get("SEARCHRANK_PY", ctx.py)
    cell = Cell(
        "searchrank",
        "backends",
        [
            "env",
            "PYTHONPATH=" + str(ctx.cand.path / "python"),
            interpreter,
            str(ctx.cand.path / "scripts/research/searchrank_backends.py"),
            "--model",
            ctx.model,
            "--out",
            "{out}",
            "--cache",
            str(ctx.run.path / "coreml-cache"),
        ],
        mem_gb=4,
        timeout_min=10,
        stall_min=5,
        quiet=True,
        validate=_searchrank_valid,
        device="m5",
    )
    results = ctx.exe.run_cells([cell])
    reasons = _failed_cells(results)
    return _finish(
        ctx,
        StageResult(
            "searchrank",
            not reasons,
            reasons,
            {
                key: read_jsonl(result.evidence) if result.evidence else []
                for key, result in results.items()
            },
        ),
    )


def _deployment_valid(path):
    rows = read_jsonl(path)
    if (
        not rows
        or rows[-1].get("complete") is not True
        or rows[-1].get("passed") is not True
    ):
        return False, "deployment check missing, incomplete or failed"
    return True, ""


def stage_deployment(ctx: Ctx) -> StageResult:
    """One hour-long 32K+ agentic segment, then bounded desktop load."""
    results = {}
    for key, extra, timeout in [
        ("pilot", ["--pilot"], 10),
        *[
            (f"hour-{i}", ["--minutes", "60", "--seed", str(170 + i)], 85)
            for i in range(1, 2)
        ],
        ("resident-load", ["--pilot", "--resident-load-gib", "16"], 10),
    ]:
        cell = Cell(
            "deployment",
            key,
            [
                ctx.py,
                str(ctx.cand.path / "scripts/research/deploy27b_segment.py"),
                "--model",
                ctx.model,
                "--output",
                "{out}",
                *extra,
            ],
            mem_gb=64,
            timeout_min=timeout,
            stall_min=15,
            quiet=True,
            priority=0,
            retries=0,
            validate=_deployment_valid,
            device="m5",
        )
        result = ctx.exe.run_cells([cell])[key]
        results[key] = result
        if not result.ok:
            break
    reasons = _failed_cells(results)
    numbers = {
        k: read_jsonl(r.evidence)[-1] for k, r in results.items() if r.ok and r.evidence
    }
    return _finish(
        ctx,
        StageResult("deployment", not reasons and len(results) == 3, reasons, numbers),
    )


def stage_deployment_idle(ctx: Ctx) -> StageResult:
    """Short strict idle-return diagnostic before spending a full soak hour."""
    cell = Cell(
        "deployment-idle",
        "short",
        [
            ctx.py,
            str(ctx.cand.path / "scripts/research/deploy27b_segment.py"),
            "--model",
            ctx.model,
            "--output",
            "{out}",
            "--minutes",
            "15",
            "--seed",
            "17",
            "--diagnostics",
        ],
        mem_gb=64,
        timeout_min=25,
        stall_min=15,
        quiet=True,
        priority=0,
        retries=0,
        validate=_deployment_valid,
        device="m5",
    )
    result = ctx.exe.run_cells([cell])[cell.key]
    numbers = (
        read_jsonl(result.evidence)[-1]
        if result.evidence and result.evidence.exists()
        else {}
    )
    return _finish(
        ctx,
        StageResult(
            "deployment-idle", result.ok, [] if result.ok else [result.reason], numbers
        ),
    )


def stage_service_deploy(ctx: Ctx) -> StageResult:
    """An isolated installed old wheel is upgraded in place to the candidate wheel."""
    env = ctx.arm_env("cand")
    required = ("DEPLOY_SERVICE_PY", "DEPLOY_UPGRADE_WHEEL")
    if any(not env.get(k) for k in required):
        return _finish(
            ctx,
            StageResult(
                "service_deploy",
                False,
                ["missing isolated interpreter / candidate wheel"],
            ),
        )
    cell = Cell(
        "service_deploy",
        "launchd-upgrade",
        [
            ctx.py,
            str(ctx.cand.path / "scripts/research/deploy27b_service.py"),
            "--python",
            env["DEPLOY_SERVICE_PY"],
            "--wheel",
            env["DEPLOY_UPGRADE_WHEEL"],
            "--launch-method",
            env.get("DEPLOY_LAUNCH_METHOD", "bootstrap"),
            "--model",
            ctx.model,
            "--output",
            "{out}",
        ],
        mem_gb=8,
        timeout_min=12,
        stall_min=10,
        quiet=False,
        priority=0,
        retries=0,
        validate=_deployment_valid,
        device="m5",
    )
    result = ctx.exe.run_cells([cell])[cell.key]
    numbers = read_jsonl(result.evidence)[-1] if result.ok and result.evidence else {}
    return _finish(
        ctx,
        StageResult(
            "service_deploy", result.ok, [] if result.ok else [result.reason], numbers
        ),
    )


def _console_validate(path):
    rows = read_jsonl(path)
    if not rows or not rows[-1].get("complete") or rows[-1].get("failures"):
        return False, "console route probe incomplete or failed"
    required = {
        "console_registration_cancel",
        "console_host_latency",
        "stream_latency",
        "single_stream_latency",
        "console_backend_gaps",
        "history_restart",
    }
    checks = rows[-1].get("checks", {})
    # gpuq adds device / execution_device / remote_host to every record: require the
    # four checks, each PASS, rather than an exact key set.
    missing = sorted(k for k in required if checks.get(k) != "PASS")
    if missing:
        return False, "console route checks missing or failing: " + ", ".join(missing)
    return True, ""


def stage_console(ctx: Ctx) -> StageResult:
    """Single-node console API correctness on a pinned candidate; no timing verdict."""

    validate = _console_validate

    cell = Cell(
        "console",
        "cand",
        [
            ctx.py,
            str(ctx.cand.path / "scripts/research/consolefeat_routes.py"),
            "--model",
            ctx.model,
            "--src",
            str(ctx.cand.path / "python"),
            "--out",
            "{out}",
        ],
        mem_gb=12,
        timeout_min=10,
        quiet=False,
        validate=validate,
    )
    result = ctx.exe.run_cells([cell])["cand"]
    numbers = read_jsonl(result.evidence)[-1] if result.ok and result.evidence else {}
    return _finish(
        ctx,
        StageResult(
            "console", result.ok, [] if result.ok else [result.reason], numbers
        ),
    )


def _qwen4_mtp_valid(path):
    rows = read_jsonl(path)
    if not rows or rows[-1].get("complete") is not True:
        return False, "missing final Qwen4 complete record"
    final = rows[-1]
    checks = final.get("checks", [])
    expected = {f"spec-depth-{d}" for d in (2, 3, 4)} | {
        f"rollback-{k}" for k in (1, 2, 3, 4)
    }
    if (
        final.get("passed") is not True
        or final.get("dry_run")
        or final.get("device") != "m5"
        or final.get("engaged") != "qwen4-native"
        or {check.get("check") for check in checks} != expected
        or len(checks) != len(expected)
        or any(check.get("passed") is not True for check in checks)
    ):
        return False, "missing or failed native Qwen4 identity/rollback evidence"
    return True, ""


def stage_qwen4_mtp(ctx: Ctx) -> StageResult:
    """Tiny native HC/QSA/GDN parity before any full checkpoint download."""
    tree = ctx.cand.path
    cell = Cell(
        "qwen4_mtp",
        "tiny-native",
        [
            "env",
            f"PYTHONPATH={tree / 'python'}",
            ctx.py,
            str(tree / "scripts/research/qwen4_mtp_probe.py"),
            "--out",
            "{out}",
        ],
        mem_gb=3,
        timeout_min=8,
        priority=-1,
        device="m5",
        retries=0,
        validate=_qwen4_mtp_valid,
    )
    results = ctx.exe.run_cells([cell])
    reasons = _failed_cells(results)
    numbers = {}
    if not reasons:
        numbers = read_jsonl(results["tiny-native"].evidence)[-1]
        if not numbers.get("passed") or numbers.get("dry_run"):
            reasons.append("Qwen4 native tiny identity/rollback failed")
    return _finish(ctx, StageResult("qwen4_mtp", not reasons, reasons, numbers))


def stage_respfeat(ctx: Ctx) -> StageResult:
    """One bounded M5 tiny server covers client-executed tools and transports."""
    import json

    tree_sha = subprocess.check_output(
        ["git", "-C", str(ctx.cand.path), "rev-parse", "HEAD^{tree}"], text=True
    ).strip()
    argv = [
        ctx.py,
        str(ctx.cand.path / "scripts/research/respfeat_routes.py"),
        "--model",
        ctx.model,
        "--tree-sha",
        tree_sha,
        "--device",
        "m5",
        "--out",
        "{out}",
    ]
    if ctx.cand_env.get("RESPFEAT_EXTRA_PYTHONPATH"):
        argv += ["--extra-pythonpath", ctx.cand_env["RESPFEAT_EXTRA_PYTHONPATH"]]

    def valid(path):
        from scripts.research.respfeat_routes import judge

        try:
            return judge(json.loads(path.read_text()))
        except (OSError, ValueError) as exc:
            return False, str(exc)

    cell = Cell(
        "respfeat",
        "tiny-routes",
        argv,
        mem_gb=8,
        timeout_min=10,
        validate=valid,
        device="m5",
        cwd=ctx.cand.path,
        retries=0,
    )
    result = ctx.exe.run_cells([cell])[cell.key]
    evidence = json.loads(result.evidence.read_text()) if result.evidence else {}
    return _finish(
        ctx,
        StageResult(
            "respfeat",
            result.ok,
            [] if result.ok else [result.reason],
            {"device": "m5", "candidate_commit": ctx.cand.key, "evidence": evidence},
            [result.job],
        ),
    )


def stage_telemetry(ctx: Ctx, *, pilot: bool = False) -> StageResult:
    """Unprivileged sensor plausibility + request receipt on the pinned candidate."""

    def validate(path):
        rows = read_jsonl(path)
        if not rows or rows[-1].get("complete") is not True:
            return False, "telemetry probe incomplete"
        summary = rows[-1].get("summary", {})
        if (
            not summary.get("gpu_peak_watts")
            or not summary.get("gpu_mhz_max")
            or not summary.get("die_max_c")
        ):
            return False, "missing power, frequency or temperature evidence"
        return True, ""

    name = "telemetry-tiny" if pilot else "telemetry"
    model = "/Volumes/P5Plus/models/Qwen3.5-0.8B-MLX-bf16" if pilot else ctx.model
    big = False if pilot else ctx.big
    cell = Cell(
        name,
        "cand",
        [
            "env",
            f"TFB_YUNSHU_SRC={ctx.cand.path / 'python'}",
            f"TFB_OUT={ctx.run.path / 'tfb' / name}",
            ctx.py,
            str(ctx.cand.path / "scripts/research/telemetry_probe.py"),
            "--model",
            model,
            "--draft",
            "mtp" if big else "off",
            "--tokens",
            "512" if big else "2048",
            "--out",
            "{out}",
        ],
        mem_gb=14 if pilot else ctx.mem_gb,
        timeout_min=10,
        quiet=False,
        validate=validate,
    )
    result = ctx.exe.run_cells([cell])["cand"]
    numbers = (
        read_jsonl(result.evidence)[-1].get("summary", {})
        if result.ok and result.evidence
        else {}
    )
    return _finish(
        ctx,
        StageResult(name, result.ok, [] if result.ok else [result.reason], numbers),
    )


def _lane_bandwidth_valid(path: Path) -> tuple[bool, str]:
    import math

    rows = read_jsonl(path)
    if not rows or rows[-1].get("complete") is not True:
        return False, "missing final complete record"
    cells = [row for row in rows if row.get("phase") == "timing"]
    if {row.get("kind") for row in cells} != {"target", "draft"}:
        return False, "missing target or draft timings"
    groups = {}
    for row in cells:
        if any(
            not isinstance(row.get(key), (int, float))
            or not math.isfinite(row[key])
            or row[key] <= 0
            for key in ("ms", "gbps", "bytes")
        ):
            return False, "invalid timing or traffic"
        key = (row.get("kind"), row.get("name"), row.get("bits"))
        groups.setdefault(key, set()).add(row.get("rows"))
    if any(counts != {1, 8, 16, 17, 32} for counts in groups.values()):
        return False, "missing row-count coverage"
    return True, ""


def stage_jump_forward(ctx: Ctx) -> StageResult:
    """Paired JSON-schema identity and client decode rate; generic rounding stays opt-in."""
    from scripts.research.probe_jump_forward import validate_records

    name = "jump_forward"
    reps = max(1, int(ctx.suite.get("reps", 3)))
    cell = Cell(
        name,
        "paired",
        [
            ctx.py,
            str(ctx.cand.path / "scripts/research/probe_jump_forward.py"),
            "--base-src",
            str(ctx.base.path / "python"),
            "--cand-src",
            str(ctx.cand.path / "python"),
            "--model",
            ctx.model,
            "--reps",
            str(reps),
            "--out",
            "{out}",
        ],
        quiet=True,
        mem_gb=ctx.mem_gb,
        timeout_min=30,
        cwd=ctx.cand.path,
        validate=lambda path: validate_records(read_jsonl(path), reps),
    )
    results = ctx.exe.run_cells([cell])
    reasons = _failed_cells(results)
    result = results.get("paired")
    numbers = {}
    if result and result.ok and result.evidence:
        rows = read_jsonl(result.evidence)
        valid, reason = validate_records(rows, reps)
        if not valid:
            reasons.append(reason)
        else:
            numbers = rows[-1]
    else:
        reasons.append("missing paired JSON-schema evidence")
    return _finish(ctx, StageResult(name, not reasons, reasons, numbers))


def _round_golden_valid(path: Path) -> tuple[bool, str]:
    from scripts.research.round_driver_golden import validate

    try:
        validate(json.loads(path.read_text()))
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        return False, str(exc)
    return True, ""


def stage_round_golden(ctx: Ctx) -> StageResult:
    """M0 candidate receipts: tiny first, then the selected real checkpoint."""
    from scripts.research.round_driver_golden import LAYERS, execution_records, validate

    layer = ctx.env.get("M0_LAYER", "qwen3_5")
    if layer not in LAYERS:
        return _finish(ctx, StageResult("round-golden", False, ["unknown M0_LAYER"]))
    scratch = ctx.run.path / "round-golden-home"
    (scratch / "tmp").mkdir(parents=True, exist_ok=True)
    checkpoint_mem = float(ctx.env.get("M0_CHECKPOINT_MEM_GB", 80))
    results = {}
    for kind in ("tiny", "checkpoint"):
        if (
            layer == "generic"
            or ctx.env.get("M0_TINY_ONLY") == "1"
            or (getattr(ctx, "suite", None) or {}).get("round_golden_tiny_only")
        ) and kind == "checkpoint":
            continue
        cmd = [
            "env",
            f"HOME={scratch}",
            f"XDG_CACHE_HOME={scratch / 'cache'}",
            f"TMPDIR={scratch / 'tmp'}",
            "PYTHONDONTWRITEBYTECODE=1",
            f"PYTHONPATH={ctx.cand.path / 'python'}:{ctx.cand.path}",
            ctx.py,
            str(ctx.cand.path / "scripts/research/round_driver_golden.py"),
            "--layer",
            layer,
            "--device",
            "cpu" if layer == "generic" else "gpu",
            "--out",
            "{out}",
        ]
        if kind == "checkpoint":
            cmd += ["--model", ctx.model]
        if ctx.env.get("M0_REFERENCE_DIR"):
            reference = Path(ctx.env["M0_REFERENCE_DIR"]) / f"{layer}-{kind}.jsonl"
            if not reference.is_file():
                return _finish(
                    ctx,
                    StageResult(
                        "round-golden", False, [f"missing reference {reference}"]
                    ),
                )
            cmd += ["--reference", str(reference)]
        cell = Cell(
            "round-golden",
            kind,
            cmd,
            quiet=False,
            mem_gb=checkpoint_mem if kind == "checkpoint" else 4,
            timeout_min=5 if kind == "tiny" else 15,
            cwd=ctx.cand.path,
            validate=_round_golden_valid,
        )
        result = ctx.exe.run_cells([cell])
        if kind not in result:
            return _finish(
                ctx,
                StageResult("round-golden", False, [f"missing {kind} cell evidence"]),
            )
        results.update(result)
        if _failed_cells(results):
            break
    reasons = _failed_cells(results)
    numbers = {}
    for key, result in results.items():
        if result.ok and result.evidence:
            receipt = json.loads(result.evidence.read_text())
            payload = validate(receipt)
            execution = execution_records(receipt)
            cells = payload["cells"] + payload["spec_cells"] + payload["cache_cells"]
            numbers[key] = dict(
                sha256=receipt["sha256"],
                cells=len(cells),
                tokens=sum(len(row) for cell in cells for row in cell["rows"]),
                drafted=sum(run["drafted"] for run in execution),
                hits=sum(sum(cell["hits"]) for cell in payload["cache_cells"]),
                replays=sum(cell.get("replayed", 0) for cell in payload["cache_cells"]),
                int8_checks=len(payload["int8_reference"]),
            )
    return _finish(ctx, StageResult("round-golden", not reasons, reasons, numbers))


def stage_ngram(ctx: Ctx) -> StageResult:
    """n-gram speculation off vs on (candidate tree): engagement, window guarantee, decode rate."""
    from scripts.research.probe_ngram import validate_records

    name = "ngram"
    reps = max(1, int(ctx.suite.get("reps", 3)))
    expect = str(ctx.suite.get("ngram_expect", "engaged"))
    cell = Cell(
        name,
        "paired",
        [
            ctx.py,
            str(ctx.cand.path / "scripts/research/probe_ngram.py"),
            "--src",
            str(ctx.cand.path),
            "--model",
            ctx.model,
            "--expect",
            expect,
            "--reps",
            str(reps),
            "--out",
            "{out}",
        ],
        quiet=True,
        mem_gb=ctx.mem_gb,
        timeout_min=30,
        cwd=ctx.cand.path,
        validate=lambda path: validate_records(read_jsonl(path), reps, expect),
    )
    results = ctx.exe.run_cells([cell])
    reasons = _failed_cells(results)
    result = results.get("paired")
    numbers = {}
    if result and result.ok and result.evidence:
        rows = read_jsonl(result.evidence)
        valid, reason = validate_records(rows, reps, expect)
        if not valid:
            reasons.append(reason)
        else:
            numbers = rows[-1]
    else:
        reasons.append("missing paired n-gram evidence")
    return _finish(ctx, StageResult(name, not reasons, reasons, numbers))


def stage_lane_bandwidth(ctx: Ctx) -> StageResult:
    """Candidate-only in-graph projection bandwidth; no end-to-end speed verdict."""
    name = "lane_bandwidth"
    script = ctx.cand.path / "scripts/research/probe_lane_bandwidth.py"
    draft = ctx.env.get("YUNSHU_VLM_DRAFT") or default_drafter(ctx.model)
    if draft == "mtp" or not Path(draft).is_dir():
        # the probe needs a drafter directory; a target that drafts with its own MTP head has none
        return _finish(
            ctx,
            StageResult(
                name,
                False,
                [
                    f"no drafter directory for {ctx.model_name}: lane bandwidth probes a DFlash "
                    f"drafter (got {draft!r}); this target drafts with its MTP head"
                ],
            ),
        )
    cell = Cell(
        name,
        "cand",
        [
            "env",
            f"PYTHONPATH={ctx.cand.path / 'python'}",
            ctx.py,
            str(script),
            "--target",
            ctx.model,
            "--draft",
            draft,
            "--out",
            "{out}",
            "--serial",
            "--whole-forward",
        ],
        quiet=True,
        mem_gb=24,
        timeout_min=8,
        cwd=ctx.cand.path,
        validate=_lane_bandwidth_valid,
    )
    results = ctx.exe.run_cells([cell])
    reasons = _failed_cells(results)
    numbers = {
        "scope": "useful weight+scale bytes / single-eval graph latency; not DRAM counters or end-to-end verdict"
    }
    result = results.get("cand")
    if result and result.ok and result.evidence:
        numbers["timing_cells"] = sum(
            row.get("phase") == "timing" for row in read_jsonl(result.evidence)
        )
    return _finish(ctx, StageResult(name, not reasons, reasons, numbers))


def _cand_env_flags(ctx: Ctx) -> list[str]:
    """``--cand-env`` flags so a candidate-only server env reaches phaseb_conc's cand arm."""
    return [x for k, v in ctx.cand_env.items() for x in ("--cand-env", f"{k}={v}")]


def stage_phaseb(ctx: Ctx, *, speed: bool = False) -> StageResult:
    """Agent-shaped 1/2/4-row drafting and stagger, matched against solo."""
    from scripts.research.phaseb_conc import speed_verdict, validate_records

    name = "phaseb-speed" if speed else "phaseb-identity"
    reps = max(3, int(ctx.suite.get("reps", 3))) if speed else 1
    contexts = ctx.suite.get("phaseb_ctx_tokens", [4096, 20480, 32768])
    arms = ctx.suite.get(
        "phaseb_arms", ["base", "cand"] if speed else ["base", "cand", "off"]
    )
    scenarios = ctx.suite.get(
        "phaseb_scenarios", ["solo", "burst2", "burst4", "stagger"]
    )
    shapes = ctx.suite.get(
        "phaseb_shapes",
        ["greedy", "seeded", "agent"] if speed else ["greedy", "seeded"],
    )
    cells = []
    for ntok in contexts:
        for rep in range(reps):
            for scen in scenarios:
                cells.append(
                    Cell(
                        name,
                        f"c{ntok}-r{rep}-{scen}",
                        [
                            ctx.py,
                            str(REPO / "scripts/research/phaseb_conc.py"),
                            "--base-src",
                            str(ctx.base.path / "python"),
                            "--cand-src",
                            str(ctx.cand.path / "python"),
                            "--model",
                            ctx.model,
                            "--mode",
                            "speed" if speed else "identity",
                            "--ctx-tokens",
                            str(ntok),
                            "--rep",
                            str(rep),
                            "--tokens",
                            str(ctx.suite.get("phaseb_tokens", 1500 if speed else 256)),
                            *_cand_env_flags(ctx),
                            "--arms",
                            *arms,
                            "--scenarios",
                            scen,
                            "--shapes",
                            *shapes,
                            "--out",
                            "{out}",
                        ],
                        mem_gb=ctx.mem_gb,
                        timeout_min=120,
                        stall_min=20,
                        quiet=speed,
                        validate=lambda path, scen=scen: validate_records(
                            read_jsonl(path),
                            arms=arms,
                            scenarios=(scen,),
                            shapes=shapes,
                        ),
                    )
                )
    results = ctx.exe.run_cells(cells)
    reasons = _failed_cells(results)
    if set(results) != {cell.key for cell in cells}:
        reasons.append("Phase B cells did not all complete")
    rows = []
    for result in results.values():
        if result.ok and result.evidence:
            rows.extend(read_jsonl(result.evidence))
    numbers = {"cells": rows}
    if speed and not reasons:
        failures, comparisons = speed_verdict(
            rows, reps, float(ctx.suite.get("speed_tol_pct", 2.0)) / 100
        )
        reasons.extend(failures)
        numbers["comparisons"] = comparisons
    return _finish(ctx, StageResult(name, not reasons, reasons, numbers))


# ── k. kld: teacher-forced KL divergence of base and candidate against a reference ──
def _kld_cell(
    ctx: Ctx,
    arm: str,
    tree: str,
    key: str,
    directory: Path,
    shard: str,
    env: dict,
    mem_gb: float,
    steps: int = 0,
):
    """One capture job: the windows of ``shard`` for ``arm`` ("base"/"cand"/"ref") from ``tree``'s engine."""
    src = ctx.tree(tree)
    tfb_out = ctx.run.path / "tfb" / f"kld.{key}"
    return Cell(
        "kld",
        key,
        [
            "env",
            f"PYTHONPATH={src.path / 'python'}:{REPO / 'scripts'}",
            f"TFB_YUNSHU_SRC={src.path / 'python'}",
            f"TFB_OUT={tfb_out}",
            f"TFB_PORT_LAST={PORT_LAST}",
            "TFB_WORK=/Volumes/P5Plus/yunshu-build/tfnew",
            src.python(ctx.py),
            "-m",
            "verify.kld.capture",
            "run",
            "--arm",
            arm,
            "--model",
            ctx.model,
            "--cache-dir",
            str(directory),
            "--shard",
            shard,
            *_env_flags(env),
            *(["--decode-steps", str(steps)] if steps else []),
            "--out",
            "{out}",
        ],
        mem_gb=mem_gb,
        timeout_min=int(ctx.suite.get("kld_timeout_min", 25)),
        stall_min=12,
    )


def _kld_decode_steps(suite: dict) -> int:
    """T=1 teacher-forced decode steps per window of the ``kld_decode`` stage; ``kld_decode`` sets it (default 128)."""
    v = suite.get("kld_decode")
    return 128 if not v or v is True else int(v)


def stage_kld(ctx: Ctx, decode: bool = False) -> StageResult:
    """Prefill KLD, or with ``decode`` the teacher-forced decode-path KLD (stage name ``kld_decode``)."""
    stage_name = "kld_decode" if decode else "kld"
    from .kld import corpus
    from .kld import stage as kld

    steps = _kld_decode_steps(ctx.suite) if decode else 0
    # detect_arch imports yunshu_engine; the yv controller runs without the repo's python/ on
    # sys.path (only the capture jobs get a tree's PYTHONPATH), so every kld stage raised
    # ModuleNotFoundError at this check (2026-11-10, deps-fix-16 INFRA_ERROR).
    import sys

    from .kld.capture import detect_arch

    if str(REPO / "python") not in sys.path:
        sys.path.insert(0, str(REPO / "python"))
    try:
        detect_arch(ctx.model, decode=decode)
    except RuntimeError as e:
        # No capture hooks for this family: say so in the verdict instead of burning a GPU
        # job that fails at load. Cross-path accuracy then rests on smoke/identity/apc.
        # An excused identity change needs the reference check; the arch-free decode capture
        # (kld_decode, which this run also carries) is that check when prefill has no hooks.
        decode_judges = (
            not decode
            and "kld_decode" in ctx.suite.get("stages", [])
            and detect_arch(ctx.model, decode=True) == "generic"
        )
        return _finish(
            ctx,
            StageResult(
                stage_name,
                decode_judges or not ctx.suite.get("arith_change_ok"),
                [f"n/a: {e}" + ("; kld_decode judges" if decode_judges else "")],
                numbers={"applicable": False},
            ),
        )
    manifest = corpus.load_manifest()
    corpus.load_texts()  # fails closed when the text under /Volumes/P5Plus is missing or altered
    ident = checkpoint_identity(ctx.model)
    arms = {
        "base": ("base", ctx.arm_env("base"), ctx.base),
        "cand": ("cand", ctx.arm_env("cand"), ctx.cand),
        # the reference always runs the base source tree with fp32 attention (independent of the candidate)
        "ref": (
            "base",
            ctx.arm_env("base", {"KLD_MODE": "ref-fp32-attention-v3"}),
            ctx.base,
        ),
    }
    dirs = {
        name: kld.cache_dir(
            kld.cache_key(
                name,
                src.key,
                ident,
                env,
                manifest["corpus_sha"],
                f"decode{steps}" if steps else "prefill",
            )
        )
        for name, (_t, env, src) in arms.items()
    }
    n_ref = int(ctx.suite.get("kld_ref_shards", 2))
    cells = []
    for name, (tree, env, _src) in arms.items():
        gone = kld.missing_windows(dirs[name], manifest)
        if not gone:
            ctx.log(f"kld/{name}: cache complete ({dirs[name].name})")
            continue
        shards = n_ref if name == "ref" else 1
        env = {k: v for k, v in env.items() if k != "KLD_MODE"}
        for k in range(shards):
            cells.append(
                _kld_cell(
                    ctx,
                    name,
                    tree,
                    f"{'dec-' if steps else ''}{name}-{k}of{shards}",
                    dirs[name],
                    f"{k}/{shards}",
                    env,
                    ctx.mem_gb,
                    steps,
                )
            )
    reasons: list = []
    if cells:
        res = ctx.exe.run_cells(cells)
        reasons += _failed_cells(res)
    numbers: dict = {
        "cache": {n: d.name for n, d in dirs.items()},
        "corpus_sha": manifest["corpus_sha"],
        "mode": f"decode (T=1, {steps} teacher-forced steps)" if steps else "prefill",
    }
    if not reasons:
        argv = [ctx.py, "-m", "verify.kld.analyze"] + [
            x for n in ("ref", "base", "cand") for x in (f"--{n}", str(dirs[n]))
        ]
        if steps:
            argv += ["--decode-steps", str(steps)]
        for flag, key in (("--eps", "kld_eps"), ("--top1-noise", "kld_top1_noise")):
            if key in ctx.suite:
                argv += [flag, str(ctx.suite[key])]
        proc = subprocess.run(
            argv,
            cwd=str(REPO),
            env=dict(os.environ, PYTHONPATH=str(REPO / "scripts")),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:  # incomplete or malformed windows fail closed
            reasons.append(
                "kld analysis failed: "
                + (proc.stderr.strip().splitlines() or ["?"])[-1]
            )
        else:
            result = json.loads(proc.stdout.strip().splitlines()[-1])
            numbers.update(
                {k: v for k, v in result.items() if k not in ("passed", "reasons")}
            )
            reasons += result["reasons"]
    return _finish(ctx, StageResult(stage_name, not reasons, reasons, numbers))


STAGE_FUNCS = {
    "phaseb-identity": stage_phaseb,
    "phaseb-speed": lambda ctx: stage_phaseb(ctx, speed=True),
    "lane_bandwidth": stage_lane_bandwidth,
    "jump_forward": stage_jump_forward,
    "round-golden": stage_round_golden,
    "ngram": stage_ngram,
    "ssd_ttft": stage_ssd_ttft,
    "ssd_ttft_profile": lambda ctx: stage_ttft_profile(ctx, ssd=True),
    "ttft_profile": stage_ttft_profile,
    "snapshot": stage_snapshot,
    "console": stage_console,
    "deployment": stage_deployment,
    "deployment-idle": stage_deployment_idle,
    "service_deploy": stage_service_deploy,
    "telemetry": stage_telemetry,
    "telemetry-tiny": lambda ctx: stage_telemetry(ctx, pilot=True),
    "qwen4_mtp": stage_qwen4_mtp,
    "respfeat": stage_respfeat,
    "priorart": stage_priorart,
    "embedding": stage_embedding,
    "evals": stage_evals,
    "websearch": stage_websearch,
    "tavily": stage_tavily,
    "searchrank": stage_searchrank,
    "rerank": stage_rerank,
    "preflight": stage_preflight,
    "round_profile": stage_round_profile,
    "probe": stage_probe,
    "smoke": stage_smoke,
    "toolparse": stage_toolparse,
    "client_compat": stage_client_compat,
    "identity": stage_identity,
    "apc": stage_apc,
    "quality": stage_quality,
    "kld": stage_kld,
    "kld_decode": lambda ctx: stage_kld(ctx, decode=True),
    "speed": stage_speed,
    "memory": stage_memory,
    "longqa": stage_longqa,
    "conc": stage_conc,
    "multimodal": stage_multimodal,
    "modelprobe": stage_modelprobe,
}
