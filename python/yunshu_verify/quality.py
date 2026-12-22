"""``yunshu-verify quality <model> --base REF --cand REF``: the quality gate (user decision 2026-12-05; bit identity is no longer a gate).

A change ships when it does not lower quality on ANY serving path. Quality is measured per scored token against a high-precision reference
(teacher-forced KLD(ref || arm), regret of the true next token, top-1 agreement), the candidate is compared with the base on the same tokens
(block bootstrap, paired), and the verdict compares the result with the envelope that arithmetic-only variants of the base produce. The method
and its derivation are in docs/guides/VERIFICATION.md ("Quality gate") and the statistics in ``scripts/kldcap/qstats.py``.

Paths (each is a category; every one must pass): prefill, decode, rows (concurrent rows), chunk (prefill chunking), long_prefill / long_decode
(17K and 65K windows), spec (verify windows of T > 1 against an oracle draft), apc_prefill / apc_decode (the continuation after a prefix-cache
restore). Reference: the BASE tree's engine with dense fp32 attention and an exact fp32 GatedDeltaNet recurrence, every window cold.

    yunshu-verify quality MODEL --base REF --cand REF            the verdict (PASS 0 / FAIL 1 / INCONCLUSIVE 2 / jobs still pending 3)
    yunshu-verify quality MODEL --base REF --calibrate           capture the neutral arms and derive the critical value for (model, corpus)
    yunshu-verify quality MODEL --base REF --controls            positive and negative controls: the detection power

Captures are cached per (source key, checkpoint, runtime, corpus, plan, arm mode), so a warm candidate costs only its own jobs. The plan
fingerprint is the qplan source: editing the plan (a STEPS count, a window) invalidates every stale capture instead of judging arms that
scored different tokens. Fail closed: a
missing record, a failed job, a path that did not engage, or a missing calibration is INCONCLUSIVE, never PASS.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import REPO_ROOT, abkld, diffrun, paths, refcache
from .abrun import Arm, resolve_arm
from .gpuq import Gpuq, InfraError

TOOL_VERSION = "1"
ROOT = paths.KLD_CACHE / "qgate"
ANNOTATIONS = (
    "device",
    "execution_device",
    "remote_host",
)  # gpuq stamps every dict of a job's JSON output with where it ran
EXIT = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2, "PENDING": 3}
RANK = {"PASS": 0, "INCONCLUSIVE": 1, "FAIL": 2}
SERVERS = ("A", "B", "C", "D", "E", "F")
REF_SHARDS = 5
JOB_TIMEOUT_MIN = 20

# Arithmetic-only variants of the base: (name, arm mode, extra settings, paths it cannot move). Each is equal quality by construction (another
# split of the same reduction, another chunking, another kernel of the same arithmetic); a path outside ``affects`` is declared equal to the base.
NEUTRAL: tuple[tuple[Any, ...], ...] = (
    (
        "n-ragged64",
        "n-ragged=64",
        {},
        ("prefill", "chunk", "long_prefill", "apc_prefill"),
    ),
    (
        "n-ragged256",
        "n-ragged=256",
        {},
        ("prefill", "chunk", "long_prefill", "apc_prefill"),
    ),
    ("n-lanesk1", "n-lanesk=1", {}, ()),
    ("n-lanesk4", "n-lanesk=4", {}, ()),
    ("n-prefill-stock", "base", {"YUNSHU_PREFILL_ATTENTION": "stock"}, ()),
    ("n-prefill-lanemm", "base", {"YUNSHU_PREFILL_MATMUL": "lane"}, ()),
    ("n-lanesk2", "n-lanesk=2", {}, ()),
    ("n-lanesk8", "n-lanesk=8", {}, ()),
    ("n-qsa-dense", "base", {"YUNSHU_QSA_SPARSE_PREFILL": "0"}, ()),
)
ENGINE_CONTROLS: tuple[tuple[Any, ...], ...] = (
    ("c-eps", "c-eps=1e-3", {}),
    ("c-layer", "c-layer=3", {}),
)
OUTPUT_CONTROLS = ("scale0985", "scale995", "scale97", "tiesrev", "tiesgrid")
CONTROL_HOST = "n-lanesk4"  # the neutral arm whose forward also carries the output-side controls (a control with arithmetic noise of its own)


LONG_APC = {  # path -> (request group, server) of the long APC cells (restored prefix past the shared-prefix threshold)
    "apc_long_prefill": ("apclong", "D"),
    "apc_long_decode": ("apclong", "D"),
    "apc_ssd_prefill": ("apcssd", "E"),
    "apc_ssd_decode": ("apcssd", "E"),
    "apc_shared_decode": ("apcshare", "F"),
}
LONG_KINDS = tuple(k for k, _ in dict.fromkeys(LONG_APC.values()))


def model_dir(spec: str) -> Path:
    p = Path(spec)
    if p.is_dir():
        return p
    for root in paths.MODEL_ROOTS:
        for q in (Path(root) / spec, *Path(root).glob(f"*/{spec}")):
            if q.is_dir():
                return q
    raise InfraError(f"no such model directory: {spec}")


def mem_gb(model: Path) -> float:
    gib = sum(f.stat().st_size for f in model.glob("*.safetensors")) / 2**30
    return float(int(gib * 1.2 + 14) + 1)


@dataclass
class Ctx:
    model: Path
    ident: str
    corpus_sha: str
    gq: Gpuq
    mem: float
    priority: int = 1
    timeout: float = JOB_TIMEOUT_MIN
    ref_shards: int = REF_SHARDS
    plan_sha: str = (
        ""  # fingerprint of the qplan source; part of every run id (see run())
    )
    label: str = "quality"  # prefix of the capture jobs' gpuq labels
    jobs: dict = field(default_factory=dict)  # job id -> description


@dataclass
class ArmSpec:
    name: str
    arm: Arm
    mode: str = "base"
    env: dict = field(default_factory=dict)
    variants: tuple = ("id",)
    skip: tuple = ()  # paths not captured (declared equal to the base)
    suffix: str = ""  # a directory of its own beside the arm's (``untraced``)

    def key(self, ctx: Ctx) -> str:
        blob = json.dumps(
            [
                TOOL_VERSION,
                self.arm.key,
                ctx.ident,
                refcache.runtime_id(self.arm.python),
                self.mode,
                sorted(self.env.items()),
                ctx.corpus_sha,
                ctx.plan_sha,
            ]
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:20]

    def dir(self, ctx: Ctx) -> Path:
        return ROOT / (self.key(ctx) + self.suffix)


# ---- jobs ---------------------------------------------------------------------------------------------------------------------------


def _argv(
    ctx: Ctx, spec: ArmSpec, server: str, out: Path, extra: list[str]
) -> list[str]:
    argv = [
        "env",
        f"PYTHONPATH={REPO_ROOT / 'python'}:{REPO_ROOT / 'scripts'}",
        sys.executable,
        "-m",
        "kldcap.qrun",
        "--arm",
        spec.name,
        "--model",
        str(ctx.model),
        "--tree",
        str(spec.arm.path),
        "--out",
        str(out),
        "--server",
        server,
        "--mode",
        spec.mode,
        "--variants",
        ",".join(spec.variants),
    ]
    if spec.arm.python:
        argv += ["--python", spec.arm.python]
    for k, v in sorted(spec.env.items()):
        argv += ["--env", f"{k}={v}"]
    return [*argv, *extra]


def _done(
    out: Path,
    server: str,
    shard: str,
    variants: tuple,
    kinds: tuple | None = None,
    full: bool = True,
) -> bool:
    """A finished capture covers the request: its variants, and (when ``kinds`` names a subset of the server's paths) those kinds.
    A marker without ``kinds`` (written before they were recorded) came from a full-server run: it covers a request for all of the
    server's paths (``full``) and no subset, as before."""
    f = out / f"_done.{server}.{shard}.json"
    if not f.is_file():
        return False
    d = json.loads(f.read_text())
    if not set(variants) <= set(d.get("variants", ["id"])):
        return False
    if kinds is None:
        return True
    if "kinds" not in d:
        return full
    return set(kinds) <= set(d["kinds"])


def queued(gq: Gpuq, label: str) -> str | None:
    """The id of a job with this label that is still queued or running (a rerun must not queue a second copy of a capture)."""
    from .gpuq import TERMINAL

    for f in sorted(gq.jobs_dir.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if d.get("label") == label and d.get("state") not in TERMINAL:
            found: str | None = d.get("id")
            return found
    return None


BESIDE_PRODUCTION_GB = 32.0


def submit_once(
    ctx: Ctx, label: str, what: str, argv: list[str], timeout: float
) -> None:
    jid = queued(ctx.gq, label)
    if jid:
        print(f"{what}: already queued {jid}", flush=True)
    else:
        jid = ctx.gq.submit(
            label,
            argv,
            timeout_min=timeout,
            mem_gb=ctx.mem,
            stall_min=10,
            priority=ctx.priority,
            cwd=REPO_ROOT,
            # teacher-forced logits do not depend on timing: captures run beside production (user 2026-12-11:
            # only speed measurements wait for an idle server) when they are small enough to fit beside it. 12-20 19:26 and
            # 19:35: 54 GB Qwen4 captures beside an 812K-token production turn ran the host out of Metal memory and failed the
            # user's turn twice, so a capture above BESIDE_PRODUCTION_GB waits for an idle server or a lead window.
            serving_ok=ctx.mem <= BESIDE_PRODUCTION_GB,
        )
        print(f"{what}: submitted {jid}", flush=True)
    ctx.jobs[jid] = what


def ensure(ctx: Ctx, spec: ArmSpec, only: tuple = ()) -> None:
    """Submit the capture jobs this arm still needs (idempotent: a finished server is not queued again)."""
    _, qplan, _ = _modules()
    base = spec.dir(ctx)
    for server in SERVERS:
        kinds = [
            p
            for p in qplan.GROUPS[server]
            if p not in spec.skip and (not only or p in only)
        ]
        if not kinds:
            continue
        out = base / server
        if _done(out, server, "0of1", spec.variants, tuple(kinds), full=not only):
            continue
        label = f"{ctx.label}-{spec.name}-{server}-{base.name[:6]}-{ctx.model.name}"[
            :60
        ]
        extra = ["--paths", ",".join(kinds)]
        submit_once(
            ctx,
            label,
            f"{spec.name}/{server}",
            _argv(ctx, spec, server, out, extra),
            ctx.timeout,
        )


TRACED = ".ran"


def untraced(ctx: Ctx, spec: ArmSpec, only: tuple = ()) -> list[str]:
    """The servers whose finished capture in the arm's directory has no record of what it ran (``_ran.json``: captures of an older tool). A
    candidate with one is captured beside it, in ``<key>.ran``: the directory may be another verdict's base, so it is never touched. Asked of
    the trace itself, not of the ``_done`` marker: an older tool's job on the same directory finds the records and rewrites the marker."""
    from kldcap import qplan, ran

    out = []
    for server in SERVERS:
        kinds = {
            p
            for p in qplan.GROUPS[server]
            if p not in spec.skip and (not only or p in only)
        }
        d = spec.dir(ctx) / server
        if (
            kinds
            and any(d.glob("_done.*.json"))
            and not kinds <= set(ran.load(d / ran.FILE))
        ):
            out.append(server)
    return out


def ensure_ref(ctx: Ctx, base: Arm) -> Path:
    spec = ArmSpec("ref", base)
    root = (
        ROOT
        / hashlib.sha256(
            json.dumps(
                [
                    TOOL_VERSION,
                    "ref",
                    base.key,
                    ctx.ident,
                    refcache.runtime_id(base.python),
                    ctx.corpus_sha,
                    ctx.ref_shards,
                    ctx.plan_sha,
                ]
            ).encode()
        ).hexdigest()[:20]
    )
    for k in range(ctx.ref_shards):
        out = root / f"ref{k}"
        shard = f"{k}of{ctx.ref_shards}"
        if _done(out, "ref", shard, ("id",)):
            continue
        label = f"{ctx.label}-ref{k}-{root.name[:6]}-{ctx.model.name}"[:60]
        extra = ["--shard", f"{k}/{ctx.ref_shards}"]
        # the last shard is the 65K window alone: its attention cost grows with the square of the window and it cannot be split
        timeout = ctx.timeout * (1.75 if k == ctx.ref_shards - 1 else 1)
        submit_once(
            ctx, label, f"ref/{shard}", _argv(ctx, spec, "ref", out, extra), timeout
        )
    return root


def _job_index(gq: Gpuq) -> dict[str, dict]:
    """{--out directory of a capture job: its (last finished) gpuq record}, from the queue's job files."""
    index: dict[str, dict] = {}
    for f in sorted(gq.jobs_dir.glob("*quality*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        cmd = d.get("cmd") or []
        if "--out" in cmd and d.get("state") == "done":
            index[cmd[cmd.index("--out") + 1]] = d
    return index


def capture_health(gq: Gpuq, arm_dirs: list[Path]) -> tuple[list[str], dict]:
    """Why the records of these arms cannot be trusted (a capture that ran contended, a missing job record), and the totals reported with the verdict."""
    index = _job_index(gq)
    bad: list[str] = []
    stats = {"jobs": 0, "contended": 0, "max_job_swap_mb": 0.0}
    for d in arm_dirs:
        for marker in sorted(d.glob("*/_done.*.json")):
            job = index.get(str(marker.parent))
            if job is None:
                bad.append(
                    f"{marker.parent.relative_to(ROOT)}: no finished gpuq job record for this capture"
                )
                continue
            stats["jobs"] += 1
            swap = float(job.get("job_swap_mb") or 0.0)
            stats["max_job_swap_mb"] = max(stats["max_job_swap_mb"], swap)
            if job.get(
                "contended"
            ):  # reported, not voiding: contention changes timing, not logits
                stats["contended"] += 1
    return bad, stats


def collect(ctx: Ctx) -> list[str]:
    """Wait for every submitted job; the reasons any of them cannot be trusted (fail, timeout, contended)."""
    bad = []
    for jid, what in ctx.jobs.items():
        j = ctx.gq.wait(jid)
        if j.state != "done" or j.rc != 0:
            bad.append(
                f"{what}: job {jid} {j.state} rc={j.rc}: {ctx.gq.log_tail(jid, 4)[-300:]}"
            )
    ctx.jobs.clear()
    return bad


# ---- judging ------------------------------------------------------------------------------------------------------------------------


def _modules():
    scripts = str(REPO_ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from kldcap import qjudge, qplan, qstats

    return qjudge, qplan, qstats


def calibration_file(ctx: Ctx) -> Path:
    return ROOT / f"calibration-{ctx.ident}-{ctx.corpus_sha}-v{TOOL_VERSION}.json"


def engagement(arm_dir: Path) -> dict:
    """The capture hooks' counters of an arm (``<dir>/<server>/_engage.json``), merged."""
    out: dict = {}
    arms: list = []
    for c in sorted(
        arm_dir.glob("*/_cells.json")
    ):  # what each long APC request restored (qrun, from the server's own reply)
        out.setdefault("cells", {}).update(
            {
                f"{v['kind']}:{w}": v
                for w, v in json.loads(c.read_text()).items()
                if w not in ANNOTATIONS
            }
        )  # a window id repeats across the long groups
    for f in sorted(arm_dir.glob("*/_engage.json")):
        data = json.loads(f.read_text())
        out.setdefault("by_server", {})[f.parent.name] = {
            k: v for k, v in data.items() if k not in ANNOTATIONS
        }
        restored = {
            a: b
            for a, b in (data.get("restored") or {}).items()
            if a not in ANNOTATIONS and isinstance(b, int)
        }
        if restored:
            arms.append(restored)
        for k, v in data.items():
            if k in ANNOTATIONS:
                continue
            if isinstance(v, dict):
                out.setdefault(k, {}).update(
                    {a: b for a, b in v.items() if a not in ANNOTATIONS}
                )
            else:
                out[k] = out.get(k, 0) + v
    if arms:
        # The arms that ran decode / long paths restore nothing by design; the apc arm is judged on its own entries.
        out["restored_arms"] = arms
    return out


def tree_has_shared_prefix(tree: Path | None) -> bool:
    """Whether a checkout registers YUNSHU_SHARED_PREFIX default ON (its arm must then show the shared restore counter on the long APC paths;
    a tree that registers it off by default runs the ordinary per-row restore and is judged like the base)."""
    f = Path(tree) / "python" / "yunshu_engine" / "settings.py" if tree else None
    return bool(
        f
        and f.is_file()
        and re.search(r'"YUNSHU_SHARED_PREFIX",\s*"bool",\s*True\b', f.read_text())
    )


def long_apc_engaged(path: str, eng: dict, need_shared: bool) -> str | None:
    """Why a long APC path did not run what it names: every request of its group restored >= 4096 tokens (the SSD cell from the SSD tier),
    the concurrent cell had rows decoding together, and an arm that has the shared-prefix feature counted shared restores."""
    from kldcap import qplan

    kind, server = LONG_APC[path]
    cells = {w: c for w, c in (eng.get("cells") or {}).items() if c.get("kind") == kind}
    if not cells:
        return f"no {kind} request recorded what it restored"
    low = {w: c["cached"] for w, c in cells.items() if c["cached"] < qplan.MIN_RESTORED}
    if low:
        return f"{kind}: restored below {qplan.MIN_RESTORED} tokens: {low}"
    if kind == "apcssd" and any(c.get("tier") != "ssd" for c in cells.values()):
        return "apcssd: a request was not an SSD-tier hit"
    srv = (eng.get("by_server") or {}).get(server) or {}
    if kind == "apcshare" and srv.get("rows_shared_steps", 0) < qplan.MIN_SHARED_STEPS:
        return f"apcshare: rows decoded together in only {srv.get('rows_shared_steps', 0)} steps"
    if need_shared and not (srv.get("yunshu_counters") or {}).get("apc_shared_restore"):
        return f"{kind}: the shared restore never ran (counter apc_shared_restore is 0)"
    return None


def engaged(path: str, eng: dict, need_shared: bool = False) -> str | None:
    """None when ``path`` really ran what it names, else why not."""
    eng = {k: v for k, v in eng.items() if k not in ANNOTATIONS}
    if path in LONG_APC:
        return long_apc_engaged(path, eng, need_shared)
    if path == "rows" and eng.get("rows_shared_steps", 0) < 100:
        return f"rows shared a decode batch in only {eng.get('rows_shared_steps', 0)} steps"
    if path == "spec" and eng.get("spec_windows", 0) < 100:
        return f"only {eng.get('spec_windows', 0)} verify windows of T > 1 ran"
    if path.startswith("apc"):
        if "restored_arms" in eng:
            ok = any(arm and min(arm.values()) > 0 for arm in eng["restored_arms"])
        else:
            rest = {
                k: v for k, v in eng.get("restored", {}).items() if isinstance(v, int)
            }
            ok = bool(rest) and min(rest.values()) > 0
        if not ok:
            return "a prefix was not restored from the cache"
    return None


def _path_scores(ref, dirs, arm, variant, path, base, cache, qjudge):
    """One arm's scores on a path (cached); an arm without records of the path is the base there (declared equal)."""
    key = (arm, variant, path)
    if key not in cache:
        inherit = dirs[base] if arm != base else None
        cache[key] = qjudge.arm_scores(ref, dirs[arm], variant, path, inherit=inherit)
    return cache[key]


def compare_arms(ref, dirs, base, a, va, b, vb, cache, qjudge, boot) -> dict:
    """{path: comparison} of arm ``b`` (record variant ``vb``) against arm ``a`` (``va``) as the base."""
    out = {}
    for p in qjudge.PATHS:
        sa = _path_scores(ref, dirs, a, va, p, base, cache, qjudge)
        sb = _path_scores(ref, dirs, b, vb, p, base, cache, qjudge)
        if sa is not None and sb is not None:
            out[p] = qjudge.compare_scores(sa, sb, boot=boot)
    return out


def family_max(per_path: dict) -> float:
    """The largest t of any cell of any path of one comparison (0 when every path is bit-identical)."""
    return max(
        (
            c["tmax"]
            for c in per_path.values()
            if not c["identical"] and c["tmax"] == c["tmax"]
        ),
        default=0.0,
    )


def refuse_dependency_mismatch(*specs) -> None:
    """Fail closed on a dependency change (12-17: line/deps-sync pins MLX 9898e9925 + mlx-vlm 0.8.4; its captures ran in the
    shared venv's MLX 14dc9c673 / mlx-vlm 0.8.1 and judged bit-identical, a verdict about nothing). An arm whose tree pins
    another MLX than the venv it runs in needs its own venv (.verify-own-venv, docs/guides/VERIFICATION.md)."""
    from . import mlxpin

    for spec in specs:
        if spec is None:
            continue
        msg = mlxpin.mismatch(
            spec.name, spec.arm.commit, spec.arm.path, spec.arm.python
        )
        if msg:
            raise InfraError(msg)


def run(a) -> int:
    qjudge, qplan, qstats = _modules()
    model = model_dir(a.model)
    why = abkld.applicable(str(model), True)
    if why:
        print(f"INCONCLUSIVE: no capture hooks for this model: {why}")
        return EXIT["INCONCLUSIVE"]
    rows, corpus_sha = qplan.corpus()
    # the plan fingerprint goes into every run id: a STEPS/window edit must not reuse captures that
    # scored a different set of tokens (both arms run this one plan -- the harness comes from the
    # submitting tree -- so the id changes for ref, base and cand alike)
    plan_sha = hashlib.sha256(Path(qplan.__file__).read_bytes()).hexdigest()[:16]
    ctx = Ctx(
        model,
        abkld.checkpoint_identity(model),
        corpus_sha,
        Gpuq(),
        a.mem_gb or mem_gb(model),
        a.priority,
        a.timeout,
        plan_sha=plan_sha,
        label=getattr(a, "label", None) or "quality",
    )
    if "quality" not in ctx.label:
        raise InfraError(f"--label {ctx.label!r} must contain 'quality'")
    base_arm = resolve_arm("base", a.base)
    base = ArmSpec(
        "base", base_arm, variants=("id", *OUTPUT_CONTROLS) if a.controls else ("id",)
    )
    cand = None
    if not (a.calibrate or a.controls):
        cand = ArmSpec(
            "cand",
            resolve_arm("cand", a.cand, pin=False),
            mode=a.cand_mode,
            env=dict(kv.split("=", 1) for kv in a.cand_env),
        )
    refuse_dependency_mismatch(base, cand)
    if cand:
        try:  # before any capture is queued
            diffrun.parse_elsewhere(
                getattr(a, "covered_elsewhere", None) or [], cand.arm.path
            )
        except diffrun.WaiverError as exc:
            raise InfraError(str(exc)) from exc
    # the long APC servers are expensive (16K-65K-token prefills, a server restart): only the arms that move the prefill attention's split
    # (n-ragged*) capture them, the other neutral arms are declared equal to the base there
    neutral = [
        ArmSpec(
            n,
            base_arm,
            mode,
            env,
            skip=skip if n.startswith("n-ragged") else (*skip, *LONG_KINDS),
        )
        for n, mode, env, skip in NEUTRAL
    ]
    if a.controls:
        neutral = [
            ArmSpec(
                s.name,
                base_arm,
                s.mode,
                s.env,
                ("id", *OUTPUT_CONTROLS) if s.name == CONTROL_HOST else ("id",),
                s.skip,
            )
            for s in neutral
        ]
    controls = (
        [ArmSpec(n, base_arm, mode, env) for n, mode, env in ENGINE_CONTROLS]
        if a.controls
        else []
    )
    need = [
        base,
        *([cand] if cand else []),
        *(neutral if (a.calibrate or a.controls) else []),
        *controls,
    ]
    only = tuple(a.paths.split(",")) if a.paths else ()
    if cand and untraced(ctx, cand, only):
        cand.suffix = TRACED
    ref_root = ensure_ref(ctx, base_arm)
    for spec in need:
        ensure(ctx, spec, only)
    if ctx.jobs and a.no_wait:
        print(f"PENDING: {len(ctx.jobs)} jobs queued: " + " ".join(ctx.jobs))
        return EXIT["PENDING"]
    bad = collect(ctx)
    if bad:
        print("INCONCLUSIVE: " + "; ".join(bad))
        return EXIT["INCONCLUSIVE"]
    try:
        ref = qjudge.load_ref(ref_root)
        dirs = {s.name: s.dir(ctx) for s in need}
        bad, health = capture_health(ctx.gq, [ref_root, *dirs.values()])
        if bad:
            print(
                "INCONCLUSIVE: "
                + "; ".join(bad)
                + " (delete that directory to capture it again)"
            )
            return EXIT["INCONCLUSIVE"]
        print(
            f"capture jobs: {health['jobs']}, contended {health['contended']}, largest job swap {health['max_job_swap_mb']:.0f} MB"
        )
        if a.calibrate or a.controls:
            return calibrate_and_controls(
                a, ctx, ref, dirs, base, neutral, controls, qjudge, qstats
            )
        assert cand is not None  # only --calibrate / --controls run without one
        return judge_candidate(a, ctx, ref, dirs, qjudge, qstats, base=base, cand=cand)
    except (qjudge.RecordError, RuntimeError) as exc:
        print(f"INCONCLUSIVE: {exc}")
        return EXIT["INCONCLUSIVE"]


def calibrate_and_controls(
    a, ctx: Ctx, ref, dirs, base: ArmSpec, neutral, controls, qjudge, qstats
) -> int:
    cache: dict = {}
    names = ["base", *(n.name for n in neutral)]
    pairs = {}
    per_pair = {}
    for x in names:
        for y in names:
            if x != y:
                per_pair[(x, y)] = compare_arms(
                    ref, dirs, "base", x, "id", y, "id", cache, qjudge, a.boot
                )
                pairs[(x, y)] = family_max(per_pair[(x, y)])
    cal = qstats.calibrate(pairs, names, "base")
    engaged_arms = [n for n in names[1:] if pairs.get(("base", n), 0) > 0]
    differing = len(engaged_arms)
    doc = dict(
        model=ctx.model.name,
        corpus=ctx.corpus_sha,
        tool=TOOL_VERSION,
        base=base.arm.key,
        plan=ctx.plan_sha,
        arms=names,
        pair_tmax={f"{x}|{y}": v for (x, y), v in pairs.items()},
        **cal,
    )
    if differing < 4 or cal["c"] != cal["c"]:
        print(
            f"INCONCLUSIVE: only {differing} of {len(names) - 1} neutral arms differ from the base on this model ({engaged_arms}): too few to calibrate"
        )
        return EXIT["INCONCLUSIVE"]
    paths_seen = {p for r in per_pair.values() for p in r}
    doc["per_path_max"] = {
        p: max(
            (
                r[p]["tmax"]
                for r in per_pair.values()
                if p in r and not r[p]["identical"] and r[p]["tmax"] == r[p]["tmax"]
            ),
            default=0.0,
        )
        for p in paths_seen
    }
    calibration_file(ctx).parent.mkdir(parents=True, exist_ok=True)
    calibration_file(ctx).write_text(json.dumps(doc, indent=1))
    print(f"calibration  model={ctx.model.name}  arms={names}")
    print(
        f"critical value c = {cal['c']:.2f}  (largest family-wide max t among {cal['draws']} null pairs {cal['c0']:.2f} x leave-one-arm-out inflation {cal['loo_inflation']:.2f})"
    )
    print(
        "null pairs, family max t:  "
        + "  ".join(f"{x}->{y}={v:.1f}" for (x, y), v in sorted(pairs.items()) if v > 0)
    )
    print(
        "largest t per path over the null pairs: "
        + "  ".join(f"{p}={v:.1f}" for p, v in sorted(doc["per_path_max"].items()))
    )
    if not a.controls:
        return 0
    return controls_report(
        ref, dirs, neutral, controls, cal, pairs, cache, qjudge, qstats, a.boot
    )


def controls_report(
    ref, dirs, neutral, controls, cal, pairs, cache, qjudge, qstats, boot
) -> int:
    """Negative controls (the neutral arms against the base, each judged by the critical value of the OTHER arms) and positive controls
    (known regressions that must FAIL), with the detection power: on how many paths each one fails."""
    c = cal["c"]
    names = [n.name for n in neutral]
    print(
        "\nNEGATIVE controls: neutral arithmetic variants against the base, critical value from the other arms (must PASS)"
    )
    neg = {}
    for n in names:
        rest = {k: v for k, v in pairs.items() if n not in k}
        loo = qstats.calibrate(rest, [x for x in ["base", *names] if x != n], "base")
        t = pairs.get(("base", n), 0.0)
        neg[n] = "PASS" if t <= loo["c"] else "FAIL"
        print(f"  {n:18} max t={t:6.2f}   c(without it)={loo['c']:6.2f}   {neg[n]}")
    print(
        f"\nPOSITIVE controls (must FAIL), critical value c = {c:.2f}; max t over the family and the paths that FAIL"
    )
    rows = []
    for v in OUTPUT_CONTROLS:
        for host in ("base", CONTROL_HOST):
            res = compare_arms(
                ref, dirs, "base", "base", "id", host, v, cache, qjudge, boot
            )
            rows.append((f"{v} on {host}", res, None))
    for spec in controls:
        res = compare_arms(
            ref, dirs, "base", "base", "id", spec.name, "id", cache, qjudge, boot
        )
        rows.append((f"{spec.name} ({spec.mode})", res, spec))
    for name, res, spec in rows:
        t = family_max(res)
        fails = [p for p, r in res.items() if qstats.verdict_path(r, c) == "FAIL"]
        moved = [p for p, r in res.items() if not r["identical"]]
        print(
            f"  {name:34} max t={t:9.1f} ({t / c:6.1f} x c)  FAIL on {len(fails)}/{len(moved)} paths it moves: {','.join(fails)}"
            + ("" if spec is None else f"  (moved {len(moved)}/{len(res)} paths)")
        )
    return 0


def judge_candidate(
    a, ctx: Ctx, ref, dirs, qjudge, qstats, base: ArmSpec, cand: ArmSpec
) -> int:
    cal_file = calibration_file(ctx)
    if not cal_file.is_file():
        print(
            f"INCONCLUSIVE: no calibration for {ctx.model.name} (corpus {ctx.corpus_sha}): run `yunshu-verify quality {a.model} --base {a.base} --calibrate` first"
        )
        return EXIT["INCONCLUSIVE"]
    cal = json.loads(cal_file.read_text())
    c = float(cal["c"])
    plan = cal.get("plan")
    if plan != ctx.plan_sha:
        # the envelope is a scale constant over arithmetic-only noise; reusing it across a plan edit is
        # disclosed, not blocked (recalibrating re-captures every neutral arm). A doc without the field
        # predates plan tracking: its plan is unknown, which is disclosed too.
        print(
            f"note: calibration envelope c={c:.2f} was derived under plan "
            + (plan or "(untracked, predates plan fingerprints)")
            + f"; the current plan is {ctx.plan_sha} (envelope reused, disclosed)"
        )
    eng_c = engagement(dirs["cand"])
    eng_b = engagement(dirs["base"])
    shared = tree_has_shared_prefix(cand.arm.path)
    per: dict = {}
    shared_on = any(
        kv.split("=", 1) == ["YUNSHU_SHARED_PREFIX", "1"]
        for kv in (getattr(a, "cand_env", None) or [])
    )
    for p in qjudge.PATHS:
        if p == "apc_shared_decode" and not shared_on:
            # YUNSHU_SHARED_PREFIX is opt-in (off by default): without it the cell is three concurrent rows with private
            # restores, the `rows` path's arithmetic, so it is not judged on its own (lead 12-16: it read nan / INCONCLUSIVE)
            continue
        sb = qjudge.arm_scores(ref, dirs["base"], "id", p)
        sc = qjudge.arm_scores(ref, dirs["cand"], "id", p)
        if sb is None or sc is None:
            per[p] = dict(
                verdict="INCONCLUSIVE",
                reason="no records captured" + (" (path not run)" if a.paths else ""),
            )
            continue
        cmp = qjudge.compare_scores(sb, sc, boot=a.boot)
        v = qstats.verdict_path(cmp, c)
        why = engaged(p, eng_c, need_shared=shared) or engaged(p, eng_b)
        if why and v != "FAIL":
            v = "INCONCLUSIVE"
        worst = (
            max(cmp["cells"].items(), key=lambda kv: kv[1]["t"])
            if cmp["cells"]
            else None
        )
        per[p] = dict(verdict=v, cmp=cmp, reason=why or "", worst=worst)
    overall = max((r["verdict"] for r in per.values()), key=lambda v: RANK[v])
    # PASS also needs the captures to have run the change (diffrun.py); FAIL stands whatever ran
    ran = diffrun.judge(
        base.arm.path,
        cand.arm.path,
        dirs["cand"],
        records_differ=any(
            "cmp" in r and not r["cmp"]["identical"] for r in per.values()
        ),
        elsewhere=diffrun.parse_elsewhere(
            getattr(a, "covered_elsewhere", None) or [], cand.arm.path
        ),
        settings=tuple(sorted(cand.env)),
    )
    if overall == "PASS" and not ran.ok:
        overall = "INCONCLUSIVE"
    report(a, ctx, cal, per, overall, eng_c)
    print("\n".join(diffrun.lines_of(ran)))
    for why in ran.reasons:
        print(f"{overall}: {why}")
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{dirs['cand'].name}.json").write_text(
        json.dumps(
            dict(
                overall=overall,
                model=ctx.model.name,
                base=base.arm.commit,
                cand=cand.arm.commit + (f"+{cand.arm.dirty}" if cand.arm.dirty else ""),
                cand_env=cand.env,
                cand_mode=cand.mode,
                plan=ctx.plan_sha,
                calibration=cal_file.name,
                at=time.strftime("%Y-%m-%d %H:%M:%S"),
                change=ran.doc(),
                c=c,
                paths={
                    p: {k: v for k, v in r.items() if k != "cmp"}
                    | ({"cmp": _slim(r["cmp"])} if "cmp" in r else {})
                    for p, r in per.items()
                },
            ),
            default=str,
            indent=1,
        )
    )
    return EXIT[overall]


def _slim(cmp: dict) -> dict:
    return {k: v for k, v in cmp.items() if k != "autocorr_kld"}


def report(a, ctx: Ctx, cal: dict, per: dict, overall: str, eng: dict) -> None:
    print(
        f"quality {overall}  model={ctx.model.name}  base={a.base} cand={a.cand}{'+' + a.cand_mode if a.cand_mode != 'base' else ''}"
    )
    print(
        f"critical value c = {cal['c']:.2f} (calibrated on {len(cal['arms'])} arms, {cal['draws']} null pairs; {cal['model']}, base {cal['base']})"
    )
    print(
        f"{'path':13}{'tokens':>8}{'KLD base':>11}{'KLD cand':>11}{'top1 base':>11}{'top1 cand':>11}{'max t':>8}  verdict   worst cell"
    )
    for p, r in per.items():
        if "cmp" not in r:
            print(f"{p:13}{'':>60}  {r['verdict']:12} {r['reason']}")
            continue
        m = r["cmp"]
        if m["identical"]:
            print(
                f"{p:13}{m['tokens']:8d}{m['base']['kld']:11.5f}{m['cand']['kld']:11.5f}{m['base']['top1']:11.4f}{m['cand']['top1']:11.4f}{'':>8}  PASS      bit-identical to the base on every scored token"
            )
            continue
        w = r["worst"]
        cell = (
            f"{w[0]} diff {w[1]['diff']:+.5f} se {w[1]['se']:.5f} t {w[1]['t']:+.2f}"
            if w
            else "-"
        )
        print(
            f"{p:13}{m['tokens']:8d}{m['base']['kld']:11.5f}{m['cand']['kld']:11.5f}{m['base']['top1']:11.4f}{m['cand']['top1']:11.4f}{m['tmax']:8.2f}  {r['verdict']:12} {cell} {r['reason']}"
        )
    print(
        f"engagement: rows sharing a batch in {eng.get('rows_shared_steps', 0)} steps, {eng.get('spec_windows', 0)} verify windows T>1, restored prefixes {sorted(v for v in (eng.get('restored') or {}).values() if isinstance(v, int))[:4]}..."
    )
    for kind, server in dict.fromkeys(LONG_APC.values()):
        cells = {
            w: c for w, c in (eng.get("cells") or {}).items() if c.get("kind") == kind
        }
        srv = (eng.get("by_server") or {}).get(server) or {}
        if cells:
            got = sorted(c["cached"] for c in cells.values())
            tiers = sorted({str(c.get("tier")) for c in cells.values()})
            print(
                f"engagement {kind}: {len(cells)} requests restored {got[0]}..{got[-1]} tokens (tiers {tiers}), shared restores counted "
                f"{(srv.get('yunshu_counters') or {}).get('apc_shared_restore', 0)}, rows sharing a batch in {srv.get('rows_shared_steps', 0)} steps"
            )
