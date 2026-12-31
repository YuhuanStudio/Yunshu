"""``yunshu-verify quality <model> --base REF --cand REF``: the quality gate (user decision 2026-12-05; bit identity is no longer a gate).

A change ships when it does not lower quality on ANY serving path. Quality is measured per scored token against a high-precision reference
(teacher-forced KLD(ref || arm), regret of the true next token, top-1 agreement), the candidate is compared with the base on the same tokens
(block bootstrap, paired), and the rule in ``scripts/kldcap/qrule.py`` turns that into PASS, FAIL or INCONCLUSIVE. The method and its derivation are in
docs/guides/VERIFICATION.md ("Quality gate"), the statistics in ``scripts/kldcap/qstats.py``.

Paths (each is a category; every one must pass): prefill, decode, rows (concurrent rows), chunk (prefill chunking), long_prefill / long_decode
(17K and 65K windows), spec (verify windows of T > 1 against an oracle draft), apc_prefill / apc_decode (the continuation after a prefix-cache
restore). Reference: the BASE tree's engine with dense fp32 attention and an exact fp32 GatedDeltaNet recurrence, every window cold.

    yunshu-verify quality MODEL --base REF --cand REF            the verdict (PASS 0 / FAIL 1 / INCONCLUSIVE 2 / jobs still pending 3)
    yunshu-verify quality MODEL --base REF --calibrate           capture the neutral arms: does the verdict rule hold on this model
    yunshu-verify quality MODEL --base REF --controls            positive and negative controls: the detection power

Captures are cached per (source key, checkpoint, runtime, corpus, plan, arm mode), so a warm candidate costs only its own jobs. The plan
fingerprint is the qplan source: editing the plan (a STEPS count, a window) invalidates every stale capture instead of judging arms that
scored different tokens. Fail closed: a
missing record, a failed job, a path that did not engage, too little data to exclude a loss, or a missing noise check is INCONCLUSIVE, never PASS.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import (
    REPO_ROOT,
    abkld,
    diffrun,
    hermetic,
    paths,
    quality_coverage,
    quality_hand,
    quality_installation,
    quality_short,
    quality_teacher,
    quality_texts,
    refcache,
)
from .abrun import Arm, check_base_ancestor, resolve_arm
from .gpuq import Gpuq, InfraError

TOOL_VERSION = (
    "2"  # Keep stored arm identities: evidence additions do not change arithmetic.
)
ROOT = paths.KLD_CACHE / "qgate"
ANNOTATIONS = (
    "device",
    "execution_device",
    "remote_host",
)  # gpuq stamps every dict of a job's JSON output with where it ran
EXIT = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2, "PENDING": 3}
RANK = {"PASS": 0, "INCONCLUSIVE": 1, "FAIL": 2}
SERVERS = ("A", "B", "C", "D", "E")
REF_SHARDS = 5
JOB_TIMEOUT_MIN = 20

# Arithmetic-only variants of the base: (name, arm mode, extra settings, paths it cannot move). Each is equal quality by construction (another
# split of the same reduction, another chunking, another kernel of the same arithmetic); a path outside ``affects`` is declared equal to the base.
NEUTRAL: tuple[tuple[Any, ...], ...] = (
    ("n-rms2", "n-rms=2", {}, ()),
    ("n-rms4", "n-rms=4", {}, ()),
    ("n-rms8", "n-rms=8", {}, ()),
    ("n-lanesk1", "n-lanesk=1", {}, ()),
    ("n-lanesk4", "n-lanesk=4", {}, ()),
    ("n-prefill-stock", "base", {"YUNSHU_PREFILL_ATTENTION": "stock"}, ()),
    ("n-prefill-lanemm", "base", {"YUNSHU_PREFILL_MATMUL": "lane"}, ()),
    ("n-lanesk2", "n-lanesk=2", {}, ()),
    ("n-lanesk8", "n-lanesk=8", {}, ()),
    ("n-qsa-dense", "base", {"YUNSHU_QSA_SPARSE_PREFILL": "0"}, ()),
    ("n-chunk1024", "n-chunk=1024", {}, ()),
    ("n-chunk768", "n-chunk=768", {}, ()),
    ("n-chunk1536", "n-chunk=1536", {}, ()),
    ("n-hc-stock", "n-hc-stock", {}, ()),
    ("n-gdn-chunked", "base", {"YUNSHU_PREFILL_GDN": "chunked"}, ()),
)
# Kept as explicit diagnostic captures for old-record replay. Ragged chunk
# widths select an attention kernel with bf16 probabilities; ULP arms change
# weights. Neither is a precision-preserving negative control.
DIAGNOSTIC: tuple[tuple[Any, ...], ...] = (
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
    ("n-ulp1", "n-ulp=1", {}, ()),
    ("n-ulp2", "n-ulp=2", {}, ()),
    ("n-ulp3", "n-ulp=3", {}, ()),
    ("n-ulp4", "n-ulp=4", {}, ()),
)
EVERY_PATH = (
    "n-rms",
    "n-ragged",
    "n-chunk",
    "n-hc",
    "n-gdn",
    "n-qsa",
)  # captured on the long cache servers too
ENGINE_CONTROLS: tuple[tuple[Any, ...], ...] = (
    ("c-eps", "c-eps=1e-3", {}),
    ("c-layer", "c-layer=3", {}),
    ("c-proj6", "c-proj=6", {}),
    ("c-proj5", "c-proj=5", {}),
    ("c-int8", "base", {"YUNSHU_MLX_INT8_QMM": "on"}),
)
OUTPUT_CONTROLS = ("scale0985", "scale995", "scale97", "tiesrev", "tiesgrid")
CONTROL_HOST = "n-rms4"  # the neutral arm whose forward also carries the output-side controls (a control with arithmetic noise of its own)


LONG_APC = {  # path -> (request group, server) of the long APC cells (restored prefix past the shared-prefix threshold)
    "apc_long_prefill": ("apclong", "D"),
    "apc_long_decode": ("apclong", "D"),
    "apc_ssd_prefill": ("apcssd", "E"),
    "apc_ssd_decode": ("apcssd", "E"),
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


# a gpuq label ends in the run's own out-directory hash and the model name; the part before that says what the capture is
_LABEL_TAIL = re.compile(r"-[0-9a-f]{6}(-[0-9A-Za-z._+-]+)?$")
# what a capture does, not what it is called: the same cell on a different workload holds a different number of bytes
_WORKLOAD_FLAGS = (
    "--arm",
    "--mode",
    "--paths",
    "--variants",
    "--texts",
    "--level",
    "--shard",
)


def capture_stem(label: str) -> str:
    """``quality149same-base-B`` out of ``quality149same-base-B-284799-Qwen4-35B-A3B-oQ4e-mtp``: the label without the run's own
    suffix. The hash is the out directory, which a rerun to a fresh directory changes; the model is in the key already."""
    return _LABEL_TAIL.sub("", label)


def _capture_kind(cmd: list[str], label: str = "") -> tuple[str, ...] | None:
    """What makes two captures the same measurement: the checkpoint, the cell's label stem, the cell, the shard, the workload and the
    settings. Measured 12-28 over the whole queue: without the stem and the workload, 244 records looked like cell B on Qwen4 and the
    declaration for it came out 65 GB, because captures of 12-06 code peaked at 62.9 while the same cell on 12-28 code peaked at 41.5.
    With them the declarations reproduce the measured table cell for cell (A 40.4, B 41.5, C 43.8, D 49.7, E 44.3, G 50.8, H 51.2, I 41.6,
    J 47.3, L 41.1). The shard matters: the last one of the reference is the 65K window. The settings matter: Flash-Next with its n-gram
    table on the SSD needs far less than without."""

    def value(flag: str, other: str = "") -> str:
        # the last one wins, as argparse reads it: a flag repeated on the line says the later value
        pairs = [cmd[i : i + 2] for i in range(len(cmd) - 1) if cmd[i] == flag]
        if not pairs:
            return other
        nxt = pairs[-1][1]
        return "" if nxt.startswith("--") else nxt  # a flag with no value, e.g. --texts

    kind = value("--server") or (f"teacher-{s}" if (s := value("--suite")) else "")
    model = value("--model")
    env = sorted(v for f, v in zip(cmd, cmd[1:], strict=False) if f == "--env")
    return (
        (
            model,
            capture_stem(label),
            kind,
            value("--level", "change"),
            value("--shard"),
            *(f"{f}={value(f)}" for f in _WORKLOAD_FLAGS),
            *env,
        )
        if model and kind
        else None
    )


BESIDE_MARGIN = 1.05  # over the highest peak this cell measured; a capture holds the same bytes every run
HISTORY_FILES = 3000  # newest records read for a peak history: enough for a month of captures, bounded whatever the queue holds
HISTORY_RECORDS = 8  # of those, the newest that match: the footprint follows the code, and the code moves under it


def _cap(gb: float, ceiling: float, why: str) -> tuple[float, str]:
    """A caller's ``--mem-gb`` is a ceiling, never a floor: it says "do not ask for more than this", not "ask for at least this"."""
    if ceiling and gb > ceiling:
        return (
            float(ceiling),
            f"{why}; held to the caller's --mem-gb {ceiling:.0f} GB, below a peak this cell reached: swap risk",
        )
    return float(gb), why


def capture_peaks(gq: Gpuq, kind: tuple | None) -> list[float]:
    """The peaks the newest ``HISTORY_RECORDS`` finished captures of this kind on this checkpoint reached, newest first. The archived records
    count too, and so do the jobs that died: a capture that overran its reservation is the evidence that the last declaration was low.

    The state of the job no longer decides: it used to take a peak only once one job of the kind had been ``done``, which threw away exactly
    the peaks worth having, because the captures that overrun are the ones that die. Measured, SPEC-148 step 1: the Qwen3.8-27B hand cell
    (server J) declared the 33 GB weights estimate on five successive rounds — 1226-092925 peaked 41.7 and failed, 1226-092929 peaked 44.7
    and failed, 1227-070150 peaked 43.7 and failed — because none of them was ``done``, and swapped 15.9 and 27.1 GB while doing it.

    The count does bound the history, and here is why it has to: three runs of cell A with byte-identical commands peaked at 52.0 GB
    (1227-131157, snapshot ec1cdb5517a7), 40.7 (1224-174753, 67fb2ecbbd03) and 40.4 (1228-024259, 143a550c2d93). One identical command
    holds 11.6 GB more under one snapshot of the code than another, and not in one direction. A cell's footprint follows the code it runs,
    so only its recent captures are evidence about the code about to run."""
    if kind is None:
        return []
    live = sorted(
        (p for p in gq.jobs_dir.glob("*.json")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:HISTORY_FILES]
    arc = gq.jobs_dir / "archive"
    if arc.is_dir():
        live += sorted(
            arc.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )[:HISTORY_FILES]
    hits: list[tuple[float, float]] = []
    for f in live:
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if (
            d.get("ended")
            and d.get("peak_gb")
            and _capture_kind(d.get("cmd") or [], d.get("label") or "") == kind
        ):
            hits.append((float(d.get("created") or 0), float(d["peak_gb"])))
    hits.sort(key=lambda h: h[0], reverse=True)
    return [peak for _, peak in hits[:HISTORY_RECORDS]]


def declared_gb(
    gq: Gpuq,
    argv: list[str],
    label: str = "",
    estimate: float = 0.0,
    ceiling: float = 0.0,
) -> tuple[float, str]:
    """(GB this capture declares, why): what this cell alone measured on this checkpoint, times ``BESIDE_MARGIN``; the file-size estimate
    the first time. One number for the whole suite is what sent every capture to a window: the Qwen4 cells measured 40.4, 41.5, 43.8, 44.3,
    41.1 GB (12-28, quality149same) and the suite declared 60, which no machine has beside the loaded model, so all of them waited.

    The estimate from the file sizes declared 107 GB for Flash-Next, which used 60, so its jobs waited for ever (B-535), and 33 GB for a
    Qwen3.8-27B capture that used 39.

    The label is part of the key: it names the cell's own stem, and the stem is what separates a capture of the reference from a capture of
    the candidate. A command alone does not: the same ``kldcap.qrun --server A`` line is used by every stem."""
    kind = _capture_kind(argv, label)
    peaks = capture_peaks(gq, kind)
    if kind is None:
        return _cap(
            estimate, ceiling, "no capture kind in the command: the file-size estimate"
        )
    if not peaks:
        return _cap(
            estimate,
            ceiling,
            f"first capture of this kind on record: the file-size estimate {estimate:.0f} GB",
        )
    hi = max(peaks)
    return _cap(
        math.ceil(hi * BESIDE_MARGIN),
        ceiling,
        f"this cell measured {hi:.1f} GB over the newest {len(peaks)} capture(s) x {BESIDE_MARGIN}",
    )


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
    level: str = "change"  # how much is captured (scripts/kldcap/qlevel.py)
    ref_plan: str = (
        ""  # the reference scores every position of the windows: it serves every level
    )
    label: str = "quality"  # prefix of the capture jobs' gpuq labels
    older_ref: str = ""  # why the exact teacher cannot serve this checkpoint: the older reference arm does
    mem_fixed: bool = (
        False  # --mem-gb: a ceiling for every cell, never a floor (see declared_gb)
    )
    jobs: dict = field(default_factory=dict)  # job id -> description
    installation: dict = field(default_factory=dict)
    suite_identity: bool = (
        False  # stable legacy stem plus per-suite dependency identities
    )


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
        corpus, plan, suffix = ctx.corpus_sha, ctx.plan_sha, ""
        if ctx.suite_identity:
            from kldcap import qidentity

            legacy = qidentity.baseline()["legacy"]
            corpus, plan = legacy["corpus"], legacy[f"main_{ctx.level}"]
            suffix = qidentity.main_suffix(ctx.level)
        blob = json.dumps(
            [
                TOOL_VERSION,
                capture_source_key(self.arm),
                ctx.ident,
                refcache.runtime_id(self.arm.python),
                self.mode,
                *(
                    [
                        hashlib.sha256(
                            (REPO_ROOT / "scripts/kldcap/qneutral.py").read_bytes()
                        ).hexdigest()
                    ]
                    if self.mode.startswith("n-rms=")
                    else []
                ),
                sorted(self.env.items()),
                # what reaches the server besides: nothing, unless the installed server gets it too
                sorted(
                    (k, v)
                    for k, v in hermetic.server_env("").items()
                    if k.startswith(hermetic.SWITCH_PREFIXES)
                ),
                corpus,
                plan,
            ]
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:20] + suffix

    def dir(self, ctx: Ctx) -> Path:
        return ROOT / (self.key(ctx) + self.suffix)


def capture_source_key(arm: Arm) -> str:
    tree = getattr(arm, "path", None)
    source = refcache.capture_tree_id(tree) if tree is not None else None
    if source is None:
        return arm.key
    runtime = getattr(arm, "runtime_fingerprint", "")
    return source + (f"-v{runtime}" if runtime else "")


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
    if ctx.level != "change" and server != "ref":
        argv += ["--level", ctx.level]
    if server == "D" and not ctx.older_ref:
        argv += ["--texts"]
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


# what a capture may ask for and still run beside the loaded model (SPEC-182). It was 32 GB, under every Qwen4 cell: the smallest of them
# measured 40.4 GB, so no capture of this checkpoint could ever run beside production and all of them took a window. The bound is the one
# the spec sets for a cell that is to fit beside the model (46 GB); the failure that set 32 was a 54 GB capture beside an 812K-token turn
# (12-20 19:26, 19:35), which this bound still keeps out. Measured in SPEC-182 item 3: cell B's records beside production and alone.
BESIDE_PRODUCTION_GB = 46.0


def submit_once(
    ctx: Ctx,
    label: str,
    what: str,
    argv: list[str],
    timeout: float,
    estimate: float | None = None,
    stall_min: float = 10,
) -> None:
    estimate = estimate or ctx.mem
    # a fixed --mem-gb is a ceiling for every cell, not a floor: the cell's own measurement decides below it
    mem, mem_why = declared_gb(
        ctx.gq, argv, label, estimate, ctx.mem if ctx.mem_fixed else 0.0
    )
    print(f"{what}: memory {mem:.0f} GB ({mem_why})", flush=True)
    jid = queued(ctx.gq, label)
    if jid:
        print(f"{what}: already queued {jid}", flush=True)
    else:
        jid = ctx.gq.submit(
            label,
            argv,
            timeout_min=timeout,
            mem_gb=mem,
            stall_min=stall_min,
            priority=ctx.priority,
            cwd=REPO_ROOT,
            # teacher-forced logits do not depend on timing: captures run beside production (user 2026-12-11:
            # only speed measurements wait for an idle server) when they are small enough to fit beside it.
            # What it asks for decides, not what it might have asked for: a suite-wide reservation is no longer asked for.
            serving_ok=mem <= BESIDE_PRODUCTION_GB,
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


def ref_dir(ctx: Ctx, base: Arm, env: dict | None = None) -> Path:
    return (
        ROOT
        / hashlib.sha256(
            json.dumps(
                [
                    TOOL_VERSION,
                    "ref",
                    capture_source_key(base),
                    ctx.ident,
                    refcache.runtime_id(base.python),
                    ctx.corpus_sha,
                    ctx.ref_shards,
                    ctx.ref_plan or ctx.plan_sha,
                    *([sorted(env.items())] if env else []),
                ]
            ).encode()
        ).hexdigest()[:20]
    )


def ensure_ref(ctx: Ctx, base: Arm, env: dict | None = None) -> Path:
    """``env``: settings every arm runs with (``--env``), the reference too."""
    spec = ArmSpec("ref", base, env=env or {})
    root = ref_dir(ctx, base, env)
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


def _job_of(gq: Gpuq, marker: Path) -> dict | None:
    """The finished job a capture's own marker names: records moved to another directory keep it. The queue moves a record
    into ``archive`` after a week; a reference capture is older than that when most verdicts are computed."""
    job = json.loads(marker.read_text()).get("job")
    places = (gq.jobs_dir / f"{job}.json", gq.jobs_dir / "archive" / f"{job}.json")
    f = next((p for p in places if p.is_file()), None)
    if not job or f is None:
        return None
    d: dict = json.loads(f.read_text())
    return d if d.get("state") == "done" and d.get("rc") == 0 else None


def capture_health(gq: Gpuq, arm_dirs: list[Path]) -> tuple[list[str], dict]:
    """Why the records of these arms cannot be trusted (a capture that ran contended, a missing job record), and the totals reported with the verdict."""
    index = _job_index(gq)
    bad: list[str] = []
    stats = {"jobs": 0, "contended": 0, "max_job_swap_mb": 0.0}
    for d in arm_dirs:
        for marker in sorted(d.glob("*/_done.*.json")):
            job = index.get(str(marker.parent)) or _job_of(gq, marker)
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


def other_conditions(
    base: ArmSpec, arm: ArmSpec, ctx: Ctx, suites: bool = False
) -> list[str]:
    """What two arms were captured with that their settings do not say: the switches the servers really had (``_env.json``, and ``_env.1.json`` for
    the second part of a server that is started twice: each part is compared with the same part), and the place of Qwen4's n-gram table, which
    is chosen by the room there is at load. ``suites``: the captures of the short, busy and hand-over suites instead of the main ones."""
    from kldcap import qswitches

    out: list[str] = []

    def table(d: Path) -> set[str]:
        logs = (f.read_text(errors="replace") for f in d.glob("_server*.log"))
        return {w for x in logs for w in re.findall(r"n-gram table storage (\S+)", x)}

    def switches(spec: ArmSpec, d: Path) -> dict[str, dict]:
        """By record, without what the arm asks for by name; empty: a capture of an older tool."""
        parts = {}
        for f in sorted(d.glob("_env*.json")):
            got: dict = json.loads(f.read_text())
            for k, v in spec.env.items():
                if not qswitches.matches(k, v, got.get(k), qswitches.salt(ROOT)):
                    out.append(f"{f.relative_to(ROOT)}: {k}={qswitches.display(k, v)} was asked for, the server had {qswitches.display(k, got.get(k))}")  # fmt: skip
            parts[f.name] = {k: v for k, v in got.items() if k.isupper() and k not in spec.env}  # fmt: skip
        return parts

    mine, its = base.dir(ctx), arm.dir(ctx)
    if suites:
        roots = list(zip(quality_short.places(mine), quality_short.places(its), strict=True))  # fmt: skip
    else:
        roots = [(mine, its), (quality_texts.beside(mine), quality_texts.beside(its))]
    for a, b in roots:
        for d in sorted(x for x in b.glob("*") if any(x.glob("_done.*.json"))):
            other, name = a / d.name, d.relative_to(ROOT)
            if not any(other.glob("_done.*.json")):
                continue
            xs, ys = switches(base, other), switches(arm, d)
            if "_env.json" not in xs or "_env.json" not in ys:
                out.append(f"{name}: no record of the switches its server or the base's had")  # fmt: skip
                continue
            asked = {*base.env, *arm.env}
            for part in sorted({*xs, *ys}):
                # a capture from before the parts had records of their own has one for all of them
                x, y = (p.get(part, p["_env.json"]) for p in (xs, ys))
                differ = [k for k in sorted({*x, *y} - asked) if x.get(k) != y.get(k)]
                if differ:
                    where = name if part == "_env.json" else name / part
                    out.append(f"{where}: other values than the base's: " + ", ".join(f"{k}={qswitches.display(k, y.get(k))} ({qswitches.display(k, x.get(k))})" for k in differ))  # fmt: skip
            if table(other) != table(d):
                out.append(f"{name}: the n-gram table was in {sorted(table(d))}, for the base in {sorted(table(other))}")  # fmt: skip
    return out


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
    from kldcap import qjudge, qplan, qrule

    return qjudge, qplan, qrule


def noise_file(ctx: Ctx) -> Path:
    """Whether the verdict rule holds on this checkpoint (``qrule.noise_check``). The older ``calibration-*.json`` files hold a critical value
    derived from one outlier; they are neither read nor changed."""
    _, _, qrule = _modules()
    from kldcap import qlong

    # the reference it was checked with, and the long texts
    of = "" if ctx.older_ref else f"-teacher-{qlong.sha()}"
    return ROOT / f"noise-{ctx.ident}-{ctx.corpus_sha}-r{qrule.VERSION}{of}.json"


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


def long_apc_engaged(path: str, eng: dict) -> str | None:
    """Why a long APC path did not run what it names: every request of its group restored >= 4096 tokens (the SSD cell from the SSD tier),
    and the concurrent cell had rows decoding together."""
    from kldcap import qplan

    kind, _ = LONG_APC[path]
    cells = {w: c for w, c in (eng.get("cells") or {}).items() if c.get("kind") == kind}
    if not cells:
        return f"no {kind} request recorded what it restored"
    low = {w: c["cached"] for w, c in cells.items() if c["cached"] < qplan.MIN_RESTORED}
    if low:
        return f"{kind}: restored below {qplan.MIN_RESTORED} tokens: {low}"
    if kind == "apcssd" and any(c.get("tier") != "ssd" for c in cells.values()):
        return "apcssd: a request was not an SSD-tier hit"
    return None


def engaged(path: str, eng: dict) -> str | None:
    """None when ``path`` really ran what it names, else why not."""
    eng = {k: v for k, v in eng.items() if k not in ANNOTATIONS}
    if path in LONG_APC:
        return long_apc_engaged(path, eng)
    if path == "rows" and eng.get("rows_shared_steps", 0) < 100:
        return f"rows shared a decode batch in only {eng.get('rows_shared_steps', 0)} steps"
    if path == "spec" and eng.get("spec_windows", 0) < 100:
        return f"only {eng.get('spec_windows', 0)} verify windows of T > 1 ran"
    if path == "long_spec" and eng.get("rejected_windows", 0) < 40:
        return f"only {eng.get('rejected_windows', 0)} verify windows on the long texts lost a part of their draft"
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
    from kldcap import qrule

    out, pairs = {}, {}
    for p in qjudge.PATHS:
        sa = _path_scores(ref, dirs, a, va, p, base, cache, qjudge)
        sb = _path_scores(ref, dirs, b, vb, p, base, cache, qjudge)
        if sa is not None and sb is not None:
            if p.startswith("apc") and p.endswith("prefill"):
                # an arm with another prefill can keep its checkpoints at other places and compute more or less behind a restore: what both computed counts
                most = max(len(sa), len(sb))
                sa, sb = qjudge.common(sa, sb)
                if len(sa) < most:
                    print(
                        f"{b}/{p}: compared on the {len(sa)} of {most} tokens both arms computed"
                    )
            pairs[p] = (sa, sb)
            out[p] = qjudge.compare_scores(sa, sb, boot=boot)
    # the verdict judges the decode paths together too (H133: the noise check left them out, and a sound arm fails there)
    together = qrule.pooled(pairs, boot=boot)
    return out if together is None else out | {qrule.POOLED: together}


def chosen_neutral(
    names: str, *, controls: bool = False
) -> tuple[tuple[Any, ...], ...]:
    """Capture the proven fp32 splits by default, or explicitly named legacy diagnostics.

    Output controls also need their arithmetic-noise host when a caller selects
    only a different arm. Keep that host in the plan rather than failing after
    the captures finish.
    """
    known = {n[0]: n for n in (*NEUTRAL, *DIAGNOSTIC)}
    want = (
        names.split(",")
        if names
        else [n[0] for n in NEUTRAL if n[0].startswith("n-rms")]
    )
    unknown = [n for n in want if n not in known]
    if unknown:
        raise InfraError(f"--neutral {unknown}: known arms are {sorted(known)}")
    if controls and CONTROL_HOST not in want:
        want.append(CONTROL_HOST)
    return tuple(known[n] for n in want)


ANCHORS = REPO_ROOT / "scripts" / "data" / "quality_anchor.json"


def anchor_of(ctx: Ctx, qrule) -> tuple[dict, Path] | str:
    """The fixed long-term reference arm of this model and its records, or why there is none."""
    entry = json.loads(ANCHORS.read_text()).get(ctx.model.name)
    if entry is None or entry["corpus"] != ctx.corpus_sha:
        return f"no long-term anchor for {ctx.model.name} on this corpus"
    records = ROOT / entry["records"]
    if not records.is_dir():
        return f"the anchor's records are gone: {records}"
    if qrule.digest(records) != entry["digest"]:
        return f"the anchor's records changed: {records}"
    if "texts" in entry:
        beside = quality_texts.beside(records)
        if not beside.is_dir() or qrule.digest(beside) != entry["texts"]:
            return f"the anchor's long texts are gone or changed: {beside}"
    return entry, records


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
    qjudge, qplan, qrule = _modules()  # puts scripts/ on the path
    from kldcap import qswitches

    model = model_dir(a.model)
    why = abkld.applicable(str(model), True)
    if why:
        print(f"INCONCLUSIVE: no capture hooks for this model: {why}")
        return EXIT["INCONCLUSIVE"]
    rows, corpus_sha = qplan.corpus()
    from kldcap import qidentity

    level = getattr(a, "level", None) or "change"
    ref_plan = qidentity.sha("main")  # calibration plan, shared across capture levels
    plan_sha = qidentity.sha("main", level=level)
    ctx = Ctx(
        model,
        abkld.checkpoint_identity(model),
        corpus_sha,
        Gpuq(),
        a.mem_gb or mem_gb(model),
        a.priority,
        a.timeout,
        plan_sha=plan_sha,
        suite_identity=True,
        level=level,
        ref_plan=ref_plan,
        label=getattr(a, "label", None) or "quality",
        mem_fixed=bool(a.mem_gb),
        older_ref=quality_teacher.too_large(model) or "",
    )
    if "quality" not in ctx.label:
        raise InfraError(f"--label {ctx.label!r} must contain 'quality'")
    base_arm = resolve_arm("base", a.base)
    everywhere = dict(kv.split("=", 1) for kv in getattr(a, "env", None) or [])
    base = ArmSpec(
        "base",
        base_arm,
        env=everywhere,
        variants=("id", *OUTPUT_CONTROLS) if a.controls else ("id",),
    )
    cand = None
    if not (a.calibrate or a.controls):
        cand = ArmSpec(
            "cand",
            resolve_arm("cand", a.cand, pin=False),
            mode=a.cand_mode,
            env=everywhere | dict(kv.split("=", 1) for kv in a.cand_env),
        )
    if cand:
        try:
            check_base_ancestor(base.arm, cand.arm)
        except InfraError as exc:
            # quality has no override: comparing these trees would attribute
            # the base branch's own work to removals by the candidate.
            raise InfraError(
                "quality pair refused before captures: "
                + str(exc).replace(", or pass --base-not-ancestor-ok", "")
            ) from exc
        print(
            f"quality pair: base {base.arm.commit[:12]} is an ancestor of cand {cand.arm.commit[:12]}"
        )
    refuse_dependency_mismatch(base, cand)
    if cand:
        try:  # before any capture is queued
            diffrun.parse_elsewhere(
                getattr(a, "covered_elsewhere", None) or [], cand.arm.path
            )
            quality_coverage.load(cand.arm.path)
        except diffrun.WaiverError as exc:
            raise InfraError(str(exc)) from exc
    # the long APC servers are expensive (16K-65K-token prefills, a server restart): only the arms that move the prefill attention's split
    # (n-ragged*) capture them, the other neutral arms are declared equal to the base there
    neutral = [
        ArmSpec(
            n,
            base_arm,
            mode,
            everywhere | env,
            skip=skip if n.startswith(EVERY_PATH) else (*skip, *LONG_KINDS),
        )
        for n, mode, env, skip in chosen_neutral(
            getattr(a, "neutral", ""), controls=a.controls
        )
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
        [
            ArmSpec(n, base_arm, mode, everywhere | env)
            for n, mode, env in ENGINE_CONTROLS
        ]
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
        cand.suffix = ".ran"
    if only == ("short",) and ctx.older_ref:
        print(f"INCONCLUSIVE: {ctx.older_ref}, and nothing else judges the short suite")
        return EXIT["INCONCLUSIVE"]
    if only == ("short",) and a.calibrate:
        return quality_short.calibrate(a, ctx, base)
    if cand and only == ("hand",):
        if ctx.older_ref:
            print(
                f"INCONCLUSIVE: {ctx.older_ref}, and nothing else judges the handover cell"
            )
            return EXIT["INCONCLUSIVE"]
        return quality_hand.alone(a, ctx, [base, cand])
    if cand and only == ("short",):
        return quality_short.alone(a, ctx, [base, cand])
    ref_root = (
        ensure_ref(ctx, base_arm, everywhere)
        if ctx.older_ref
        else quality_teacher.ensure(ctx, "main")
    )
    for spec in need:
        ensure(ctx, spec, only)
    if cand and (not only or "rows" in only):
        ensure(ctx, again(base), ("rows",))
    texts = quality_texts.ensure(ctx, need) if quality_texts.wanted(ctx, only) else None
    texts_ref = quality_texts.reference(ctx, only, texts)
    short = (
        cand is not None
        and (not only or "short" in only)
        and not getattr(a, "skip_short", False)
        and not ctx.older_ref  # its judge is the teacher
    )
    main_jobs = dict(ctx.jobs)
    if short:
        assert cand is not None
        quality_short.ensure(ctx, [base, cand])
    if ctx.jobs and a.no_wait:
        print(f"PENDING: {len(ctx.jobs)} jobs queued: " + " ".join(ctx.jobs))
        return EXIT["PENDING"]
    short_jobs = {j: what for j, what in ctx.jobs.items() if j not in main_jobs}
    if ctx.level != "release":  # what fails in the short suite is read by hand (H85)
        ctx.jobs = main_jobs
    bad = collect(ctx)
    if bad:
        print("INCONCLUSIVE: " + "; ".join(bad))
        return EXIT["INCONCLUSIVE"]
    short_bad: list[str] = []
    if short and ctx.level != "release":
        ctx.jobs = short_jobs
        short_bad = collect(ctx)
    try:
        ref = qjudge.load_ref(ref_root) | (
            qjudge.load_ref(texts_ref) if texts_ref else {}
        )
        dirs = {s.name: s.dir(ctx) for s in need}
        beside_texts = (
            [texts, *(quality_texts.beside(d) for d in dirs.values())] if texts else []
        )
        beside = (
            [
                quality_short.teacher_root(ctx),
                *(p for d in dirs.values() for p in quality_short.places(d)),
            ]
            if short
            else []
        )
        if ctx.level != "release" and not short_bad:
            short_bad, _ = capture_health(ctx.gq, beside)
        bad, health = capture_health(
            ctx.gq,
            [
                ref_root,
                *dirs.values(),
                *beside_texts,
                *(beside if ctx.level == "release" else []),
            ],
        )
        ctx.installation = quality_installation.evidence(
            {
                n: [d, quality_texts.beside(d), *quality_short.places(d)]
                for n, d in dirs.items()
            },
            switch_key=qswitches.salt(ROOT),
        )
        print("\n".join(quality_installation.lines(ctx.installation)))
        if bad:
            print(
                "INCONCLUSIVE: "
                + "; ".join(bad)
                + " (delete that directory to capture it again)"
            )
            return EXIT["INCONCLUSIVE"]
        for d in dirs.values():
            qjudge.check_whole(ref, d, qjudge.PATHS)
        twice = [again(base)] if cand else []
        unlike = [x for s in (*need, *twice) for x in other_conditions(base, s, ctx)]
        if short and cand is not None:
            unlike += other_conditions(base, cand, ctx, suites=True)
        if unlike:
            print("INCONCLUSIVE: " + "; ".join(unlike))
            return EXIT["INCONCLUSIVE"]
        print(
            f"capture jobs: {health['jobs']}, contended {health['contended']}, largest job swap {health['max_job_swap_mb']:.0f} MB"
        )
        if a.calibrate or a.controls:
            return check_noise(
                a, ctx, ref, dirs, base, neutral, controls, qjudge, qrule, bool(texts)
            )
        assert cand is not None  # only --calibrate / --controls run without one
        return judge_candidate(
            a,
            ctx,
            ref,
            dirs,
            qjudge,
            qrule,
            base=base,
            cand=cand,
            short_ref=beside[0] if short else None,
            short_bad=short_bad,
            texts=bool(texts),
        )
    except (qjudge.RecordError, RuntimeError) as exc:
        print(f"INCONCLUSIVE: {exc}")
        return EXIT["INCONCLUSIVE"]


def _failing(per: dict[str, dict], qrule) -> list[str]:
    return [p for p, c in per.items() if qrule.judge(c, p).verdict == "FAIL"]


def check_noise(
    a,
    ctx: Ctx,
    ref,
    dirs,
    base: ArmSpec,
    neutral,
    controls,
    qjudge,
    qrule,
    texts: bool = False,
) -> int:
    """The arithmetic-only variants of the base against the base, under the verdict rule: none may FAIL (``qrule.noise_check``)."""
    cache: dict = {}
    per = {
        n.name: compare_arms(
            ref, dirs, "base", "base", "id", n.name, "id", cache, qjudge, a.boot
        )
        for n in neutral
    }
    if texts:
        for name, paths_ in per.items():
            print(f"[{name}]")
            for p in quality_texts.judged(dirs, name):
                # an arm that kept its checkpoints at other places is compared on what both computed
                paths_[p] = quality_texts.compare(ref, dirs, name, paths_.get(p), p, shared=p != quality_texts.JUDGED)  # fmt: skip
                print("\n".join(quality_texts.lines(paths_[p], qrule, p)))
    # n-ulp changes one unit in 1/64 of the unpacked weights: another model, a little further from this checkpoint's exact result, not other arithmetic on the
    # same one. It is a small real loss, so whether the rule refuses it says how sensitive the rule is, not whether it is right
    lossy = {n: per.pop(n) for n in list(per) if n.startswith("n-ulp")}
    alternate = {n: per.pop(n) for n in list(per) if n.startswith("n-ragged")}
    doc = dict(
        model=ctx.model.name,
        corpus=ctx.corpus_sha,
        base=base.arm.key,
        alternate_precision=qrule.noise_check(alternate)["arms"] if alternate else {},
        changed_weights=qrule.noise_check(lossy)["arms"] if lossy else {},
        plan=ctx.ref_plan or ctx.plan_sha,  # the same at every capture level
        at=time.strftime("%Y-%m-%d %H:%M:%S"),
        **qrule.noise_check(per),
    )
    print(
        f"noise check  model={ctx.model.name}  rule {qrule.VERSION}: FAIL above t {qrule.C} and {100 * qrule.FLOOR:.1f} % of the KLD"
    )
    print(
        "NEGATIVE controls: arithmetic-only variants against the base (must not FAIL)"
    )
    for name, arm in doc["arms"].items():
        t = max((j["t"] for j in arm["paths"].values()), default=0.0)
        bad = [p for p, j in arm["paths"].items() if j["verdict"] == "FAIL"]
        print(
            f"  {name:18} moves {100 * arm['moved']:5.1f} % of the tokens   largest t {t:5.2f}   {'FAIL on ' + ','.join(bad) if bad else 'ok'}"
            f"   no PASS on {len(arm['undecided'])} of {len(arm['paths'])} paths {','.join(arm['undecided'])}"
        )
    for name, arm in doc["arms"].items():
        for line in near_limits(arm["paths"], "change", qrule):
            print(f"{line} [{name}]")
    if alternate:
        print("ALTERNATE PRECISION, NOT CALIBRATION (legacy ragged arms):")
        for name, paths_ in doc["alternate_precision"].items():
            print(
                f"  {name}: "
                + "; ".join(
                    f"{p} {j['verdict']} {j['reason']}"
                    for p, j in paths_["paths"].items()
                )
            )
    if lossy:
        print("SMALL REAL LOSSES: one unit changed in 1/64 of the unpacked weights (not neutral; may FAIL)")  # fmt: skip
    for name, arm in doc["changed_weights"].items():
        worst = max(arm["paths"].items(), key=lambda x: x[1]["t"])
        bad = [p for p, j in arm["paths"].items() if j["verdict"] == "FAIL"]
        print(
            f"  {name:18} largest t {worst[1]['t']:5.2f} ({worst[0]})   {'FAIL on ' + ','.join(bad) if bad else 'no FAIL'}"
        )
    if not doc["perturbing"]:
        print(
            "INCONCLUSIVE: no neutral arm really perturbs this model (half of the tokens on most paths): its noise is unknown"
        )
        return EXIT["INCONCLUSIVE"]
    noise_file(ctx).parent.mkdir(parents=True, exist_ok=True)
    noise_file(ctx).write_text(json.dumps(doc, indent=1))
    if a.controls:
        controls_report(ref, dirs, controls, cache, qjudge, qrule, a.boot)
    if not doc["ok"]:
        print(
            "INCONCLUSIVE: the rule does not hold on this model: "
            + "; ".join(doc["failed"])
        )
        return EXIT["INCONCLUSIVE"]
    return 0


def controls_report(ref, dirs, controls, cache, qjudge, qrule, boot) -> None:
    """Known regressions (must FAIL): on how many of the paths each one moves it fails."""
    print("POSITIVE controls (must FAIL)")
    rows = [
        (f"{v} on {host}", host, v)
        for v in OUTPUT_CONTROLS
        for host in ("base", CONTROL_HOST)
    ] + [(f"{c.name} ({c.mode})", c.name, "id") for c in controls]
    for name, host, variant in rows:
        res = compare_arms(
            ref, dirs, "base", "base", "id", host, variant, cache, qjudge, boot
        )
        moved = [p for p, c in res.items() if not c["identical"]]
        fails = _failing(res, qrule)
        print(
            f"  {name:34} FAIL on {len(fails)}/{len(moved)} paths it moves: {','.join(fails)}"
        )


def again(base: ArmSpec) -> ArmSpec:
    """The base a second time, its concurrent rows only."""
    return ArmSpec("again", base.arm, env=base.env, suffix=".again")


def rows_spread(ctx, ref, base: ArmSpec, dirs, rows: dict | None, qjudge) -> list[str]:
    """Rows that decode together join at another step in every run, and a model whose rows are not independent then gives other numbers. How far two captures of the
    base lie apart stands beside the candidate. It decides nothing (``qrule.SE_SCALE`` does)."""
    if not rows or "cmp" not in rows or rows["cmp"]["identical"]:
        return []
    line = "rows: the candidate differs from the base at {:.0f} % of the tokens, KLD {:+.1f} %"  # fmt: skip
    say = lambda c: (100 * c["moved"], 100 * (c["cand"]["kld"] / c["base"]["kld"] - 1))  # noqa: E731
    out = line.format(*say(rows["cmp"]))
    first = qjudge.arm_scores(ref, dirs["base"], "id", "rows")
    second = qjudge.arm_scores(ref, again(base).dir(ctx), "id", "rows")
    if second is None:
        return [out + "; the base was not captured twice: nothing says whether this is the change or the run"]  # fmt: skip
    cmp = qjudge.compare_scores(first, second)
    if cmp["identical"]:
        return [out + "; two captures of the base are identical: IT IS THE CHANGE"]
    return [out + "; two captures of the base differ at {:.0f} %, KLD {:+.1f} %".format(*say(cmp))]  # fmt: skip


def judge_candidate(
    a,
    ctx: Ctx,
    ref,
    dirs,
    qjudge,
    qrule,
    base: ArmSpec,
    cand: ArmSpec,
    short_ref: Path | None = None,
    short_bad: list[str] | None = None,
    texts: bool = False,
) -> int:
    noise = noise_file(ctx)
    never = f"never checked on {ctx.model.name} (corpus {ctx.corpus_sha}): run `yunshu-verify quality {a.model} --base {a.base} --calibrate`"
    checked: dict = (
        json.loads(noise.read_text())
        if noise.is_file()
        else dict(ok=False, failed=[never])
    )
    if noise.is_file() and checked.get("plan") != (ctx.ref_plan or ctx.plan_sha):
        checked = dict(ok=False, failed=[f"its noise check asked other requests (plan {checked.get('plan')}): run `--calibrate` again"])  # fmt: skip
    eng_c = engagement(dirs["cand"])
    eng_b = engagement(dirs["base"])
    per: dict = {}
    pairs: dict = {}
    for p in qjudge.PATHS:
        sb = qjudge.arm_scores(ref, dirs["base"], "id", p)
        sc = qjudge.arm_scores(ref, dirs["cand"], "id", p)
        if sb is None or sc is None:
            per[p] = dict(
                verdict="INCONCLUSIVE",
                reason="no records captured" + (" (path not run)" if a.paths else ""),
            )
            continue
        try:
            cmp = qjudge.compare_scores(sb, sc, boot=a.boot)
            if texts and p in quality_texts.judged(dirs, "cand"):
                cmp = quality_texts.compare(ref, dirs, "cand", cmp, p)
        except qjudge.RecordError as exc:  # it scored other positions: that path has no verdict, the others have
            per[p] = dict(verdict="INCONCLUSIVE", reason=str(exc))
            continue
        pairs[p] = (sb, sc)
        j = qrule.judge(cmp, p, ctx.level)
        why = engaged(p, eng_c) or engaged(p, eng_b)
        if why and j.verdict != "FAIL":
            j.verdict, j.reason = "INCONCLUSIVE", why
        per[p] = dict(verdict=j.verdict, cmp=cmp, reason=j.reason, judged=j.doc())
    together = qrule.pooled(pairs, boot=a.boot)
    if together is not None:
        j = qrule.judge(together, qrule.POOLED, ctx.level)
        per[qrule.POOLED] = dict(
            verdict=j.verdict, cmp=together, reason=j.reason, judged=j.doc()
        )
    # every path captured and every recorded field the same: no knowledge of noise is needed to say so (H133 K3)
    moved = {p for p, r in per.items() if not ("cmp" in r and r["cmp"]["identical"] and r["verdict"] == "PASS")}  # fmt: skip
    identical = not moved
    reasons = []
    brief: dict = {}
    brief_per: dict = {}
    hand: dict = {}
    by_hand: list[str] = []
    if short_ref is None:
        brief_per["short"] = dict(
            verdict="INCONCLUSIVE",
            reason=ctx.older_ref
            or (
                "left out (--skip-short)"
                if getattr(a, "skip_short", False)
                else "not captured"
            ),
        )
    elif short_bad:
        brief_per["short"] = dict(
            verdict="INCONCLUSIVE",
            reason="its captures failed: " + "; ".join(short_bad),
        )
    else:
        try:
            brief = quality_short.judge(
                short_ref,
                {n: quality_short.beside(dirs[n]) for n in ("base", "cand")},
                a.boot,
            )
            hand = quality_hand.judge(ref, dirs, a.boot)
            brief_per = brief["paths"] | hand["paths"]
            # a FAIL of theirs counts as one of the main paths (lead, 12-24, after the calibration); what they cannot decide is read by hand
            reasons += quality_short.reasons(brief, "change")
            reasons += quality_hand.reasons(hand, "change")
            if ctx.level == "release":
                by_hand += quality_short.reasons(brief, ctx.level)
                by_hand += quality_hand.reasons(hand, ctx.level)
        except (qjudge.RecordError, RuntimeError, OSError, ValueError) as exc:
            if ctx.level == "release":
                raise
            brief = {}
            brief_per["short"] = dict(
                verdict="INCONCLUSIVE", reason=f"it could not be judged: {exc}"
            )
    per |= {p: r for p, r in brief_per.items() if r["verdict"] == "FAIL"}
    by_hand += [
        f"{p}: {r['verdict']} {r['reason']}"
        for p, r in brief_per.items()
        if r["verdict"] not in ("PASS", "FAIL")
    ]
    if ctx.level == "release":
        reasons += by_hand
        per |= brief_per
    if unsure := qrule.unreliable(checked, moved):
        reasons.append(
            "the verdict rule does not hold on this model where the candidate moves it: "
            + "; ".join(unsure)
        )
    controls = qrule.positive_controls(ref, dirs["base"], boot=a.boot)
    if texts:
        controls |= quality_texts.control(ref, dirs["base"])
    reasons += qrule.control_lines(controls)
    anchor = anchor_of(ctx, qrule)
    old: dict = {}
    if isinstance(anchor, str):
        if ctx.level == "release":
            reasons.append(f"a release needs the long-term comparison: {anchor}")
    else:
        old = qrule.since(ref, anchor[1], dirs["cand"], boot=a.boot)
        since = f"{anchor[0]['name']} ({anchor[0]['commit']})"
        worse = [p for p, (_, j) in old.items() if j.verdict == "FAIL"]
        if worse:
            reasons.append(
                f"worse than the long-term anchor {since} on {', '.join(worse)}: losses that passed one by one add up"
            )
        unsure = [p for p, (_, j) in old.items() if j.verdict == "INCONCLUSIVE"]
        if unsure and ctx.level == "release":
            reasons.append(
                f"a loss since the long-term anchor {since} is not excluded on {', '.join(unsure)}"
            )
    overall = max((r["verdict"] for r in per.values()), key=lambda v: RANK[v])

    from kldcap import qswitches

    # PASS also needs the captures to have run the change (diffrun.py); FAIL stands whatever ran
    def evidence(*captures: Path) -> diffrun.Evidence:
        return diffrun.judge(
            base.arm.path,
            cand.arm.path,
            list(captures),
            records_differ=any(
                "cmp" in r and not r["cmp"]["identical"] for r in per.values()
            ),
            elsewhere=diffrun.parse_elsewhere(
                getattr(a, "covered_elsewhere", None) or [], cand.arm.path
            ),
            settings=tuple(  # rule 7: the value too, so the report names KEY=VALUE
                sorted(
                    (k, qswitches.display(k, v))
                    for k, v in cand.env.items()
                    if base.env.get(k) != v
                )
            ),
        )

    # a suite that does not decide is no evidence either: 13 paths that never entered the change are identical (H85 M1)
    short_dirs = quality_short.places(dirs["cand"]) if short_ref else []
    main_dirs = [dirs["cand"], *([quality_texts.beside(dirs["cand"])] if texts else [])]
    ran = evidence(*main_dirs, *(short_dirs if ctx.level == "release" else []))
    automatic, test_evidence = quality_coverage.check(
        cand.arm.path, [*ran.missing, *ran.unjudged], python=cand.arm.python
    )
    if automatic:
        ran = evidence(*main_dirs, *(short_dirs if ctx.level == "release" else []))
        diffrun.apply_test_evidence(ran, automatic)
    if test_evidence.get("error"):
        ran.reasons.append(f"automatic coverage: {test_evidence['error']}")
    if short_dirs and ctx.level != "release" and ran.missing:
        still = {u.label() for u in evidence(*main_dirs, *short_dirs).missing}
        only_short = [u.label() for u in ran.missing if u.label() not in still]
        if only_short:
            ran.reasons.append(
                f"{len(only_short)} of them ran in the short suite alone, which does not decide: name the test of each (--covered-elsewhere): "
                + ", ".join(only_short[:8])
                + (" ..." if len(only_short) > 8 else "")
            )
    blind = untraced(ctx, cand)
    if blind and ran.reasons:
        ran.reasons.append(
            f"servers {','.join(blind)} have no record of what they ran (captured by an older tool)"
        )
    reasons += ran.reasons
    if overall == "PASS" and reasons:
        overall = "INCONCLUSIVE"
    report(a, ctx, per | brief_per, overall, eng_c, controls, qrule)
    print("\n".join(rows_spread(ctx, ref, base, dirs, per.get("rows"), qjudge)))
    for p in quality_texts.judged(dirs, "cand") if texts else ():
        if "cmp" in per[p]:
            print("\n".join(quality_texts.lines(per[p]["cmp"], qrule, p)))
    print(
        anchor
        if isinstance(anchor, str)
        else f"since the long-term anchor {since}: "
        + "  ".join(
            f"{p} {'identical' if m['identical'] else j.verdict + ' (loss below ' + _loss(j.upper) + ')'}"
            for p, (m, j) in old.items()
        )
    )
    if brief:
        print("\n".join([*quality_short.lines(brief), *quality_hand.lines(hand)]))
    if identical:
        print("IDENTICAL: every judged path was captured and every recorded field is the base's")  # fmt: skip
    neutrals = len(checked.get("perturbing", []))
    needed = qrule.MIN_NEUTRALS  # arms with other arithmetic that moved this model and passed, before a verdict on it stands alone (lead, 12-24)
    print(
        f"noise check: {neutrals} neutral{'s' if neutrals != 1 else ''} that move this model"
        + (
            ""
            if neutrals >= needed or identical
            else f" ({needed} are needed): READ THIS VERDICT BY HAND"
        )
    )
    if by_hand and ctx.level != "release":
        print(
            "SHORT SUITE, READ BY HAND (it could not decide these; a change of cache restore, cancel, eviction or draft rollback needs its own tests and a second review):"
        )
        print("\n".join(f"  {x}" for x in by_hand))
    print("\n".join(diffrun.lines_of(ran)))
    print("\n".join(diffrun.ways([*main_dirs, *short_dirs], cand.arm.path)))
    for why in reasons:
        print(f"{overall}: {why}")
    switch_salt = qswitches.salt(ROOT)
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{dirs['cand'].name}.json").write_text(
        json.dumps(
            dict(
                overall=overall,
                installed_settings=ctx.installation,
                model=ctx.model.name,
                base=base.arm.commit,
                cand=cand.arm.commit + (f"+{cand.arm.dirty}" if cand.arm.dirty else ""),
                cand_env={
                    k: qswitches.record(k, str(v), switch_salt)
                    for k, v in cand.env.items()
                },
                cand_mode=cand.mode,
                plan=ctx.plan_sha,
                noise=noise.name,
                rule=qrule.VERSION,
                level=ctx.level,
                reference="older arm" if ctx.older_ref else "teacher",
                short_prompts={k: brief[k] for k in ("self", "restored")}
                if brief
                else None,
                anchor=anchor
                if isinstance(anchor, str)
                else dict(
                    anchor[0],
                    paths={
                        p: dict(j.doc(), base=m["base"], cand=m["cand"])
                        for p, (m, j) in old.items()
                    },
                ),
                reasons=reasons,
                read_by_hand=by_hand,
                positive_controls=controls,
                at=time.strftime("%Y-%m-%d %H:%M:%S"),
                change=ran.doc(),
                test_evidence=test_evidence,
                c=qrule.C,
                paths={
                    p: {k: v for k, v in r.items() if k != "cmp"}
                    | ({"cmp": _slim(r["cmp"])} if "cmp" in r else {})
                    for p, r in (per | brief_per).items()
                },
            ),
            default=str,
            indent=1,
        )
    )
    return EXIT[overall]


def _slim(cmp: dict) -> dict:
    out = {k: v for k, v in cmp.items() if k != "autocorr_kld"}
    return out | ({"windows": _slim(out["windows"])} if out.get("windows") else {})


def _loss(x) -> str:
    return "" if x is None else f"{100 * x[0]:.1f}%/{100 * x[1]:.2f}"


def near_limits(judged: dict[str, dict], level: str, qrule) -> list[str]:
    """What passed with less than 5 % of a limit to spare: another draw of the same noise could decide otherwise. It says so and changes nothing."""
    out = []
    for p, j in judged.items():
        if j["verdict"] != "PASS":
            continue
        if j["t"] >= 0.95 * qrule.C:
            out.append(f"NEAR THE LIMIT: {p} ({j['cell']}) t {j['t']:.2f} of {qrule.C}")
        margins = qrule.RELEASE_MARGIN if level == "release" else qrule.MARGIN
        if p.startswith("short") or not j["upper"]:
            continue  # the short suite has margins of its own
        for name, got, most in zip(
            ("KLD", "top-1"), j["upper"], margins[qrule.kind(p)], strict=True
        ):
            if got >= 0.95 * most:
                out.append(
                    f"NEAR THE LIMIT: {p} excludes a {name} loss above {100 * got:.2f} {'%' if name == 'KLD' else 'points'} (margin {100 * most:.2f})"
                )
    return out


def report(
    a, ctx: Ctx, per: dict, overall: str, eng: dict, controls: dict, qrule
) -> None:
    print(
        f"quality {overall}  model={ctx.model.name}  level={ctx.level}  base={a.base} cand={a.cand}{'+' + a.cand_mode if a.cand_mode != 'base' else ''}"
    )
    if ctx.older_ref:
        print(
            f"OLDER REFERENCE: exact in the attention and the GDN recurrence only, because {ctx.older_ref}. It can refuse arithmetic that is better"
            + (": READ THIS FAIL BY HAND" if overall == "FAIL" else "")
        )
    else:
        print("reference: the checkpoint in exact float32 (kldcap/teacher.py)")
    print(
        f"rule {qrule.VERSION}: FAIL above t {qrule.C} and {100 * qrule.FLOOR:.1f} % of the path's KLD; PASS only when the 95 % limit of the loss is under the margin"
    )
    print(
        f"{'path':17}{'tokens':>8}{'KLD base':>10}{'KLD cand':>10}{'top1 base':>10}{'top1 cand':>10}{'t':>6}  {'loss below':>12}  {'would FAIL':>12}  verdict"
    )
    print(f"{'':71}  {'(KLD/top-1 pt: 95 % limit, 4 in 5 times)':>26}")
    for p, x in per.items():
        if "cmp" not in x:
            print(f"{p:17}{'':>82}  {x['verdict']:12} {x['reason']}")
            continue
        m, j = x["cmp"], x["judged"]
        note = (
            "bit-identical to the base on every scored token"
            if m["identical"]
            else f"{x['reason']}"
        )
        print(
            f"{p:17}{m['tokens']:8d}{m['base']['kld']:10.5f}{m['cand']['kld']:10.5f}{m['base']['top1']:10.4f}{m['cand']['top1']:10.4f}{j['t']:6.2f}"
            f"  {_loss(j['upper']):>12}  {_loss(j['detects']):>12}  {x['verdict']:12} {note}"
        )
    for p, x in per.items():
        absolute = (x.get("judged") or {}).get("absolute")
        if absolute and absolute["base_kld"] < 10 * qrule.NATS:
            print(
                f"absolute {p}: KLD change {absolute['kld_change']:+.6g} nats, "
                f"95 % upper {absolute['kld_upper']:+.6g} nats; "
                f"absolute floor {absolute['floor']:.6g} nats"
            )
    for line in near_limits({p: x["judged"] for p, x in per.items() if x.get("judged")}, ctx.level, qrule):  # fmt: skip
        print(line)
    seen = [
        (x["judged"]["detects"], p)
        for p, x in per.items()
        if x.get("judged") and x["judged"]["detects"] and not x["cmp"]["identical"]
    ]
    if seen:
        (kld, _), k_path = max(seen)
        (_, top1), t_path = max(seen, key=lambda s: s[0][1])
        print(
            f"A PASS is not 'no loss': the smallest loss this run would have failed (4 times in 5) is up to {100 * kld:.1f} % KLD ({k_path}) and"
            f" {100 * top1:.2f} top-1 points ({t_path}); per path in the column 'would FAIL'"
        )
    print(
        "positive controls on the base's own records (must FAIL): "
        + "; ".join(
            f"{n} {'FAIL on ' + ','.join(c['failed']) if c['failed'] else 'missed'}"
            for n, c in controls.items()
        )
    )
    for line in qrule.control_costs(controls):
        print(line)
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
                f"engagement {kind}: {len(cells)} requests restored {got[0]}..{got[-1]} tokens (tiers {tiers}), "
                f"rows sharing a batch in {srv.get('rows_shared_steps', 0)} steps"
            )
