"""``yunshu-verify probe NAME``: the candidate-only probe scripts the old harness launched as stages, each one gpuq job and a validator.

Each probe is a script under ``scripts/research`` that prints its own evidence rows (the last row carries ``complete: true``); the old
stage only chose its arguments and judged the rows. The arguments and the judgements are kept here, unchanged:

``console``       single-node console API correctness (consolefeat_routes.py), six named checks must PASS
``toolparse``     forced / stream / structural / structural-tool calls (toolparse_smoke.py)
``lane_bandwidth`` in-graph projection bandwidth of a DFlash drafter lane (probe_lane_bandwidth.py), no end-to-end verdict
``qwen4_mtp``     native Qwen4 HC / QSA / GDN speculative identity and rollback on a tiny model (qwen4_mtp_probe.py)
``searchrank``    CPU / Core ML / MLX rerank backends finish with finite scores (searchrank_backends.py)
``telemetry``     unprivileged sensor plausibility + request receipt (telemetry_probe.py); ``telemetry-tiny`` on a 0.8B model
``client_compat`` the agent client routes on two small models, tree-pinned (client_compat_routes.py), two jobs in series

Everything else the old harness launched (phaseb, ngram, jump_forward, round-golden, deployment, respfeat, priorart, evals, rerank,
embedding, websearch, tavily, modelprobe, ssd_ttft, ttft_profile, multimodal, snapshot) judges its own rows inside its script; run
those scripts directly under ``scripts/dev/gpuq run`` (docs/guides/VERIFICATION.md lists the commands).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import paths


def read_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


Validator = Callable[[Path], "tuple[bool, str]"]


def console_valid(path: Path):
    rows = read_rows(path)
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
    # gpuq adds device / execution_device / remote_host to every record: require the checks, each PASS, not an exact key set
    missing = sorted(k for k in required if checks.get(k) != "PASS")
    if missing:
        return False, "console route checks missing or failing: " + ", ".join(missing)
    return True, ""


def toolparse_valid(path: Path):
    records = read_rows(path)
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


def lane_bandwidth_valid(path: Path):
    rows = read_rows(path)
    if not rows or rows[-1].get("complete") is not True:
        return False, "missing final complete record"
    cells = [row for row in rows if row.get("phase") == "timing"]
    if {row.get("kind") for row in cells} != {"target", "draft"}:
        return False, "missing target or draft timings"
    groups: dict = {}
    for row in cells:
        if any(
            not isinstance(row.get(k), (int, float))
            or not math.isfinite(row[k])
            or row[k] <= 0
            for k in ("ms", "gbps", "bytes")
        ):
            return False, "invalid timing or traffic"
        groups.setdefault(
            (row.get("kind"), row.get("name"), row.get("bits")), set()
        ).add(row.get("rows"))
    if any(counts != {1, 8, 16, 17, 32} for counts in groups.values()):
        return False, "missing row-count coverage"
    return True, ""


def qwen4_mtp_valid(path: Path):
    rows = read_rows(path)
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
        or {c.get("check") for c in checks} != expected
        or len(checks) != len(expected)
        or any(c.get("passed") is not True for c in checks)
    ):
        return False, "missing or failed native Qwen4 identity/rollback evidence"
    return True, ""


def searchrank_valid(path: Path):
    rows = read_rows(path)
    arms = {row.get("backend"): row for row in rows if "backend" in row}
    ok = bool(
        rows
        and rows[-1].get("complete") is True
        and all(
            arms.get(n, {}).get("status") == "ok"
            for n in ("cpu", "coreml_cpu_ne", "mlx")
        )
    )
    return ok, "All CPU/Core ML/MLX backends must finish with finite scores"


def telemetry_valid(path: Path):
    rows = read_rows(path)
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


def client_routes_valid(path: Path):
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return False, f"missing/invalid route evidence: {exc}"
    required = {"agent-custom-tools", "agent-shell-search", "agent-documents-citations", "agent-anthropic-client-tools", "agent-continuous-usage",
                "agent-template-props", "agent-http-video"}  # fmt: skip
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


@dataclass
class Job:
    """One gpuq job of a probe: argv with ``{out}``, resources, validator."""

    key: str
    argv: list[str]
    validate: Validator
    mem_gb: float = 12
    timeout_min: float = 10
    stall_min: float = 5
    quiet: bool = False
    priority: int | None = None
    device: str = ""
    retries: int = 0
    extra: dict = field(default_factory=dict)


def _py() -> str:
    return sys.executable


def build(name: str, tree: Path, model: str, work: Path) -> list[Job]:
    """The jobs of a probe on the candidate checkout ``tree`` and model checkpoint ``model`` (``work``: scratch for caches)."""
    s = tree / "scripts/research"
    if name == "console":
        return [
            Job(
                "cand",
                [
                    _py(),
                    str(s / "consolefeat_routes.py"),
                    "--model",
                    model,
                    "--src",
                    str(tree / "python"),
                    "--out",
                    "{out}",
                ],
                console_valid,
                12,
                10,
            )
        ]
    if name == "toolparse":
        return [
            Job(
                "cand",
                [
                    "env",
                    f"PYTHONPATH={tree / 'python'}",
                    f"YUNSHU_APC_DISK_DIR={work / 'toolparse-cache'}",
                    _py(),
                    str(s / "toolparse_smoke.py"),
                    "--model",
                    model,
                    "--out",
                    "{out}",
                ],
                toolparse_valid,
                24,
                6,
                3,
            )  # fmt: skip
        ]
    if name == "lane_bandwidth":
        from yunshu_engine import settings

        draft = str(settings.get("YUNSHU_DRAFT") or "")
        if draft in ("", "mtp") or not Path(draft).is_dir():
            raise ValueError(
                f"lane_bandwidth probes a DFlash drafter directory: set YUNSHU_DRAFT to one (got {draft!r}); an MTP-head target has none"
            )
        return [Job("cand", ["env", f"PYTHONPATH={tree / 'python'}", _py(), str(s / "probe_lane_bandwidth.py"), "--target", model, "--draft", draft,
                             "--out", "{out}", "--serial", "--whole-forward"], lane_bandwidth_valid, 24, 8, quiet=True)]  # fmt: skip
    if name == "qwen4_mtp":
        return [
            Job(
                "tiny-native",
                [
                    "env",
                    f"PYTHONPATH={tree / 'python'}",
                    _py(),
                    str(s / "qwen4_mtp_probe.py"),
                    "--out",
                    "{out}",
                ],
                qwen4_mtp_valid,
                3,
                8,
                priority=-1,
                device="m5",
            )
        ]
    if name == "searchrank":
        py = os.environ.get("SEARCHRANK_PY", _py())
        return [Job("backends", ["env", f"PYTHONPATH={tree / 'python'}", py, str(s / "searchrank_backends.py"), "--model", model, "--out", "{out}",
                                 "--cache", str(work / "coreml-cache")], searchrank_valid, 4, 10, quiet=True, device="m5")]  # fmt: skip
    if name in ("telemetry", "telemetry-tiny"):
        tiny = name == "telemetry-tiny"
        m = str(paths.MODELS_PRIMARY / "Qwen3.5-0.8B-MLX-bf16") if tiny else model
        big = (not tiny) and sum(
            f.stat().st_size for f in Path(model).glob("*.safetensors")
        ) / 1e9 >= 20
        return [Job("cand", ["env", f"TFB_YUNSHU_SRC={tree / 'python'}", f"TFB_OUT={work / 'tfb' / name}", _py(), str(s / "telemetry_probe.py"), "--model", m,
                             "--draft", "mtp" if big else "off", "--tokens", "512" if big else "2048", "--out", "{out}"], telemetry_valid, 14 if tiny else 60, 10)]  # fmt: skip
    if name == "client_compat":
        tree_sha = subprocess.check_output(
            ["git", "-C", str(tree), "rev-parse", "HEAD^{tree}"], text=True
        ).strip()
        return [
            Job(m, [_py(), str(s / "client_compat_routes.py"), "--model", str(paths.MODELS_PRIMARY / m), "--tree-sha", tree_sha, "--device", "m3", "--out", "{out}"],
                client_routes_valid, 8, 35, 10, device="m3", extra={"tree_sha": tree_sha})
            for m in ("Qwen3.5-0.8B-MLX-bf16", "mlx-community/Llama-3.1-8B-Instruct-4bit")
        ]  # fmt: skip
    raise KeyError(name)


NAMES = (
    "console",
    "toolparse",
    "lane_bandwidth",
    "qwen4_mtp",
    "searchrank",
    "telemetry",
    "telemetry-tiny",
    "client_compat",
)


def run(
    name: str,
    tree: Path,
    model: str,
    work: Path,
    gq,
    *,
    priority: int = 3,
    log: Callable[[str], None] = print,
) -> tuple[str, list[str], list[str]]:
    """Run the probe's jobs in series; returns (status, reasons, job ids). Status: PASS, FAIL (a validator refused), INFRA (a job did not finish)."""
    work.mkdir(parents=True, exist_ok=True)
    jobs = build(name, tree, model, work)
    ids: list[str] = []
    reasons: list[str] = []
    for j in jobs:
        out = work / f"{name}.{j.key}.jsonl"
        out.write_text("")
        jid = gq.submit(
            f"probe-{name}-{j.key}-{int(time.time()) % 100000}", [a.replace("{out}", str(out)) for a in j.argv], timeout_min=j.timeout_min, stall_min=j.stall_min,
            mem_gb=j.mem_gb, priority=j.priority if j.priority is not None else priority, quiet=j.quiet, out=out, expect_complete=True, device=j.device, cwd=tree,
        )  # fmt: skip
        ids.append(jid)
        log(f"{name}/{j.key}: job {jid}")
        job = gq.wait(jid)
        if job.state != "done" or job.rc != 0:
            return (
                "INFRA",
                [
                    f"{j.key}: job {jid} {job.state} rc={job.rc}: {gq.log_tail(jid, 6)[-300:]}"
                ],
                ids,
            )
        ok, why = j.validate(out)
        if not ok:
            return "FAIL", [f"{j.key}: {why}"], ids
        if j.extra.get("tree_sha"):  # the routes ran against the pinned tree
            data = json.loads(out.read_text())
            if data.get("tree_sha") != j.extra["tree_sha"]:
                return "FAIL", [f"{j.key}: wrong source tree"], ids
    return "PASS", reasons, ids
