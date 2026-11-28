import sys
from pathlib import Path

from . import Probe

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from yunshu_verify import paths as host  # noqa: E402

M27 = f"{host.MODELS_PRIMARY}/Jundot/Qwen3.8-27B-oQ4e-mtp"

# Skipped: SWEEP4 258 (probe_258_fit submitted), DELTA D1112-03 and conc 195 (CPU decisions).
PROBES = [
    Probe(
        key="mem-clear-cache-257",
        rows=("sweep-257",),
        minutes=20,
        mem_gb=60,
        argv=(
            "python",
            "scripts/research/memg10.py",
            "--model-dir",
            M27,
            "--ctx",
            "65536",
            "--out",
            "2048",
            "--result",
            f"{host.SCRATCH_ROOT}/recover-memg10.json",
        ),
        engage=(
            r"(?m)^base_cold: \d+ tok",
            r"(?m)^base_warm: \d+ tok",
            r"(?m)^clear: \d+ tok",
        ),
        note="cache growth of the VLM path over a long reply, with and without a periodic clear_cache (what a bound on the cache would return)",
    ),
    Probe(
        key="mem-ladder-bf16-int8",
        rows=("sweep-242", "sweep-282"),
        minutes=20,
        mem_gb=50,
        argv=(
            "python",
            "scripts/research/memory_ab.py",
            "--arm",
            "bf16=.",
            "--arm",
            "int8=.",
            "--arm-env",
            "int8:YUNSHU_KV_PRECISION=int8",
            "--model",
            M27,
            "--sizes",
            "8192",
            "32768",
            "--reps",
            "1",
            "--out",
            f"{host.SCRATCH_ROOT}/recover-mem-ladder.jsonl",
        ),
        engage=(r'"arm": "bf16"', r'"arm": "int8"', r'"complete": true'),
        note="peak footprint ladder 8K/32K for the default and int8 KV (242: how far the peak sits from any memory-limit backstop; 282: the KV precision lever). Delete the out file before a rerun (appends)",
    ),
]
