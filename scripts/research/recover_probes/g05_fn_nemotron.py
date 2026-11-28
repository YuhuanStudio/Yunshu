import sys
from pathlib import Path

from . import Probe

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from yunshu_verify import paths as host  # noqa: E402

FN = f"{host.MODELS_SECONDARY}/Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp"
NEMO = f"{host.MODELS_SECONDARY}/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit"

# Skipped: SWEEP4 302 (no local NVFP4 global-scale checkpoint exists to serve).
PROBES = [
    Probe(
        key="nemotron-apc-restart",
        rows=("gemmamoeane-306",),
        minutes=20,
        mem_gb=30,
        argv=(
            "python",
            "scripts/research/apc_restart_probe.py",
            "--model",
            NEMO,
            "--work",
            f"{host.SCRATCH_ROOT}/recover-nemotron-apc",
            "--ctx-tokens",
            "16384",
            "--stop",
            "term",
        ),
        engage=(r"(?m)^first \d+ ", r"(?m)^restart [1-9]\d* "),
        note="Nemotron 30B hybrid: a prefix cached after a restart (cached > 0) proves its APC plan, not just that the server ran",
    ),
    Probe(
        key="fn-next-turn-prefill",
        rows=("fn-288",),
        minutes=20,
        mem_gb=70,
        argv=(
            "python",
            "scripts/research/recover_ab_receipt.py",
            "--model",
            FN,
            "--out-dir",
            f"{host.SCRATCH_ROOT}/recover-fn-nextturn",
            "--phases",
            "cold,warm,turn2",
            "--ctx",
            "1024",
            "8192",
            "--on-env",
            "YUNSHU_NEXT_TURN_PREFILL=decode",
            "--off-env",
            "YUNSHU_NEXT_TURN_PREFILL=off",
        ),
        engage=(
            r"RECOVER_AB_RECEIPT ",
            r'"on": \{[^}]*"turn2_cached": \[[1-9]\d*',
        ),
        note="decode vs off on Flash-Next: turn-2 hit tokens of the decode arm must be > 0; identical=false in the receipt is the finding, not a harness fault",
    ),
    Probe(
        key="fn-qsa-select-latency",
        rows=("prefillk-77",),
        minutes=10,
        mem_gb=6,
        argv=("python", "scripts/research/fn_select_latency.py"),
        engage=(r'"fused_ms": [0-9.]+', r"(?m)^complete$"),
        note="fused QSA top-k block select vs the upstream chain at 2048..32768 blocks; the cost to set against the 64K step for the ceiling",
    ),
]
