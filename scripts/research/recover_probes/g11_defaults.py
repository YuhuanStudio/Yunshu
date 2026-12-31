import sys
from pathlib import Path

from . import Probe

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from yunshu_verify import paths as host  # noqa: E402

M27 = f"{host.MODELS_PRIMARY}/Jundot/Qwen3.8-27B-oQ4e-mtp"
DSV4 = f"{host.MODELS_PRIMARY}/DeepSeek-V4-Flash-0731-oQ2e-mtp"
RECEIPT = "scripts/research/recover_ab_receipt.py"
OUT = f"{host.SCRATCH_ROOT}/recover-"

# E6: the 27B decode claims (frontend/docs/developers/round-driver.mdx: single request 75.5 -> 87.3 tok/s against 93 for the default lane;
# CLAUDE.md: MTP decode 57 -> 80 tok/s, lossless) as a receipt: spec on == spec off text, plus the tok/s of each arm.
# E9: YUNSHU_GENERIC_HEAD (settings.py decide= names the identity table and ms/round) and YUNSHU_APC_PERSIST.
PROBES = [
    Probe(
        key="receipt-27b-dflash",
        rows=("E6",),
        minutes=20,
        mem_gb=50,
        argv=(
            "python",
            RECEIPT,
            "--model",
            M27,
            "--out-dir",
            OUT + "27b-dflash",
            "--ctx",
            "1024",
            "8192",
            "--off-env",
            "YUNSHU_DRAFT=off",
        ),
        engage=(
            r"RECOVER_AB_RECEIPT ",
            r'"identical": true',
            r'"on": \{"cells": [1-9]',
        ),
        note="default drafter (DFlash2 when present) vs drafting off: identical text, drafted > 0, tok/s per arm",
    ),
    Probe(
        key="receipt-27b-mtp",
        rows=("E6",),
        minutes=20,
        mem_gb=50,
        argv=(
            "python",
            RECEIPT,
            "--model",
            M27,
            "--out-dir",
            OUT + "27b-mtp",
            "--ctx",
            "1024",
            "8192",
            "--on-env",
            "YUNSHU_DRAFT=mtp",
            "--off-env",
            "YUNSHU_DRAFT=off",
        ),
        engage=(
            r"RECOVER_AB_RECEIPT ",
            r'"identical": true',
            r'"on": \{"cells": [1-9]',
        ),
        note="checkpoint MTP head vs drafting off: identical text, drafted > 0, tok/s per arm",
    ),
    Probe(
        key="generic-head-identity",
        rows=("E9",),
        minutes=20,
        mem_gb=60,
        argv=(
            "python",
            "scripts/research/gspec_window_probe.py",
            DSV4,
            "--fix",
            "out=" + OUT + "dsv4-window.json",
        ),
        env={"PYTHONPATH": "python"},
        engage=(r"window_rows marked", r"'bitwise_equal': \d+", r"'top1_flips': \d+"),
        note="decide= identity table: teacher-forced T=1 vs window T=2/4 logits on DeepSeek-V4-Flash with the window rows installed",
    ),
    Probe(
        key="generic-head-speed",
        rows=("E9",),
        minutes=20,
        mem_gb=60,
        argv=(
            "python",
            RECEIPT,
            "--model",
            DSV4,
            "--out-dir",
            OUT + "dsv4-head",
            "--ctx",
            "1024",
            "--on-env",
            "YUNSHU_GENERIC_HEAD=default",
            "--off-env",
            "YUNSHU_GENERIC_HEAD=off",
        ),
        engage=(
            r"RECOVER_AB_RECEIPT ",
            r'"identical": true',
            r'"on": \{"cells": [1-9]',
        ),
        note="head drafting (every greedy row) vs off: identical text, drafted > 0 (the harness also checks spec=head engaged), tok/s per arm. identical=false is the finding that keeps it opt-in",
    ),
    Probe(
        key="apc-persist-cost",
        rows=("E9",),
        minutes=20,
        mem_gb=50,
        argv=(
            "python",
            RECEIPT,
            "--model",
            M27,
            "--out-dir",
            OUT + "persist-cost",
            "--ctx",
            "1024",
            "8192",
            "--on-env",
            "YUNSHU_APC_PERSIST=store",
            "--off-env",
            "YUNSHU_APC_PERSIST=evict",
        ),
        engage=(
            r"RECOVER_AB_RECEIPT ",
            r'"identical": true',
            r'"on": \{"cells": [1-9]',
        ),
        note="writer-thread cost: ttft_s and dec_tps of store vs evict, same text required",
    ),
    Probe(
        key="apc-persist-store-kill",
        rows=("E9",),
        minutes=20,
        mem_gb=50,
        argv=(
            "python",
            "scripts/research/apc_restart_probe.py",
            "--model",
            M27,
            "--work",
            OUT + "persist-store-kill",
            "--ctx-tokens",
            "16384",
            "--stop",
            "kill",
        ),
        env={"YUNSHU_APC_PERSIST": "store"},
        engage=(r"(?m)^first \d+ ", r"(?m)^restart [1-9]\d* "),
        note="store: a killed server restarts with its cache (cached > 0)",
    ),
    Probe(
        key="apc-persist-evict-term",
        rows=("E9",),
        minutes=20,
        mem_gb=50,
        argv=(
            "python",
            "scripts/research/apc_restart_probe.py",
            "--model",
            M27,
            "--work",
            OUT + "persist-evict-term",
            "--ctx-tokens",
            "16384",
            "--stop",
            "term",
        ),
        env={"YUNSHU_APC_PERSIST": "evict"},
        engage=(r"(?m)^first \d+ ", r"(?m)^restart [1-9]\d* "),
        note="evict: only a clean shutdown (SIGTERM) writes; recovery after kill is expected to be lost, so only term is checked",
    ),
]
