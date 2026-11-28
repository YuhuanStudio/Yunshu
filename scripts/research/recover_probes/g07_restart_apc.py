import sys
from pathlib import Path

from . import Probe

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from yunshu_verify import paths as host  # noqa: E402

M27 = f"{host.MODELS_PRIMARY}/Jundot/Qwen3.8-27B-oQ4e-mtp"

# Skipped: prefillk 207 (a CPU read of speed.jsonl), sweep 330 (Responses response.in_progress every 4 s with a 60 s Codex
# TTFT) and sweep 395 (chat.py SDK check): no existing real-server script exercises either, each needs a new script.
PROBES = [
    Probe(
        key="apc-restart-32k-kill",
        rows=("sweep-28",),
        minutes=20,
        mem_gb=50,
        argv=(
            "python",
            "scripts/research/apc_restart_probe.py",
            "--model",
            M27,
            "--work",
            f"{host.SCRATCH_ROOT}/recover-apc-restart32k",
            "--ctx-tokens",
            "32768",
            "--stop",
            "kill",
        ),
        engage=(r"(?m)^first \d+ ", r"(?m)^restart [1-9]\d* "),
        note="kill -9 after the 32K prompt, relaunch on the same HOME: the SSD tier must give cached > 0 (default YUNSHU_APC_PERSIST=store)",
    ),
]
