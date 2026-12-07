"""The sliding-window block's ``native`` call is bit-identical to the model's own attention forward (Gemma-4 text tiny, mlx-lm classes).

B5 (gemma4_text layer 0 differed 0.50 from stock in the census layer diff): the served layer, the block and the MLP are bit-exact against a clean load
(real gemma-4-e4b-it-bf16 and e2b-4bit too, layers 0-3, GPU jobs 1130-151123 / 151124: 0.0 on prefill and decode), so the difference is the tiny's
unstable sliding-window prefill under stock's own chunking (stock against itself differs by 1.5 between prefill chunk sizes), not the block. This test pins the
block against the module on prefill and two decode steps with a rotating cache.

It runs in its own process: the CPU device of mlx 0.32.x can die with SIGBUS (docs/research/modm/upstream_cpu_prefill_sigbus.md), and a crashed pytest worker
would take other tests with it. A process killed by that signal is run again (up to 4 times)."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.cpu_models import qwen_vocab_gguf

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    qwen_vocab_gguf() is None,
    reason="Qwen vocab GGUF absent: run `python -m tests.support.cpu_models`",
)
def test_native_equals_the_modules_own_forward_on_prefill_and_decode():
    out = ""
    for _ in range(4):
        run = subprocess.run(
            [sys.executable, "-m", "tests.support.zeroadapt_window_native", "gemma4_text", "--layers", "2"],
            capture_output=True, text=True, timeout=600, cwd=REPO,
        )  # fmt: skip
        if run.returncode == 0:
            out = run.stdout
            break
        assert run.returncode in (-10, -11), run.stderr[-400:]
    assert out, "the process died with the known fatal signal on every run"
    diffs = re.findall(
        r"relative max diff prefill ([0-9.e+-]+), decode ([0-9.e+-]+) ([0-9.e+-]+)", out
    )
    assert diffs, out
    assert all(float(v) == 0.0 for row in diffs for v in row), out
