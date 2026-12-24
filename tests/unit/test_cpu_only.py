"""The CPU-only switch (scripts/dev/cputest): MLX runs on the CPU, a test that needs Metal skips, and a Metal command
buffer that is committed anyway kills the process before it reaches the GPU.

Each case is a child process run through the script, so it holds whether or not this session is CPU-only."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or shutil.which("clang") is None,
    reason="the commit guard is built with clang for Metal",
)


def _child(code: str, *, switch: bool = True) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/python:{ROOT}")
    env.pop("DYLD_INSERT_LIBRARIES", None)
    body = textwrap.dedent(code)
    if switch:
        body = "from tests.support import cpu_only\nassert cpu_only.activate()\n" + body
    else:
        body = "import os\nos.environ.pop('YUNSHU_TEST_CPU', None)\n" + body
    return subprocess.run(
        [str(ROOT / "scripts/dev/cputest"), sys.executable, "-c", body],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_work_on_the_main_and_a_second_thread_commits_nothing():
    got = _child("""
        import threading
        import mlx.core as mx
        import mlx.nn as nn

        def work():
            stream = mx.new_thread_local_stream(mx.default_device())
            with mx.stream(stream):
                layer = nn.quantize
                w = mx.random.normal((8, 64))
                q, s, b = mx.quantize(w, group_size=64, bits=4)
                mx.eval(mx.quantized_matmul(w, q, s, b, group_size=64, bits=4, transpose=True))
                mx.eval(mx.fast.rms_norm(w, None, 1e-5), mx.fast.rope(w[None], 64, traditional=False, base=1e4, scale=1.0, offset=0))
                mx.eval(mx.fast.scaled_dot_product_attention(w[None, None], w[None, None], w[None, None], scale=1.0))

        work()
        t = threading.Thread(target=work)
        t.start()
        t.join()
        assert mx.default_device() == mx.cpu and not mx.metal.is_available()
        print("done")
        """)
    assert got.returncode == 0 and "done" in got.stdout, got.stderr[-2000:]
    assert "NO-GPU" not in got.stderr


@pytest.mark.parametrize(
    "ask",
    [
        "mx.set_default_device(mx.gpu)",
        "mx.stream(mx.gpu)",
        "mx.new_thread_local_stream(mx.gpu)",
        "mx.fast.metal_kernel(name='k', input_names=['a'], output_names=['o'], source='')(inputs=[])",
    ],
)
def test_asking_for_the_gpu_skips_with_the_reason(ask):
    got = _child(f"""
        import mlx.core as mx
        import pytest

        try:
            {ask}
        except pytest.skip.Exception as skipped:
            print(skipped.msg)
        """)
    assert got.returncode == 0 and "needs Metal" in got.stdout, got.stderr[-2000:]


def test_a_commit_that_slips_past_kills_the_process_before_the_gpu():
    """The negative control of the guard: without it, the first test proves nothing."""
    got = _child(
        """
        import mlx.core as mx

        mx.eval(mx.ones(4, stream=mx.gpu) + 1)
        print("ran on the GPU")
        """,
        switch=False,
    )
    assert got.returncode != 0 and "ran on the GPU" not in got.stdout
    assert "NO-GPU: a Metal command buffer was committed" in got.stderr, got.stderr[
        -2000:
    ]
