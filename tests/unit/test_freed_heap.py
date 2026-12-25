"""What macOS keeps of freed heap blocks goes back when asked (B-565): in a process of its own, nothing of it on the GPU."""

import json
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS's allocator")

PROBE = """
import json
import numpy as np
from yunshu_engine.footprint_sampler import return_freed_heap, self_footprint_bytes

MIB = 1 << 20
start = self_footprint_bytes()
rng = np.random.default_rng(1)
kept = np.full(64 * MIB, 7, np.uint8)
blocks = [np.ones(int(n) * MIB, np.uint8) for n in rng.integers(4, 60, 25)]
size = sum(b.nbytes for b in blocks)
del blocks
held = self_footprint_bytes() - start - kept.nbytes
said = return_freed_heap()
left = self_footprint_bytes() - start - kept.nbytes
again = return_freed_heap()
zeros = [np.zeros(n * MIB, np.uint8) for n in (3, 5, 32, 60)]
print(json.dumps(dict(
    size=size, held=held, said=said, left=left, again=again,
    kept=bool((kept == 7).all()), zero=not any(z.any() for z in zeros),
)))
"""


def test_freed_blocks_go_back_and_live_ones_stay():
    out = subprocess.run(
        [sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr[-2000:]
    found = json.loads(out.stdout.splitlines()[-1])
    if found["held"] < found["size"] / 4:
        pytest.skip(f"this macOS keeps no freed blocks: {found}")
    assert found["left"] < found["size"] / 20, found
    assert found["said"] > found["held"] * 0.9, found
    assert found["again"] < 8 << 20, found
    assert found["kept"] and found["zero"], found
