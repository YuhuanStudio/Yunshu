"""At what Metal footprint does this machine start to swap? Holds N GiB of live GPU arrays, growing in steps, and after each
step reads the swap file use, the vm_stat swapout counter and the memory pressure level. Prints one line per step (the
heartbeat for gpuq's silent-job guard) and the first footprint whose swapouts exceed ``--limit-mib`` more than the start.

Run under gpuq with --mem-gb above the largest step. The answer is the zero-swap ceiling that memory_admission's gate limit and
ESTREAM's resident-share plan should use instead of the 107.5 GiB working set (MA-A6: GLM-5.3 swapped 34-79 GB below it).

    python scripts/research/swap_onset_probe.py --max-gib 116 --step-gib 4
"""

from __future__ import annotations

import argparse
import re
import subprocess
import time

GIB = 1 << 30


def parse_swapusage(text: str) -> float:
    """``vm.swapusage: total = 5120.00M  used = 3771.94M ...`` -> used MiB."""
    m = re.search(r"used = ([0-9.]+)([MGK])", text)
    if not m:
        raise ValueError(f"no swap use in {text!r}")
    return float(m.group(1)) * {"K": 1 / 1024, "M": 1.0, "G": 1024.0}[m.group(2)]


def parse_swapouts(text: str) -> int:
    """vm_stat's ``Swapouts:`` line -> pages (0 when absent)."""
    m = re.search(r"Swapouts:\s+(\d+)", text)
    return int(m.group(1)) if m else 0


def sample() -> dict:
    swap = subprocess.run(
        ["sysctl", "vm.swapusage"], capture_output=True, text=True, check=True
    ).stdout
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(re.search(r"page size of (\d+) bytes", vm).group(1))
    level = subprocess.run(
        ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "swap_used_mib": parse_swapusage(swap),
        "swapouts_mib": parse_swapouts(vm) * page / (1 << 20),
        "pressure": int(level or 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gib", type=float, default=116.0)
    ap.add_argument("--step-gib", type=float, default=4.0)
    ap.add_argument(
        "--base-metal-gib",
        type=float,
        default=0.0,
        help="hold this much GPU memory first, then grow pageable anonymous memory (random bytes, incompressible) in steps: "
        "the shape of a streamed model (resident weights on the GPU, host buffers and copies outside MLX)",
    )
    ap.add_argument("--settle-s", type=float, default=6.0)
    ap.add_argument(
        "--limit-mib",
        type=float,
        default=256.0,
        help="swapouts above the start that count as the onset",
    )
    a = ap.parse_args()
    import mlx.core as mx

    start = sample()
    print("start", start, flush=True)
    held, held_gib, onset = [], 0.0, None
    chunk = 1 << 28  # 256 Mi float32 elements = 1 GiB
    anon: list = []
    if a.base_metal_gib:
        for _ in range(int(a.base_metal_gib)):
            x = mx.ones((chunk,), dtype=mx.float32) * (len(held) + 1.0)
            mx.eval(x)
            held.append(x)
        print(f"base: {len(held)} GiB on the GPU", flush=True)
    while held_gib < a.max_gib:
        for _ in range(int(a.step_gib)):
            if a.base_metal_gib:
                import numpy as np

                anon.append(
                    np.random.default_rng(len(anon)).integers(
                        0, 255, 1 << 30, dtype=np.uint8
                    )
                )
                continue
            x = mx.ones((chunk,), dtype=mx.float32) * (
                len(held) + 1.0
            )  # touched by a kernel, not a lazy zero
            mx.eval(x)
            held.append(x)
        held_gib += int(a.step_gib)
        time.sleep(a.settle_s)
        now = sample()
        d_out = now["swapouts_mib"] - start["swapouts_mib"]
        print(
            f"{'anon' if a.base_metal_gib else 'metal'} held {held_gib:6.1f} GiB  active {mx.get_active_memory() / GIB:6.1f}  swapouts +{d_out:8.1f} MiB  "
            f"swap used {now['swap_used_mib']:8.1f} MiB  pressure {now['pressure']}",
            flush=True,
        )
        if onset is None and d_out > a.limit_mib:
            onset = held_gib
            print(
                f"ONSET at {held_gib} GiB held (swapouts +{d_out:.0f} MiB)", flush=True
            )
            break
    print(
        "RESULT",
        "swap onset at" if onset else "no swap up to",
        onset or held_gib,
        "GiB",
        flush=True,
    )
    del held


if __name__ == "__main__":
    main()
