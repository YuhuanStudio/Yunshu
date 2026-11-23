"""MODM G2: who reaches the split-invariant guards, in which phase (phase x site table).

Runs the refequiv worker (the real engine on a real checkpoint, one prefill + decode windows) with the split readers
(``gdn_prefill.split_projection / split_math / in_tail / in_prefill_math``) and the census functions wrapped: every call
records (site, phase flags, first caller frame outside ``kernels/``). Prints ``SITE <count> <site> <phase> <caller>`` lines
to stderr at exit. Run it as a gpuq job under the Metal interposer (as refequiv does):

    DYLD_INSERT_LIBRARIES=.../libmetalrt_trace5.dylib python modm_split_sites.py --model DIR --mode mtp --ctx 4096 --prefill-nth 2
"""

from __future__ import annotations

import atexit
import collections
import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

COUNTS: collections.Counter = collections.Counter()


def phase() -> str:
    from yunshu_engine.blocks import span
    from yunshu_engine.kernels import gdn_prefill

    return (
        f"split={int(span.split_active())} tail={int(gdn_prefill._TAIL.get())} "
        f"prefill={int(gdn_prefill._PREFILL.get())}"
    )


def caller() -> str:
    f = sys._getframe(2)
    while f is not None:
        name = f.f_code.co_filename
        if "/yunshu_engine/kernels/" not in name and "modm_split_sites" not in name:
            return f"{name.split('/python/')[-1]}:{f.f_code.co_name}:{f.f_lineno}"
        f = f.f_back
    return "?"


def wrap(owner, attr: str, label: str) -> None:
    fn = getattr(owner, attr)

    @functools.wraps(fn)
    def inner(*a, **k):
        COUNTS[(label, phase(), caller())] += 1
        return fn(*a, **k)

    setattr(owner, attr, inner)


def install() -> None:
    from yunshu_engine.arch.qwen35 import dflash_fast
    from yunshu_engine.blocks import linear
    from yunshu_engine.kernels import attn_prefill, gdn_prefill

    for name in ("split_projection", "split_math", "in_tail", "in_prefill_math"):
        wrap(gdn_prefill, name, f"gdn_prefill.{name}")
    for name in ("fused_conv_silu", "install_fused_conv", "install_norm_scale"):
        if hasattr(gdn_prefill, name):
            wrap(gdn_prefill, name, f"gdn_prefill.{name}")
    for name in ("eligible", "skip_reason"):
        wrap(attn_prefill, name, f"attn_prefill.{name}")
    wrap(linear.LaneLinear, "__call__", "LaneLinear.__call__")
    wrap(dflash_fast.Verifier, "_swiglu_down", "dflash_fast.Verifier._swiglu_down")


def dump() -> None:
    for (site, ph, who), n in sorted(COUNTS.items(), key=lambda kv: (kv[0][0], -kv[1])):
        print(f"SITE {n} {site} | {ph} | {who}", file=sys.stderr, flush=True)


def main() -> int:
    install()
    atexit.register(dump)
    from yunshu_verify.refequiv import worker

    return int(worker.main(sys.argv[1:]) or 0)


if __name__ == "__main__":
    sys.exit(main())
