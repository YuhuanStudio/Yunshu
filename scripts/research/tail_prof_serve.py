"""Diagnostic server wrapper (K-05): per-module synchronized timing of a 40..70-row prompt tail on the round driver's
Qwen3.5 lane forward. Prints one ``TAILPROF {json}`` line per tail (inclusive time and call count per module class,
the whole model call, and the LaneLinear projections). Synchronizing every module breaks fusion across modules, so
read the shares, not the absolute wall; the unprofiled wall is the fn_span line of the plain run.
Usage: python tail_prof_serve.py serve -m MODEL --port P   (same arguments as the yunshu CLI)."""

import json
import sys
import time

import mlx.core as mx

from yunshu_engine.arch import manifest
from yunshu_engine.arch.qwen35 import forward

_orig_caps = manifest.caps_view


def caps_view(m):
    out = _orig_caps(m)
    out["fn_trace"] = True
    return out


manifest.caps_view = caps_view

ACC: dict = {}
ACTIVE = {"on": False, "hooked": False}


def _wrap(cls, name):
    original = cls.__call__

    def call(self, *args, **kwargs):
        if not ACTIVE["on"]:
            return original(self, *args, **kwargs)
        mx.synchronize()
        t = time.perf_counter()
        out = original(self, *args, **kwargs)
        mx.eval(out)
        mx.synchronize()
        rec = ACC.setdefault(name, [0.0, 0])
        rec[0] += (time.perf_counter() - t) * 1e3
        rec[1] += 1
        return out

    cls.__call__ = call


def _hook():
    from mlx_vlm.models.qwen3_5 import language as lang

    from yunshu_engine.blocks.linear import LaneLinear

    for name in (
        "Qwen3_5Attention",
        "Qwen3_5GatedDeltaNet",
        "Qwen3_5MLP",
        "Qwen3_5DecoderLayer",
    ):
        _wrap(getattr(lang, name), name)
    _wrap(LaneLinear, "LaneLinear")
    ACTIVE["hooked"] = True


_orig_forward = forward.lane_forward


def lane_forward(language_model, seg, **kw):
    n = int(seg.tokens.shape[0])
    if not 40 <= n <= 70:
        return _orig_forward(language_model, seg, **kw)
    if not ACTIVE["hooked"]:
        _hook()
    ACC.clear()
    ACTIVE["on"] = True
    mx.synchronize()
    t = time.perf_counter()
    try:
        out = _orig_forward(language_model, seg, **kw)
        mx.eval(out)
        mx.synchronize()
    finally:
        ACTIVE["on"] = False
    total = (time.perf_counter() - t) * 1e3
    print(
        "TAILPROF "
        + json.dumps(
            dict(
                len=n,
                start=int(seg.start) if hasattr(seg, "start") else None,
                total_ms=round(total, 2),
                by={k: [round(v[0], 2), v[1]] for k, v in ACC.items()},
            )
        ),
        flush=True,
    )
    return out


forward.lane_forward = lane_forward

from yunshu_cli import main  # noqa: E402

sys.argv[0] = "yunshu"
main()
