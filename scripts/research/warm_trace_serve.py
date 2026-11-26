"""Diagnostic server wrapper: forces the round driver's fn_trace telemetry (fn_ttft / fn_span log lines: submit, wait,
ckpt, capture, head, draw, emit, tail per prompt) on any model, then runs the normal CLI entry point. Telemetry only;
no arithmetic changes.  Usage: python warm_trace_serve.py serve -m MODEL --port P"""

import sys

from yunshu_engine.arch import manifest

_orig = manifest.caps_view


def caps_view(m):
    out = _orig(m)
    out["fn_trace"] = True
    return out


manifest.caps_view = caps_view

from yunshu_cli import main  # noqa: E402

sys.argv[0] = "yunshu"
main()
