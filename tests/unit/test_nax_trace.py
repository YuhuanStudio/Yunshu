"""The NAX kernel-name probe's classifier (CPU): a kernel whose name holds "nax" is a matrix-unit kernel."""

import importlib.util
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "nax_trace.py"


def _load():
    spec = importlib.util.spec_from_file_location("nax_trace", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    sys.modules["nax_trace"] = m
    spec.loader.exec_module(m)
    return m


def _profile(*rows):
    return {"top": [{"name": n, "count": c, "total_us": 1.0} for n, c in rows]}


def test_summarize_counts_nax_and_other_dispatches():
    m = _load()
    s = m.summarize(_profile(("affine_qmm_t_nax_bm64", 3), ("rms_norm", 2)))
    assert s["nax_dispatches"] == 3 and s["other_dispatches"] == 2


def test_verdict_reads_the_matrix_class_kernels_only():
    m = _load()
    assert (
        m.verdict(m.summarize(_profile(("affine_qmm_t_nax_x", 1), ("copy", 4))))
        == "nax"
    )
    assert (
        m.verdict(m.summarize(_profile(("affine_qmm_t_bf16", 1), ("copy", 4))))
        == "non-nax"
    )
    assert m.verdict(m.summarize(_profile(("copy", 4)))) == "unknown"
    # a NAX copy kernel must not make a non-NAX matmul look NAX
    assert (
        m.verdict(m.summarize(_profile(("affine_qmv_fast", 1), ("copy_nax_helper", 1))))
        == "non-nax"
    )
