"""scripts/research/lane_prefetch.py: the prefetch source patch (CPU only)."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "lane_prefetch",
    Path(__file__).resolve().parents[2] / "scripts/research/lane_prefetch.py",
)
lp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lp)

BODY = lp.HEAD + "    work();\n  }\n" + lp.TAIL_NEEDLE + "  tail();\n"


def test_depth_zero_is_identity():
    assert lp.prefetch_source(BODY, 0) == BODY


def test_prefetch_inserted_once_with_sink():
    out = lp.prefetch_source(BODY, 4)
    assert out.count("pf_sink ^=") == 1 and "g + 4 < g_end" in out
    assert out.index("uint pf_sink = 0;") < out.index(lp.HEAD) and out.index(
        "M < 0"
    ) < out.index(lp.TAIL_NEEDLE)


def test_unexpected_source_rejected():
    with pytest.raises(ValueError):
        lp.prefetch_source("nothing", 2)
