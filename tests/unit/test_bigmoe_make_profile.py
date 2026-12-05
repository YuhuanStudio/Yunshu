"""bigmoe_make_profile.py: a held-out profile leaves the named source files out and loads as an engine profile (numpy only)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from yunshu_engine import expert_policy as ep

_SPEC = importlib.util.spec_from_file_location(
    "bigmoe_make_profile",
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "bigmoe_make_profile.py",
)
mk = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mk)

E = 8


def _trace(path):
    arrays = {}
    for sid, expert in (
        ("agent_agent-8k-0@0", 1),
        ("agent_agent-8k-1@0", 2),
        ("code_code-8k-0@4096", 3),
    ):
        arrays[f"d/{sid}/0"] = np.full((5, 2), expert, dtype=np.int16)
        # prefill rows are not decode traffic
        arrays[f"p/{sid}/0"] = np.full((9, 2), 7, dtype=np.int16)
    meta = dict(layers=[0], num_experts={"0": E}, top_k={"0": 2})
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)


def test_stem_of_a_session_is_its_source_file():
    assert (
        mk.stem("agent_agent-8k-0@4096") == "agent-8k-0"
        and mk.stem("code_code-32k-0@0") == "code-32k-0"
    )


def test_excluded_sources_are_left_out_and_prefill_is_ignored(tmp_path):
    _trace(tmp_path / "t.npz")
    counts, used = mk.build(str(tmp_path / "t.npz"), {"agent-8k-0"})
    assert used == ["agent_agent-8k-1@0", "code_code-8k-0@4096"]
    assert (
        counts[0][1] == 0
        and counts[0][2] == 10
        and counts[0][3] == 10
        and counts[0][7] == 0
    )


def test_the_output_is_an_engine_profile(tmp_path):
    _trace(tmp_path / "t.npz")
    assert mk.main.__module__ == "bigmoe_make_profile"
    import sys

    argv = sys.argv
    sys.argv = [
        "x",
        str(tmp_path / "t.npz"),
        str(tmp_path / "p.npz"),
        "--exclude",
        "agent-8k-0",
    ]
    try:
        assert mk.main() == 0
    finally:
        sys.argv = argv
    model = tmp_path / "m"
    model.mkdir()
    (model.parent / (model.name + ep.PROFILE_SUFFIX)).write_bytes(
        (tmp_path / "p.npz").read_bytes()
    )
    prof = ep.load_profile(model)
    assert prof is not None and prof[0].shape == (E,) and prof[0][2] == 10


def test_prefill_and_decode_blend_with_equal_weight(tmp_path):
    _trace(tmp_path / "t.npz")
    counts, _ = mk.build(str(tmp_path / "t.npz"), {"agent-8k-0"}, "pd")
    c = counts[0]
    # decode: 10 picks each on experts 2 and 3; prefill: 2 sessions x 9 rows x 2 picks = 36 picks on expert 7, scaled to the decode total (20)
    assert c[2] == 10 and c[3] == 10 and abs(c[7] - 20.0) < 1e-9
    only_p, _ = mk.build(str(tmp_path / "t.npz"), {"agent-8k-0"}, "p")
    assert only_p[0][7] == 36 and only_p[0][2] == 0
    with pytest.raises(ValueError):
        mk.build(str(tmp_path / "t.npz"), set(), "x")
