"""Pure helpers of scripts/research/mlxlm_ref_speed.py (no mlx import)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "mlxlm_ref_speed.py"
)
_spec = importlib.util.spec_from_file_location("mlxlm_ref_speed", _PATH)
assert _spec is not None and _spec.loader is not None
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)


def test_fit_prompt_ids_is_exact_length_and_repeats_base():
    base = [1, 2, 3]
    assert ref.fit_prompt_ids(base, 7) == [1, 2, 3, 1, 2, 3, 1]
    assert ref.fit_prompt_ids(base, 3) == [1, 2, 3]
    assert len(ref.fit_prompt_ids(base, 131072)) == 131072


def test_fit_prompt_ids_rejects_bad_input():
    with pytest.raises(ValueError):
        ref.fit_prompt_ids([1], 0)
    with pytest.raises(ValueError):
        ref.fit_prompt_ids([], 5)


def test_reps_for_measures_131072_once_and_others_default():
    assert ref.reps_for(1024) == 3
    assert ref.reps_for(8192) == 3
    assert ref.reps_for(32768) == 3
    assert ref.reps_for(131072) == 1
    assert ref.reps_for(1024, default=5) == 5


def test_build_row_has_stable_fields_and_rounds():
    row = ref.build_row(
        length=1024,
        rep=2,
        prompt_tokens=1024,
        prompt_tps=1234.56789,
        generation_tokens=128,
        generation_tps=57.123456,
        peak_memory_gb=20.0123456,
        response_peak_memory_gb=20.1,
        sample_text="hello",
    )
    assert row == {
        "length": 1024,
        "rep": 2,
        "prompt_tokens": 1024,
        "prompt_tps": 1234.57,
        "generation_tokens": 128,
        "generation_tps": 57.12,
        "peak_memory_gb": 20.012,
        "response_peak_memory_gb": 20.1,
        "sample_text": "hello",
    }
