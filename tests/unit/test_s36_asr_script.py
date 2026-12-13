"""SPEC-36 measurement script: the scoring helpers (one normaliser for every model) and the clip lists."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "s36_asr", Path(__file__).parents[2] / "scripts/research/s36_asr.py"
)
m = importlib.util.module_from_spec(spec)
sys.modules["s36_asr"] = m
spec.loader.exec_module(m)


def test_edit_distance():
    assert m.edit_distance(list("kitten"), list("sitting")) == 3
    assert m.edit_distance([], ["a"]) == 1


def test_english_normaliser_makes_case_and_numbers_equal():
    pytest.importorskip("transformers")
    if not (m.MODELS_DIR / "whisper-small-mlx/normalizer.json").exists():
        pytest.skip("whisper normalizer.json not present")
    assert m.normalize_en("HELLO, MISTER SMITH") == m.normalize_en("Hello, Mr. Smith!")
    rows = [{"ref": "THE CAT SAT", "hyp": "The cat sat."}, {"ref": "A B", "hyp": "A C"}]
    s = m.score_set(rows, "en")
    assert s["errors"] == 1 and s["ref_units"] == 5


def test_chinese_scoring_is_character_level_after_simplification():
    pytest.importorskip("opencc")
    assert m.normalize_zh("這是，一個 測試。") == "这是一个测试"
    s = m.score_set([{"ref": "这是一个测试", "hyp": "這是一個測試"}], "zh")
    assert s["errors"] == 0


def test_score_mode_prints_rates_and_identity(tmp_path, capsys):
    pytest.importorskip("transformers")
    if not (m.MODELS_DIR / "whisper-small-mlx/normalizer.json").exists():
        pytest.skip("whisper normalizer.json not present")
    rows = []
    for ms in (0, 40):
        for i, hyp in enumerate(("hello there", "good bye")):
            rows.append(
                {
                    "model": "x",
                    "set": "libri",
                    "slice_ms": ms,
                    "file": f"f{i}",
                    "ref": "HELLO THERE" if i == 0 else "GOOD NIGHT",
                    "hyp": hyp,
                    "wall_s": 0.5,
                    "sec": 5.0,
                }
            )
    p = tmp_path / "acc.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    m.mode_score(p)
    out = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert out[0]["metric"] == "WER" and out[0]["rate"] == 0.25 and out[0]["rtf"] == 0.1
    assert out[-1]["identical_sliced_vs_unsliced"] == "2/2"
