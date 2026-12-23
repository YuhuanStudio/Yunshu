"""The arithmetic of scripts/research/fish_thinker_quality.py and fish_readaloud.py, without a model."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    path = ROOT / "scripts" / "research" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


quality = load("fish_thinker_quality")
readaloud = load("fish_readaloud")


def test_a_model_against_itself_and_against_another():
    logits = np.array([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]], np.float32)
    same = quality.summarize([quality.compare(logits, logits, np.array([0]))])
    assert same["kl_mean"] == pytest.approx(0, abs=1e-6) and same["top1"] == 1
    assert same["ppl"] == pytest.approx(same["reference_ppl"])
    other = quality.summarize([quality.compare(logits, logits[:, ::-1], np.array([0]))])
    assert other["kl_mean"] > 0.5 and other["top1"] == 0.5
    assert other["ppl"] > other["reference_ppl"]


def test_windows_cover_each_file_from_start_to_end():
    got = quality.chunks_of([list(range(100)), list(range(20))], 10, 3)
    assert got.shape == (6, 10) and got[0][0] == 0 and got[2][-1] == 99
    with pytest.raises(ValueError):
        quality.chunks_of([[1]], 10, 1)


def test_the_corpus_is_in_the_tree():
    for name in quality.CORPUS:
        assert (ROOT / name).is_file(), name


def test_read_aloud_summary():
    row = {"lang": "en", "s_per_char": 0.07, "cer": {"a": 0.0}}
    got = readaloud.summarize(
        [row, row | {"cer": {"a": 0.2}, "s_per_char": 0.2}], ["a"]
    )
    assert got["en"]["a"] == {"cer": 0.1, "worst": 0.2}
    assert got["en"]["worst_s_per_char"] == 0.2


def test_experts_and_errors():
    want = np.array([[4.0, 3.0, 2.0, 1.0]])
    assert quality.same_experts(want, want, 2) == 1
    assert quality.same_experts(want, want[:, ::-1], 2) == 0
    assert quality.same_experts(want, np.array([[4.0, 0.0, 2.0, 1.0]]), 2) == 0.5
    assert quality.relative_error(want * 1.1, want) == pytest.approx(0.1)
