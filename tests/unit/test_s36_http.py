"""SPEC-36 HTTP check script: the verdict logic and the case list (no server)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

root = Path(__file__).parents[2] / "scripts/research"
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location("s36_http", root / "s36_http.py")
m = importlib.util.module_from_spec(spec)
sys.modules["s36_http"] = m
spec.loader.exec_module(m)


def test_judge_accepts_names_and_codes_and_flags_the_rest():
    ok = {"text": "hi", "language": "English", "words": [{"word": "hi"}]}
    assert m.judge(200, ok, {"status": 200, "language": "en", "words": True}) == []
    assert m.judge(
        200, {"text": "x", "language": "zh"}, {"status": 200, "language": "en"}
    )
    assert m.judge(200, {"text": "x"}, {"status": 200, "words": True}) == ["no words"]
    assert m.judge(500, {}, {"status": 400}) == ["status 500 != 400"]
    assert m.judge(200, {"text": " "}, {"status": 200}) == ["empty text"]


def test_cases_cover_the_cohere_error_and_alias_paths():
    labels = [c[0] for c in m.checks(["cohere-x", "whisper-x"], Path("zh.wav"))]
    assert "cohere-x: language=sw" in labels and "cohere-x: language=zh-CN" in labels
    assert not any(label.startswith("whisper-x: language=sw") for label in labels)
    assert m.main(["--out", "o", "--work", "w", "--zh", "z.wav", "--dry"]) == 0
