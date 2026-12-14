"""The keyless probe's judging and summary maths (no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "keyless_probe", Path(__file__).parents[2] / "scripts/research/keyless_probe.py"
)
kp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kp)


def test_judge_answers_and_fact():
    rows = [
        {"title": "台北 氣象", "snippet": "今日 26°C 多雲", "url": "https://x"},
        {"title": "other", "snippet": "", "url": "https://y"},
    ]
    j = kp.judge(rows, r"氣象")
    assert j == {"answers": True, "fact": True}
    assert kp.judge([{"title": "a", "snippet": "b", "url": "c"}], r"paris") == {
        "answers": False,
        "fact": False,
    }


def test_summarise():
    recs = [
        {"ok": True, "rows": 3, "answers": True, "fact": False, "ms": 100},
        {
            "ok": False,
            "rows": 0,
            "answers": False,
            "fact": False,
            "ms": 4000,
            "error": "TimeoutError",
        },
        {"ok": True, "rows": 0, "answers": False, "fact": False, "ms": 200},
        {"ok": True, "rows": 2, "answers": False, "fact": True, "ms": 300},
    ]
    s = kp.summarise(recs)
    assert s["n"] == 4 and s["success"] == 0.5 and s["answers"] == 0.25
    assert s["errors"] == ["TimeoutError"] and s["p95_ms"] == 4000.0


def test_live_data_queries_need_live_data():
    wiki = [
        {
            "title": "Taipei",
            "snippet": "capital city",
            "url": "https://zh.wikipedia.org/wiki/Taipei",
        }
    ]
    assert kp.judge(wiki, r"taipei", "weather")["answers"] is False
    cwa = [
        {
            "title": "Taipei",
            "snippet": "",
            "url": "https://www.cwa.gov.tw/V8/C/W/Town/Town.html",
        }
    ]
    assert kp.judge(cwa, r"x", "weather")["answers"] is True
    news = [{"title": "x", "snippet": "", "url": "https://www.cna.com.tw/news/1"}]
    assert kp.judge(news, r"x", "news")["answers"] is True
    assert kp.judge(wiki, r"taipei", "news")["answers"] is False
