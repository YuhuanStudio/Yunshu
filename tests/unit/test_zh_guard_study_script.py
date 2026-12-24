"""CPU check of scripts/research/zh_guard_study.py (no server, no model)."""

import importlib.util

from tests.support.harness_path import harness_path

spec = importlib.util.spec_from_file_location(
    "zh_guard_study", harness_path("zh_guard_study.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_stray_words_leave_code_names_and_terms_alone():
    text = (
        "電荷不會在節點中 accumulation。Python 的 `len` 函式（node）與 $x_{sum}$ 不算。"
    )
    assert mod.stray_words(text) == ["accumulation"]


def test_gap_is_read_only_at_a_word_taken_after_chinese():
    entries = [
        {"token": "節點", "logprob": -0.1},
        {
            "token": " accumulation",
            "logprob": -2.0,
            "top_logprobs": [{"token": "堆積", "logprob": -0.5}],
        },
        {
            "token": " more",
            "logprob": -1.0,
            "top_logprobs": [{"token": "多", "logprob": -0.2}],
        },
    ]
    assert mod.gaps(entries) == [1.5]


def test_simplified_characters_are_counted():
    assert mod.simplified("这是繁體，對於處理。") == 1
