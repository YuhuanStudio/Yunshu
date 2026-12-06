"""CPU check of the pure helpers of scripts/research/prefill_transient_ab.py."""

from scripts.research import prefill_transient_ab as ab


def test_peak_in_window_and_steady():
    samples = [(0.0, 1.0), (5.0, 10.0), (6.0, 30.0), (7.0, 12.0), (20.0, 2.0)]
    assert ab.peak_in_window(samples, 5.0, 6.0) == 30.0
    assert ab.peak_in_window(samples, 8.0, 9.0) is None
    assert ab.steady_of(samples, 5.0) == 12.0
    assert ab.steady_of(samples, 100.0) is None


def test_prompt_text_is_deterministic_per_tag():
    words = [f"w{i}" for i in range(50)]
    assert ab.prompt_text(words, 100, "8k") == ab.prompt_text(words, 100, "8k")
    assert ab.prompt_text(words, 100, "8k") != ab.prompt_text(words, 100, "32k")
    assert len(ab.prompt_text(words, 100, "8k").split()) == 75
