"""The word error rate of scripts/research/gemma_audio_compare.py."""

import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[2] / "scripts/research/gemma_audio_compare.py"
spec = importlib.util.spec_from_file_location("gemma_audio_compare", PATH)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_case_and_punctuation_do_not_count_and_a_missed_word_does():
    assert (
        script.score([{"ref": "THE PINEAPPLE TART", "hyp": "The pineapple tart."}]) == 0
    )
    assert script.score([{"ref": "a pine apple", "hyp": "a pineapple"}]) > 0
    assert script.score([{"ref": "one two", "hyp": ""}]) == 1.0
