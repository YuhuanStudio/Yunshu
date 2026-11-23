"""CPU-only tests for the pure helpers in scripts/research/omni_golden.py."""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/research"))

import omni_golden as og  # noqa: E402


@dataclass
class FakeChunk:
    kind: str
    data: Any


def _audio(*values: float) -> FakeChunk:
    return FakeChunk("audio", np.array(values, dtype=np.float32))


def _turn(ids: list[int], chunks: list[FakeChunk]) -> dict[str, Any]:
    return og.make_turn(ids, chunks)


def _doc(turns_a: list[dict[str, Any]], turns_b: list[dict[str, Any]]) -> dict:
    return og.make_document(
        "/models/a",
        [
            {"name": "text", "turns": turns_a},
            {"name": "chat_a", "turns": turns_b},
        ],
    )


def test_digest_equal_audio_gives_equal_hash_and_samples():
    chunks_a = [_audio(0.1, 0.2), _audio(0.3)]
    chunks_b = [_audio(0.1, 0.2), _audio(0.3)]
    assert og.digest_audio(chunks_a) == og.digest_audio(chunks_b)


def test_digest_hash_ignores_chunk_boundaries():
    whole = og.digest_audio([_audio(0.1, 0.2, 0.3)])
    split = og.digest_audio([_audio(0.1), _audio(0.2, 0.3)])
    assert whole["wav_sha256"] == split["wav_sha256"]
    assert whole["chunk_samples"] == [3]
    assert split["chunk_samples"] == [1, 2]


def test_digest_ignores_text_and_done_chunks():
    chunks = [
        FakeChunk("text", "hi"),
        _audio(0.5),
        FakeChunk("done", {"total_s": 1.0}),
    ]
    assert og.digest_audio(chunks)["chunk_samples"] == [1]


def test_digest_empty_turn_has_no_chunks():
    digest = og.digest_audio([])
    assert digest["chunk_samples"] == []
    assert digest["wav_sha256"] == og.digest_audio([])["wav_sha256"]


def test_compare_equal_goldens_returns_none():
    a = _doc([_turn([1, 2], [_audio(0.1)])], [_turn([3], [_audio(0.2)])])
    b = copy.deepcopy(a)
    assert og.compare(a, b) is None


def test_compare_ignores_model_path():
    a = _doc([_turn([1], [_audio(0.1)])], [])
    b = copy.deepcopy(a)
    b["model_path"] = "/elsewhere/model"
    assert og.compare(a, b) is None


def test_compare_reports_differing_wav():
    a = _doc([_turn([1, 2], [_audio(0.1)])], [])
    b = _doc([_turn([1, 2], [_audio(0.1000001)])], [])
    assert og.compare(a, b) == "prompts[0].turns[0].wav_sha256"


def test_compare_reports_differing_text_ids():
    a = _doc([_turn([1, 2], [_audio(0.1)])], [])
    b = _doc([_turn([1, 3], [_audio(0.1)])], [])
    assert og.compare(a, b) == "prompts[0].turns[0].text_ids"


def test_compare_reports_first_difference_in_order():
    a = _doc([_turn([1], [_audio(0.1)])], [_turn([9], [_audio(0.4)])])
    b = _doc([_turn([2], [_audio(0.2)])], [_turn([9], [_audio(0.5)])])
    # prompt 0 turn 0 differs in text_ids and wav; text_ids is checked first.
    assert og.compare(a, b) == "prompts[0].turns[0].text_ids"


def test_compare_reports_chunk_boundary_difference():
    a = _doc([_turn([1], [_audio(0.1, 0.2)])], [])
    b = _doc([_turn([1], [_audio(0.1), _audio(0.2)])], [])
    assert og.compare(a, b) == "prompts[0].turns[0].chunk_samples"


def test_compare_reports_turn_count_and_prompt_name():
    a = _doc([_turn([1], [_audio(0.1)])], [])
    b = copy.deepcopy(a)
    b["prompts"][0]["name"] = "other"
    assert og.compare(a, b) == "prompts[0].name"
    c = copy.deepcopy(a)
    c["prompts"][0]["turns"].append(_turn([2], [_audio(0.3)]))
    assert og.compare(a, c) == "prompts[0].turns"


def test_compare_reports_prompt_count():
    a = _doc([_turn([1], [_audio(0.1)])], [])
    b = copy.deepcopy(a)
    b["prompts"].pop()
    assert og.compare(a, b) == "prompts"


def test_reply_text_joins_text_chunks_only():
    chunks = [FakeChunk("text", "Hel"), _audio(0.1), FakeChunk("text", "lo")]
    assert og.reply_text(chunks) == "Hello"


def test_prompt_table_has_expected_entries():
    names = [p["name"] for p in og.PROMPTS]
    assert names == ["text", "text_image", "audio_in", "chat_a", "chat_b"]
    assert all(p["turns"] for p in og.PROMPTS)
    assert [len(p["turns"]) for p in og.PROMPTS if p["name"].startswith("chat")] == [
        2,
        2,
    ]


def test_concurrent_mismatch_names_the_first_differing_run():
    golden = {"wav_sha256": "a"}
    assert og.concurrent_mismatch(golden, [{"wav_sha256": "a"}] * 2) is None
    assert (
        og.concurrent_mismatch(golden, [{"wav_sha256": "a"}, {"wav_sha256": "b"}]) == 1
    )


def test_cancel_verdict_accepts_a_prompt_stop_and_names_each_failure():
    assert og.cancel_verdict(6, 2, 1, 2, 0) is None
    assert og.cancel_verdict(6, 2, 0, 2, 0) is None
    assert "only 2" in og.cancel_verdict(2, 2, 0, 2, 0)
    assert "wanted 2" in og.cancel_verdict(6, 1, 0, 2, 0)
    assert "3 audio chunk(s) arrived" in og.cancel_verdict(6, 2, 3, 2, 0)
    assert "driver row" in og.cancel_verdict(6, 2, 0, 2, 1)
