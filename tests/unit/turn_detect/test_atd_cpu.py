"""CPU checks for the Fish ATD streaming frontend and decode chain."""

import json
from pathlib import Path

import numpy as np
import pytest

from yunshu_engine.turn_detect.audio_mel import MelCalibration, StreamingLogMel
from yunshu_engine.turn_detect.decode_chain import (
    BG_SILENT,
    EV_EAGER,
    EV_RESUMED,
    EV_TAKEN,
    EV_TURN_END,
    TURN_TOKEN_ORDER,
    SessionResetPolicy,
    TurnStateMachine,
    TwoChunkAggregator,
)


def test_streaming_mel_chunk_boundaries_and_loudness():
    calibration = MelCalibration(-6.558402478694916)
    pcm = np.random.default_rng(2).normal(0, 0.1, 10480).astype(np.float32)
    whole = StreamingLogMel(calibration)
    assert whole.append(pcm) == 64
    split = StreamingLogMel(calibration)
    for part in np.array_split(pcm, 17):
        split.append(part)
    np.testing.assert_allclose(
        split.history_window(1), whole.history_window(1), atol=1e-6
    )
    assert whole.history_window(2) is None
    louder = StreamingLogMel(calibration)
    louder.append(pcm * 2)
    assert np.mean(louder.history_window(1)[:, -64:]) > np.mean(
        whole.history_window(1)[:, -64:]
    )
    assert np.all(whole.history_window(0)[:, :268] == 0)


def test_turn_state_and_reset():
    state = TurnStateMachine()
    assert state.step(EV_EAGER)[0] == BG_SILENT
    assert state.step(EV_TAKEN)[0] == EV_TAKEN
    assert state.step(EV_EAGER)[0] == EV_EAGER
    assert state.step(EV_RESUMED)[0] == EV_RESUMED
    assert state.step(EV_TURN_END)[0] == EV_TURN_END
    policy = SessionResetPolicy(soft_limit=1, hard_limit=3, quiet_chunks=1)
    assert policy.check_after_chunk(BG_SILENT, True, 1) is None
    assert policy.check_after_chunk(BG_SILENT, True, 1).reason == "quiet"


@pytest.mark.parametrize(
    "name",
    [
        "reference_chunks_preroll4",
        "reference_chunks_preroll0",
        "reference_chunks_multiturn_reset",
    ],
)
def test_reference_decode_chain(name):
    path = (
        Path("/Volumes/Micron/models/fishaudio/realtime1-mini-atd/examples")
        / f"{name}.jsonl"
    )
    if not path.exists():
        pytest.skip("Fish ATD checkpoint fixtures absent")
    aggregator, state = TwoChunkAggregator(), TurnStateMachine()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        token, rule = aggregator.step(
            row["raw"], [row["probs"][key] for key in TURN_TOKEN_ORDER]
        )
        assert (token, rule) == (row["aggregated"], row["aggregator_rule"])
        token, rule = state.step(token)
        assert (token, rule) == (row["decoded"], row["state_machine_rule"])
        if row.get("reset_reason") and not state.turn:
            aggregator.reset()
            state.reset()


@pytest.mark.parametrize("preroll", [0, 1, 4])
def test_chunk_windows_are_independent_of_input_fragmentation(preroll):
    from yunshu_engine.turn_detect.chunks import ChunkWindows

    pcm = np.random.default_rng(7).normal(size=10480).astype(np.float32)
    whole = ChunkWindows(MelCalibration(-6.5584), preroll)
    expected = list(whole.append(pcm))
    split = ChunkWindows(MelCalibration(-6.5584), preroll)
    actual = []
    for part in np.array_split(pcm, 23):
        actual.extend(split.append(part))
    assert len(actual) == len(expected) == preroll + 2
    assert [w.preroll for w in actual] == [True] * preroll + [False] * 2
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a.mel, b.mel, atol=1e-6)


def test_preroll_uses_caller_overhang_and_context_reset():
    from yunshu_engine.turn_detect.chunks import ChunkWindows

    calibration = MelCalibration(-6.5584)
    pcm = np.random.default_rng(13).normal(size=10480).astype(np.float32)
    chunks = ChunkWindows(calibration, 4)
    windows = list(chunks.append(pcm[:5360]))
    reference = StreamingLogMel(calibration)
    reference.append(np.concatenate((np.zeros(4 * 5120, np.float32), pcm[:5360])))
    np.testing.assert_allclose(windows[3].mel, reference.history_window(3))
    np.testing.assert_allclose(windows[4].mel, reference.history_window(4))
    chunks.reset_context()
    following = list(chunks.append(pcm[5360:]))
    assert len(following) == 1
    assert np.all(following[0].mel[:, :268] == 0)


def test_chunk_windows_bound_retained_mel_history():
    from yunshu_engine.turn_detect.chunks import ChunkWindows

    calibration = MelCalibration(-6.5584)
    pcm = np.random.default_rng(31).normal(size=20 * 5120 + 240).astype(np.float32)
    reference = StreamingLogMel(calibration)
    reference.append(pcm)
    chunks = ChunkWindows(calibration, 0)
    for i, window in enumerate(chunks.append(pcm)):
        np.testing.assert_allclose(window.mel, reference.history_window(i), atol=1e-6)
    assert chunks.mel._frames.shape[1] <= 268
