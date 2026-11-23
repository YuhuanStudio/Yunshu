"""A media prompt restored from the prefix cache keeps its mRoPE index (GLM-OCR: hit == cold).

GLM-OCR keeps ``_position_ids`` / ``_rope_deltas`` on the language model and returns no ``rope_deltas`` kwarg, so a row that resumed from a
checkpoint had no mRoPE state and the model numbered the suffix from zero (a repeated OCR page answered differently from the first call,
job modv2-gap-ocr3 vs the APC-off control modv2-gap-ocr4)."""

from types import SimpleNamespace

import mlx.core as mx

from yunshu_engine.round_driver import generic


class _FakeLM:
    def __init__(self):
        self._position_ids = None
        self._rope_deltas = None
        self.index_calls = []

    def get_rope_index(self, ids, image_grid_thw, video_grid_thw, mask):
        self.index_calls.append((int(ids.shape[1]), image_grid_thw, video_grid_thw, mask))
        n = int(ids.shape[1])
        return mx.broadcast_to(mx.arange(n).reshape(1, 1, n) + 5, (3, 1, n)), mx.array([[7]])


def _row(n=12):
    return SimpleNamespace(req=SimpleNamespace(ids=list(range(n))), state=generic.RowState())


def test_the_restored_media_row_gets_the_whole_prompts_index():
    lm, row = _FakeLM(), _row()
    grid = mx.array([[1, 4, 4]])
    feats = SimpleNamespace(kwargs={"image_grid_thw": grid})
    generic.seed_media_rope(lm, row, feats)
    assert lm.index_calls[0][0] == 12 and lm.index_calls[0][1] is grid
    assert row.state.saved["_position_ids"].shape == (3, 1, 12)
    assert int(row.state.saved["_rope_deltas"].item()) == 7


def test_a_model_without_the_state_is_left_alone():
    class _Plain:
        pass

    row = _row()
    generic.seed_media_rope(_Plain(), row, SimpleNamespace(kwargs={}))
    assert row.state.saved == {}
