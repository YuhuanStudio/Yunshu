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
        self.index_calls.append(
            (int(ids.shape[1]), image_grid_thw, video_grid_thw, mask)
        )
        n = int(ids.shape[1])
        return mx.broadcast_to(mx.arange(n).reshape(1, 1, n) + 5, (3, 1, n)), mx.array(
            [[7]]
        )


def _row(n=12):
    return SimpleNamespace(
        req=SimpleNamespace(ids=list(range(n))), state=generic.RowState()
    )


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


class _GlmLikeLM:
    """GLM-OCR's call: the first call of a row builds the index from ITS ids and the whole prompt's grid."""

    def __init__(self, total):
        self._position_ids = None
        self._rope_deltas = None
        self.total = total
        self.observed = []

    def get_rope_index(self, ids, image_grid_thw, video_grid_thw, mask):
        n = int(ids.shape[1])
        # upstream: "shape mismatch: value array of shape (3,N) could not be broadcast"
        if n != self.total:
            raise ValueError(
                f"shape mismatch: index for {self.total} tokens, chunk of {n}"
            )
        return mx.broadcast_to(mx.arange(n).reshape(1, 1, n) + 3, (3, 1, n)), mx.array(
            [[3]]
        )

    def __call__(self, ids, cache=None, **kwargs):
        offset = len(self.observed)
        n = int(ids.shape[1])
        if self._position_ids is None:
            self._position_ids, self._rope_deltas = self.get_rope_index(
                ids, None, None, None
            )
        self.observed.extend(self._position_ids[0, 0, offset : offset + n].tolist())
        return mx.zeros((1, n, 8))


class _CanvasLikeLM:
    """MiniCPM-V 4.7's contract: the canvas index is built from crop grids inside ``get_input_embeddings``
    and handed to the language model as a ``position_ids`` prompt kwarg; asked for it from token IDs alone
    the family is refused ("require crop grids")."""

    def __init__(self):
        self._position_ids = None
        self._rope_deltas = None
        self.observed = []

    def get_rope_index(self, ids, image_grid_thw, video_grid_thw, mask):
        raise ValueError(
            "MiniCPM-V 4.7 visual positions require crop grids from get_input_embeddings."
        )

    def __call__(self, ids, cache=None, position_ids=None, **kwargs):
        n = int(ids.shape[1])
        # the chunk's own slice of the prompt's index, whatever numbered it
        self.observed.extend(position_ids[0, 0, :n].tolist())
        return mx.zeros((1, n, 8))


def _canvas_row(total):
    from yunshu_engine.round_driver.generic import PromptFeatures

    index = mx.broadcast_to(mx.arange(total).reshape(1, 1, total) + 11, (3, 1, total))
    return _CanvasLikeLM(), SimpleNamespace(
        req=SimpleNamespace(ids=list(range(total)), media=True),
        cache=[],
        features=PromptFeatures(
            {
                "inputs_embeds": mx.zeros((1, total, 8)),
                "position_ids": index,
                "rope_deltas": mx.array([[4]]),
            },
            total,
        ),
        state=generic.RowState(),
    )


def test_a_model_that_hands_its_own_positions_is_not_asked_to_rebuild_them():
    lm, row = _canvas_row(12)
    generic.seed_media_rope(lm, row, row.features)
    # its own index and shift are the state, as after a rebuild (Qwen-VL style models hand both over too)
    assert row.state.saved["_position_ids"] is row.features.kwargs["position_ids"]
    assert int(row.state.saved["_rope_deltas"].item()) == 4


def test_positions_without_their_shift_are_still_rebuilt():
    lm, row = _FakeLM(), _row()
    feats = generic.PromptFeatures(
        {"inputs_embeds": mx.zeros((1, 12, 8)), "position_ids": mx.zeros((3, 1, 12))},
        12,
    )
    generic.seed_media_rope(lm, row, feats)
    assert len(lm.index_calls) == 1 and int(row.state.saved["_rope_deltas"].item()) == 7


def test_a_canvas_models_media_prompt_longer_than_the_chunk_keeps_its_own_positions():
    total = 10
    lm, row = _canvas_row(total)
    generic.prefill(lm, row, 0, 4)
    generic.prefill(lm, row, 4, 8)
    generic.prefill(lm, row, 8, total)
    assert lm.observed == [i + 11 for i in range(total)]


def test_a_media_prompt_longer_than_the_chunk_numbers_every_chunk_from_the_whole_prompts_index():
    from yunshu_engine.round_driver.generic import PromptFeatures

    total = 10
    lm = _GlmLikeLM(total)
    row = SimpleNamespace(
        req=SimpleNamespace(ids=list(range(total)), media=True),
        cache=[],
        features=PromptFeatures(
            {
                "inputs_embeds": mx.zeros((1, total, 8)),
                "image_grid_thw": mx.array([[1, 4, 4]]),
            },
            total,
        ),
        state=generic.RowState(),
    )
    generic.prefill(lm, row, 0, 4)
    generic.prefill(lm, row, 4, 8)
    generic.prefill(lm, row, 8, total)
    assert lm.observed == [i + 3 for i in range(total)]
