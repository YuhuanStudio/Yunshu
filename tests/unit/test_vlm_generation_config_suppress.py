"""generation_config.json ``suppress_tokens`` is the VLM path's default mask; a request's own list wins."""

from __future__ import annotations

import json
from types import SimpleNamespace

import mlx.core as mx

from tests.support.async_events import agen, drain
from yunshu_engine.batch_runner import TokenMaskProcessor
from yunshu_engine.engine import Engine


class Detok:
    def reset(self):
        pass

    def add_token(self, t):
        self.last_segment = f"<{t}>"

    def finalize(self):
        self.last_segment = ""


class Tok:
    detokenizer = Detok()

    def __len__(self):
        return 100


def _engine(tmp_path, suppress):
    if suppress is not None:
        (tmp_path / "generation_config.json").write_text(
            json.dumps({"suppress_tokens": suppress})
        )
    seen = {}

    @agen
    def aiter_tokens(ids, **kw):
        seen.update(kw)
        yield 7

    eng = SimpleNamespace(
        _model_path=str(tmp_path),
        _tokenizer=Tok(),
        _config={},
        _batch_runner=SimpleNamespace(aiter_tokens=aiter_tokens),
        _get_eos_ids=lambda: [2],
        _reasoning_markers=lambda: (None, None, None, None, None),
        _tool_call_marker_id=lambda: None,
        _tool_guide=lambda spec, in_think: None,
        _build_text_constraint=lambda schema: None,
    )
    eng._generation_suppress_ids = lambda: Engine._generation_suppress_ids(eng)
    return eng, seen


def _run(eng, **over):
    kw = dict(
        max_tokens=1,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        seed=None,
        stop=None,
        stop_token_ids=None,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        logit_bias=None,
        json_schema=None,
        enable_thinking=None,
        thinking_budget=None,
        cancel_event=None,
        stats=SimpleNamespace(),
    )
    kw.update(over)
    return drain(Engine._runner_events_impl(eng, mx.array([1, 2, 3]), **kw))


def _masked(seen):
    (proc,) = [
        p for p in seen["logits_processors"] if isinstance(p, TokenMaskProcessor)
    ]
    return set(proc._suppress.tolist())


def test_model_default_suppress_tokens_are_masked(tmp_path):
    eng, seen = _engine(tmp_path, [5, 9, -1, 5000])  # -1 and 5000 are not valid ids
    _run(eng)
    assert _masked(seen) == {5, 9}


def test_request_suppress_tokens_win(tmp_path):
    eng, seen = _engine(tmp_path, [5, 9])
    _run(eng, suppress_tokens=[3])
    assert _masked(seen) == {3}


def test_no_generation_config_adds_no_processor(tmp_path):
    eng, seen = _engine(tmp_path, None)
    _run(eng)
    assert not any(isinstance(p, TokenMaskProcessor) for p in seen["logits_processors"])


def test_hub_id_resolves_to_the_cached_snapshot(tmp_path, monkeypatch):
    """A model loaded by hub id reads the snapshot's generation_config.json (the text path did,
    the VLM path looked for a relative directory named after the repo id and found nothing)."""
    import mlx_lm.utils

    from yunshu_engine import generation_suppress

    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "generation_config.json").write_text(
        json.dumps({"suppress_tokens": [5, 3]})
    )
    monkeypatch.setattr(mlx_lm.utils, "hf_repo_to_path", lambda repo: snap)
    monkeypatch.setattr(generation_suppress, "_DIRS", {})
    eng = SimpleNamespace(_model_path="org/not-a-local-dir", _tokenizer=Tok())
    assert Engine._generation_suppress_ids(eng) == [3, 5]
