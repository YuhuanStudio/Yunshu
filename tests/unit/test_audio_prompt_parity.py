"""The served-vs-stock audio harnesses ask the same question on both arms (SPEC-186).

The Gemma 4 E4B 4-bit WER gap (0.1268 served against 0.0505 stock) was a harness confound, not an engine
fault: the served arm sent [audio, text] while the stock arm sent the bare prompt, which mlx-vlm renders
with the audio marker appended after the text — same weights, different prompts. Proof on the tiny gemma4
checkpoint, whose chat template is byte-identical to E4B's: the engine's render of a [text, audio] message
and mlx-vlm's render of the bare prompt with num_audios=1 are the same ids (the fixed harness compares the
same logical request); the old [audio, text] arrangement renders different ids (the confound, red before
the fix).
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.harness_path import harness_path, load_script
from yunshu_verify import paths


def _harness():
    return load_script("gemma_audio_compare", harness_path("gemma_audio_compare.py"))


def test_the_harness_puts_the_text_part_first():
    m = _harness()
    body = m.audio_body("model", "ZDV9")
    kinds = [part["type"] for part in body["messages"][0]["content"]]
    assert kinds == ["text", "input_audio"]


def _rendered():
    """(ids, engine_render, stock_render, prompt) on the tiny gemma4 checkpoint, or a skip."""
    pytest.importorskip("mlx_vlm")
    from transformers import AutoTokenizer

    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "gemma4"
    if not model.is_dir():
        model = root / "tiny" / "gemma4"
    if not (model / "config.json").is_file():
        pytest.skip("tiny/gemma4 is not installed")
    tok = AutoTokenizer.from_pretrained(str(model))
    if not tok.chat_template:
        pytest.skip("the tiny gemma4 tokenizer carries no chat template")

    from yunshu_engine.engine import Engine

    eng = Engine("/models/test")
    eng._tokenizer = tok
    eng._processor = tok

    def engine_render(content):
        return eng._apply_vlm_template_with_cache(
            [{"role": "user", "content": content}], enable_thinking=False, num_audios=1
        )

    from mlx_vlm.prompt_utils import apply_chat_template

    prompt = _harness().PROMPT
    stock = apply_chat_template(
        SimpleNamespace(tokenizer=tok),
        SimpleNamespace(model_type="gemma4"),
        prompt,
        num_audios=1,
        enable_thinking=False,
    )

    def ids(text):
        return tok.encode(text, add_special_tokens=False)

    return ids, engine_render, stock, prompt


def _parts(prompt):
    audio = {"type": "input_audio", "input_audio": {"data": "DUMMY", "format": "wav"}}
    return [audio], {"type": "text", "text": prompt}


def test_text_first_renders_the_same_prompt_as_stock():
    ids, engine_render, stock, prompt = _rendered()
    audio, text = _parts(prompt)
    assert ids(engine_render([text] + audio)) == ids(stock)


def test_audio_first_rendered_a_different_prompt():
    ids, engine_render, stock, prompt = _rendered()
    audio, text = _parts(prompt)
    assert ids(engine_render(audio + [text])) != ids(stock)
