"""No model is asked nothing: every text of a request stands in its prompt (B-585, the class).

For every checkpoint directory with a chat template on this machine (the tiny twins among them): a plain question, a
system line, a tool result and a question beside a picture are rendered as a request is, and each text must be in the
prompt. Tokenizers only; nothing runs on the GPU.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from yunshu_engine.engine import Engine
from yunshu_engine.model_discovery import model_type_of
from yunshu_verify import paths

ROOTS = (
    Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY)),
    paths.MODELS_PRIMARY,
    paths.MODELS_SECONDARY,
)


def _checkpoints() -> list[Path]:
    """Model directories whose tokenizer carries a chat template, a directory or one below a root."""
    found = {}
    for root in ROOTS:
        for depth in ("*", "*/*"):
            for config in root.glob(f"{depth}/tokenizer_config.json"):
                folder = config.parent
                if (
                    (folder / "chat_template.jinja").is_file()
                    or (folder / "chat_template.json").is_file()
                    or '"chat_template"' in config.read_text(errors="ignore")
                ):
                    found[folder.resolve()] = folder
    return sorted(found.values())


CHECKPOINTS = _checkpoints()


def _engine(folder: Path) -> Engine:
    kind = model_type_of(folder).name
    if kind not in ("LLM", "VLM", "OCR"):
        pytest.skip(
            f"not a chat model: {kind}"
        )  # rerankers, transcribers: their own prompts
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(str(folder))
    except Exception as exc:  # noqa: BLE001 - a tokenizer of another loader (audio, image)
        pytest.skip(f"no transformers tokenizer: {type(exc).__name__}")
    if not getattr(tokenizer, "chat_template", None):
        pytest.skip("no chat template")
    engine = Engine(str(folder))
    engine._tokenizer = tokenizer
    engine._processor = tokenizer
    return engine


def _conversations() -> dict[str, tuple[list[dict], str]]:
    """``{case: (messages, the text that must stand in the prompt)}``."""
    question = "Which animal is the zebulon-question about?"
    system = "Answer as the quasar-system line says."
    result = "the kumquat-tool result"
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "a"}'},
    }
    return {
        "question": ([{"role": "user", "content": question}], question),
        "system": (
            [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
            system,
        ),
        "tool result": (
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "name": "read_file",
                    "content": result,
                },
            ],
            result,
        ),
    }


def _render(engine: Any, messages: list[dict], picture: bool) -> str:
    if not picture:
        return engine._format_prompt(messages)
    messages = [
        {
            **messages[0],
            "content": [
                {"type": "image_url", "image_url": {"url": "file:///x.png"}},
                {"type": "text", "text": messages[0]["content"]},
            ],
        }
    ]
    return engine._apply_vlm_template_with_cache(messages)


@pytest.mark.parametrize(
    "folder", CHECKPOINTS, ids=[f"{c.parent.name}/{c.name}" for c in CHECKPOINTS]
)
def test_every_text_stands_in_the_prompt(folder):
    engine = _engine(folder)
    missing = []
    cases = _conversations()
    for case, (messages, text) in cases.items():
        try:
            prompt = _render(engine, messages, picture=False)
        except ValueError:
            assert case != "question", f"{folder}: a plain question does not render"
            continue  # a template that takes no system line or no tool turn
        if text not in prompt:
            missing.append(case)
    sees = (folder / "preprocessor_config.json").is_file()
    if sees:
        messages, text = cases["question"]
        try:
            if text not in _render(engine, messages, picture=True):
                missing.append("picture question")
        except ValueError:
            pass  # a processor file without a picture template (audio)
    assert not missing, f"{folder}: the prompt lacks the text of {missing}"
