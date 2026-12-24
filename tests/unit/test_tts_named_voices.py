"""Which speech engines have voices of their own, decided from the model's ``generate`` (H74)."""

import ast
import importlib.util
import inspect
import types
from pathlib import Path

import pytest

from yunshu_engine.tts_engine import TTSEngine

ROOT = Path(importlib.util.find_spec("mlx_audio").origin).parent / "tts" / "models"


def _generate_args(path):
    """The argument names of ``Model.generate`` read from the source: importing the module would load MLX."""
    for source in sorted(path.glob("*.py")):
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.ClassDef) and node.name == "Model":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "generate":
                        a = item.args
                        return [
                            x.name if hasattr(x, "name") else x.arg
                            for x in a.args + a.kwonlyargs
                        ]
    return None


def _engine(args, model_type, kind=None, calls=None):
    def generate(*_, **__):
        yield None

    generate.__signature__ = inspect.Signature(
        [
            inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY, default=None)
            for n in args
        ]
    )
    config = types.SimpleNamespace(model_type=model_type, tts_model_type=kind)
    engine = TTSEngine.__new__(TTSEngine)
    engine._model = types.SimpleNamespace(generate=generate, config=config)
    return engine


FAMILIES = {
    p.name: args
    for p in ROOT.iterdir()
    if p.is_dir() and (args := _generate_args(p)) is not None
}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_an_engine_without_a_voice_argument_has_no_named_voices(family):
    args = [a for a in FAMILIES[family] if a != "self"]
    named = _engine(args, family, "custom_voice").has_named_voices
    # Drama-3 has no voice; S2 Pro takes one and drops it
    assert named is (
        "voice" in args and family not in ("fish_drama3", "fish_qwen3_omni")
    )


def test_the_speech_engines_were_found_and_the_qwen3_base_type_has_no_voice():
    assert {"spark", "voxcpm", "kokoro", "qwen3_tts"} <= set(FAMILIES)
    args = ["text", "voice", "ref_audio"]
    assert _engine(args, "qwen3_tts", "base").has_named_voices is False
    assert _engine(args, "qwen3_tts", "voice_design").has_named_voices is True
