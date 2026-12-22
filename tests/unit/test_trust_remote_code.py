"""``YUNSHU_TRUST_REMOTE_CODE`` governs a checkpoint's own tokenizer code on every path, and never asks."""

import json
from types import SimpleNamespace

import pytest

transformers = pytest.importorskip("transformers")

from transformers import AutoTokenizer  # noqa: E402
from transformers import dynamic_module_utils as dyn  # noqa: E402

from yunshu_engine import remote_code  # noqa: E402

CODE = """
from pathlib import Path

from transformers import PreTrainedTokenizer

Path(__file__).with_name("ran").write_text("yes")
Path({marker!r}).write_text("yes")


class TinyTokenizer(PreTrainedTokenizer):
    def __init__(self, **kw):
        super().__init__(**kw)

    def get_vocab(self):
        return {{"a": 0}}

    @property
    def vocab_size(self):
        return 1

    def _tokenize(self, text):
        return list(text)

    def _convert_token_to_id(self, token):
        return 0

    def _convert_id_to_token(self, index):
        return "a"
"""


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_TRUST_REMOTE_CODE", raising=False)
    monkeypatch.setattr(dyn, "HF_MODULES_CACHE", str(tmp_path / "modules"))
    model = tmp_path / "custom-model"
    model.mkdir()
    marker = tmp_path / "code_ran"
    (model / "config.json").write_text(json.dumps({"model_type": "yunshu_tiny"}))
    (model / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "TinyTokenizer",
                "auto_map": {
                    "AutoTokenizer": ["tokenization_tiny.TinyTokenizer", None]
                },
            }
        )
    )
    (model / "tokenization_tiny.py").write_text(CODE.format(marker=str(marker)))
    remote_code.install()
    return model, marker


@pytest.mark.parametrize(
    "passed", [{}, {"trust_remote_code": True}, {"trust_remote_code": False}]
)
def test_refused_by_default_whatever_the_caller_passes(checkpoint, passed, monkeypatch):
    model, marker = checkpoint
    monkeypatch.setattr(
        "builtins.input", lambda *a: pytest.fail("asked on the terminal")
    )
    with pytest.raises(
        remote_code.RemoteCodeRefusedError, match="YUNSHU_TRUST_REMOTE_CODE"
    ):
        with remote_code.explained(model):
            AutoTokenizer.from_pretrained(model, **passed)
    assert not marker.exists()


def test_the_setting_allows_it(checkpoint, monkeypatch):
    model, marker = checkpoint
    monkeypatch.setenv("YUNSHU_TRUST_REMOTE_CODE", "1")
    with remote_code.explained(model):
        tok = AutoTokenizer.from_pretrained(
            model, trust_remote_code=remote_code.trusted()
        )
    assert type(tok).__name__ == "TinyTokenizer" and marker.exists()


def test_the_engine_loader_passes_the_setting(checkpoint):
    pytest.importorskip("mlx.core")
    from mlx_lm.utils import load_tokenizer

    model, marker = checkpoint
    with pytest.raises(remote_code.RemoteCodeRefusedError):
        with remote_code.explained(model):
            load_tokenizer(model, {"trust_remote_code": remote_code.trusted()})
    assert not marker.exists()


def test_a_built_in_class_is_used_even_where_the_caller_passes_true(checkpoint):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    model, marker = checkpoint
    Tokenizer(models.WordLevel({"a": 0}, unk_token="a")).save(
        str(model / "tokenizer.json")
    )
    cfg = json.loads((model / "tokenizer_config.json").read_text())
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    (model / "tokenizer_config.json").write_text(json.dumps(cfg))
    # mlx-vlm and mlx-audio pass True themselves for some families
    with remote_code.explained(model):
        tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    assert isinstance(tok, PreTrainedTokenizerFast)
    assert not marker.exists()


def test_media_is_refused_with_the_reason_while_text_is_served():
    engine = pytest.importorskip("yunshu_engine.engine")
    stub = SimpleNamespace(
        _media_refusal="this model's images need its own code",
        _batch_runner=object(),
        _has_vision=True,
        _processor=None,
        model_name="m",
        get_lora_manager=lambda: None,
    )
    check = engine.Engine._check_request_supported
    check(stub, None, None, {})  # text
    with pytest.raises(ValueError, match="own code"):
        check(stub, ["x.png"], None, {})
