"""A transcription model that cannot turn tokens into text does not load, and nothing is fetched on the MLX thread."""

import asyncio
import sys
import threading
from types import SimpleNamespace

import pytest

from yunshu_engine import asr_engine


@pytest.mark.parametrize("name", ["_processor", "_tokenizer", "tokenizer"])
def test_a_model_without_its_tokenizer_files_does_not_load(name):
    with pytest.raises(RuntimeError, match="no tokenizer or processor"):
        asr_engine._require_text_reader(SimpleNamespace(**{name: None}))


@pytest.mark.parametrize(
    "model",
    [
        SimpleNamespace(_processor=None, _vocab={1: "a"}),
        SimpleNamespace(_tokenizer=None, _token_list=["a"]),
        SimpleNamespace(),  # a family that keeps its vocabulary in the config
    ],
)
def test_a_model_with_another_reader_loads(model):
    asr_engine._require_text_reader(model)


def test_the_processor_is_fetched_off_the_load_thread(tmp_path, monkeypatch):
    model = tmp_path / "whisper-small-mlx"
    model.mkdir()
    asked = []

    def download(repo, **kwargs):
        asked.append((repo, kwargs["local_dir"], threading.current_thread()))

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download)
    )
    engine = asr_engine.ASREngine(str(model))
    loads = []
    monkeypatch.setattr(
        engine, "_load_sync", lambda: loads.append(threading.current_thread())
    )

    asyncio.run(engine._load_async())

    ((repo, into, fetched_on),) = asked
    assert repo == "openai/whisper-small" and into == str(model)
    assert fetched_on is not loads[0]
