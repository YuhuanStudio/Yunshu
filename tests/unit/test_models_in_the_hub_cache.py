"""A model in the Hugging Face cache sits in a folder named by a commit hash, and a picture model has nothing at its
root: it is listed, told apart and registered all the same."""

import json
import sys
from types import SimpleNamespace

import pytest

from yunshu_engine import model_discovery as md


def _snapshot(cache, repo: str, files: dict[str, str]):
    org, name = repo.split("/")
    root = cache / f"models--{org}--{name}"
    snap = root / "snapshots" / ("a" * 40)
    for rel, text in files.items():
        (snap / rel).parent.mkdir(parents=True, exist_ok=True)
        (snap / rel).write_text(text)
    (root / "refs").mkdir(parents=True, exist_ok=True)
    (root / "refs" / "main").write_text("a" * 40)
    return snap


_PICTURE = {
    "transformer/0.safetensors": "x",
    "text_encoder/0.safetensors": "x",
    "vae/0.safetensors": "x",
    "tokenizer/tokenizer.json": "{}",
}
_KOKORO = {
    "config.json": json.dumps({"istftnet": {}, "plbert": {}}),
    "kokoro-v1_0.safetensors": "x",
}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    from huggingface_hub.utils import _cache_manager

    monkeypatch.setattr(_cache_manager, "HF_HUB_CACHE", str(tmp_path))
    return tmp_path


def test_the_cache_scan_finds_them_and_tells_their_kind(cache):
    _snapshot(cache, "filipstrand/Z-Image-Turbo-mflux-4bit", _PICTURE)
    _snapshot(cache, "mlx-community/Kokoro-82M-bf16", _KOKORO)
    _snapshot(
        cache,
        "mlx-community/whisper-small-mlx",
        {"config.json": '{"model_type": "whisper"}', "weights.npz": "x"},
    )
    _snapshot(cache, "someone/half", {"transformer/0.safetensors": "x"})
    found = {m["name"]: m["type"] for m in md.scan_hf_cache()}
    assert found == {
        "filipstrand/Z-Image-Turbo-mflux-4bit": "IMAGE_GEN",
        "mlx-community/Kokoro-82M-bf16": "TTS",
        "mlx-community/whisper-small-mlx": "ASR",
    }


def test_mlx_audio_is_told_the_repository_s_name(cache, monkeypatch):
    pytest.importorskip("mlx_audio")
    from yunshu_engine.asr_engine import mlx_audio_names

    snap = _snapshot(cache, "mlx-community/Kokoro-82M-bf16", _KOKORO)
    assert "kokoro" in mlx_audio_names(str(snap))["model_name_parts"]
    assert mlx_audio_names(str(cache / "plain")) == {}


def test_a_whisper_without_processor_takes_the_base_one_or_does_not_load(
    cache, monkeypatch
):
    from yunshu_engine.asr_engine import _whisper_processor

    snap = _snapshot(cache, "mlx-community/whisper-large-v3-turbo", {"a": "x"})
    asked = []

    def give(repo, **kwargs):
        assert kwargs == {"local_files_only": True}  # no network on the MLX thread
        asked.append(repo)
        return "processor"

    fake = SimpleNamespace(WhisperProcessor=SimpleNamespace(from_pretrained=give))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    model = SimpleNamespace(_processor=None)
    _whisper_processor(model, str(snap))
    assert model._processor == "processor"
    assert asked == ["openai/whisper-large-v3-turbo"]

    def none(repo, **kwargs):
        raise OSError("offline")

    fake.WhisperProcessor.from_pretrained = none
    with pytest.raises(RuntimeError, match="no processor"):
        _whisper_processor(SimpleNamespace(_processor=None), str(snap))


@pytest.mark.parametrize(
    "repo,files,kind",
    [
        ("mlx-community/Kokoro-82M-bf16", _KOKORO, "TTS"),
        ("filipstrand/Z-Image-Turbo-mflux-4bit", _PICTURE, "IMAGE_GEN"),
    ],
)
def test_they_can_be_registered(cache, monkeypatch, repo, files, kind):
    from fastapi.testclient import TestClient

    from tests.support.gateway_registry import set_engine
    from yunshu_engine.model_manager import ModelManager
    from yunshu_gateway.main import create_app

    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    snap = _snapshot(cache, repo, files)
    app = create_app()
    monkeypatch.setattr(app.state.registry, "model_manager", ModelManager())
    r = TestClient(app).post(
        "/v1/yunshu/models/register", json={"model": repo, "path": str(snap)}
    )
    set_engine(None)
    assert r.status_code == 200, r.text
    assert r.json()["type"] == kind
