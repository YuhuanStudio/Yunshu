"""`yunshu serve` without a model serves the models directory, each model loaded on first use (B-124)."""

from __future__ import annotations

import importlib
import json

import pytest
import uvicorn
from typer.testing import CliRunner

from yunshu_cli import app
from yunshu_engine import paths, settings

runner = CliRunner()


def _model(directory, partial=False):
    directory.mkdir(parents=True)
    (directory / "config.json").write_text('{"model_type": "qwen3"}')
    (directory / "tokenizer.json").write_text("{}")
    if not partial:
        (directory / "model.safetensors").write_bytes(b"0")


@pytest.fixture
def served(tmp_path, monkeypatch):
    """Run ``serve`` up to the point where uvicorn would take over; returns what it saw."""
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    serve = importlib.import_module("yunshu_cli.serve")
    monkeypatch.setattr(serve, "_check_bind_address", lambda *a: None)
    monkeypatch.setattr(serve, "_start_console_sibling", lambda *a: None)
    monkeypatch.setattr(serve, "_rotate_service_log", lambda: None)
    seen = {}

    def run(*a, **kw):
        seen["multi"] = settings.get_bool("YUNSHU_MULTI_MODEL")
        seen["model"] = settings.get("YUNSHU_MODEL")

    monkeypatch.setattr(uvicorn, "run", run)
    # the command leaves its choices in the process (overrides, YUNSHU_* for children)
    monkeypatch.setattr(serve, "export_environment", lambda env: None)
    monkeypatch.delenv("YUNSHU_MULTI_MODEL", raising=False)
    monkeypatch.setenv("YUNSHU_HF_CACHE_MODELS", "0")  # not this Mac's real cache
    settings.clear_overrides()
    yield seen
    settings.clear_overrides()


def _words(text):
    return " ".join(text.split())


def test_every_model_in_the_directory_is_listed_and_none_loaded(served):
    _model(paths.models_dir() / "org" / "one")
    _model(paths.models_dir() / "two")
    _model(paths.models_dir() / "half", partial=True)
    r = runner.invoke(app, ["serve", "--port", "18999"])
    assert r.exit_code == 0, r.output
    assert served == {"multi": True, "model": None}
    out = _words(r.output)
    assert "one" in out and "two" in out and "each loaded on its first request" in out
    assert "http://127.0.0.1:18999" in r.output


def test_an_empty_directory_says_how_to_get_a_model(served):
    r = runner.invoke(app, ["serve", "--port", "18999"])
    assert r.exit_code == 0, r.output
    assert served["multi"] and "yunshu pull" in _words(r.output)


def test_json_start_event_names_the_directory(served):
    r = runner.invoke(app, ["--json", "serve", "--port", "18999"])
    assert r.exit_code == 0, r.output
    event = json.loads(r.stdout)
    assert event["model"] is None and event["models_dir"] == str(paths.models_dir())


def test_a_named_model_is_served_alone(served):
    _model(paths.models_dir() / "two")
    r = runner.invoke(app, ["serve", "two", "--port", "18999"])
    assert r.exit_code == 0, r.output
    assert served["model"].endswith("two") and not served["multi"]


def test_the_list_is_what_the_server_will_offer(served, monkeypatch):
    """The Hugging Face cache is offered too unless turned off; the listing says so."""
    from yunshu_engine import model_discovery

    monkeypatch.setenv("YUNSHU_HF_CACHE_MODELS", "1")

    def cache(models):
        _model(paths.home() / "snap")
        model_discovery._register(
            models, paths.home() / "snap", name="cached", org=None
        )
        return models

    monkeypatch.setattr(model_discovery, "discover_hf_cache_models", cache)
    r = runner.invoke(app, ["serve", "--port", "18999"])
    assert r.exit_code == 0, r.output
    out = _words(r.output)
    assert "Hugging Face cache" in out and "cached" in out
