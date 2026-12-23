"""A model is judged by the engine's load plan before it is downloaded (B-097)."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from yunshu_cli import app
from yunshu_gateway import model_fit
from yunshu_gateway.diagnostics import check_model

GIB = 1024**3
CONFIG = {
    "model_type": "qwen3",
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_hidden_layers": 4,
}


class Hub:
    def __init__(self, gib: float):
        self.size = int(gib * GIB)

    def list_files(self, repo, revision, patterns):
        from yunshu_gateway.downloads import matches

        files = [("model.safetensors", self.size), ("config.json", 100)]
        return [(n, s) for n, s in files if matches(n, patterns)]


@pytest.fixture(autouse=True)
def _mac(monkeypatch, tmp_path):
    """A 36 GiB Mac with a 27 GiB working set, a large disk, no network."""
    monkeypatch.setattr(model_fit, "total_memory_bytes", lambda: 36 * GIB)
    monkeypatch.setattr(model_fit, "working_set_bytes", lambda: 27 * GIB)
    monkeypatch.setattr(model_fit, "_hub_config", lambda repo, revision: CONFIG)
    monkeypatch.setattr(
        model_fit.shutil,
        "disk_usage",
        lambda p: type("U", (), {"free": 500 * GIB})(),
    )
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)


@pytest.mark.parametrize(
    ("gib", "verdict"),
    [(8, "fits"), (21, "tight"), (30, "wont_fit"), (60, "wont_fit")],
)
def test_the_verdict_is_the_engines_plan(gib, verdict):
    fit = model_fit.remote_fit("org/m", hub=Hub(gib))
    assert fit["memory"]["verdict"] == verdict, fit
    assert fit["download_bytes"] == int(gib * GIB) + 100 and fit["disk_ok"]


def test_disk_space_counts_what_is_already_there(tmp_path, monkeypatch):
    target = tmp_path / "t"
    target.mkdir()
    (target / "model.safetensors").write_bytes(b"0" * 50)
    hub = Hub(0)
    hub.size = 50
    assert (
        model_fit.remote_fit("org/m", target=target, hub=hub)["download_bytes"] == 100
    )
    monkeypatch.setattr(
        model_fit.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})()
    )
    assert not model_fit.remote_fit("org/m", target=target, hub=Hub(1))["disk_ok"]


def test_pull_says_it_before_downloading_and_stops(monkeypatch):
    from yunshu_gateway import downloads

    monkeypatch.setattr(downloads, "HFHub", lambda: Hub(60))
    started = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download", lambda **kw: started.append(kw)
    )
    r = CliRunner().invoke(app, ["pull", "org/huge"])
    assert r.exit_code == 1 and started == [], r.output
    out = " ".join(r.output.split())
    assert "does not fit this Mac" in out and "--force" in out
    r = CliRunner().invoke(app, ["--json", "pull", "org/huge"])
    assert json.loads(r.stdout)["fit"]["memory"]["verdict"] == "wont_fit"
    r = CliRunner().invoke(app, ["pull", "org/huge", "--force"])
    assert started, r.output  # the download was attempted


def test_doctor_judges_a_model_that_is_not_downloaded(monkeypatch):
    from yunshu_gateway import downloads

    monkeypatch.setattr(downloads, "HFHub", lambda: Hub(60))
    checks = check_model("org/huge", {}, metadata_only=True, hub=True)
    assert [c.status for c in checks] == ["warn", "fail"], checks
    assert len(check_model("org/huge", {}, metadata_only=True)) == 1


def test_the_route_answers_the_console(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from yunshu_gateway import downloads
    from yunshu_gateway.routers import admin_models

    monkeypatch.setattr(admin_models, "_check_permission", lambda *a: None)
    registry = type("R", (), {"hub": Hub(8)})()
    monkeypatch.setattr(downloads, "get_registry", lambda: registry)
    api = FastAPI()
    api.include_router(admin_models.router, prefix="/v1")
    with TestClient(api) as client:
        got = client.get("/v1/yunshu/downloads/fit", params={"repo": "org/m"})
        assert got.status_code == 200, got.text
        assert got.json()["memory"]["verdict"] == "fits"
        # the patterns a download would use count only the files it would fetch
        some = client.get(
            "/v1/yunshu/downloads/fit",
            params={"repo": "org/m", "allow_patterns": ["*.json"]},
        ).json()
        assert some["download_bytes"] == 100 and some["memory"] is None
        assert client.get("/v1/yunshu/downloads/fit?repo=../x").status_code == 400
