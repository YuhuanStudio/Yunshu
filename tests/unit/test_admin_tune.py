"""The console's speculation-tuning routes: modes offered, one job at a time, the user's prompts and options reach the command."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from yunshu_engine import spec_tune
from yunshu_gateway import tune_job
from yunshu_gateway.routers import admin_tune


@pytest.fixture
def client(monkeypatch, tmp_path):
    app = FastAPI()
    app.state.registry = SimpleNamespace()
    app.include_router(admin_tune.router, prefix="/v1")
    model = tmp_path / "m"
    model.mkdir()
    monkeypatch.setattr(
        admin_tune, "resolve_model_path", lambda registry, model_id: model
    )
    monkeypatch.setattr(admin_tune, "_check_permission", lambda request, level: None)
    monkeypatch.setattr(
        spec_tune,
        "available_modes",
        lambda path, models_dir=None: [
            spec_tune.Mode("off", "off", "no drafting"),
            spec_tune.Mode("mtp", "mtp", "the checkpoint's MTP head"),
        ],
    )
    started = []

    class Job:
        model_path = str(model)

        def state(self):
            return "running"

        def poll(self):
            return {
                "state": "running",
                "progress": ["off: starting the server"],
                "result": None,
                "model_path": str(model),
                "elapsed_s": 1.0,
            }

    def start(path, args):
        started.append((path, args))
        monkeypatch.setattr(tune_job, "_JOB", Job())
        return Job()

    monkeypatch.setattr(tune_job, "_JOB", None)
    monkeypatch.setattr(tune_job, "start", start)
    return TestClient(app), started, model


def test_the_status_lists_the_modes_the_model_offers(client):
    http, _, model = client
    got = http.get("/v1/yunshu/models/m/tune/spec").json()
    assert (
        got["tunable"]
        and [m["name"] for m in got["modes"]] == ["off", "mtp"]
        and got["job"] is None
    )


def test_a_start_passes_rows_lengths_the_write_flag_and_the_users_prompts_to_the_command(
    client,
):
    http, started, model = client
    body = {
        "prompts": ["my first\nprompt", "second"],
        "rows": [1, 2],
        "tokens": [256, 2048],
        "write": True,
    }
    resp = http.post("/v1/yunshu/models/m/tune/spec", json=body)
    assert resp.status_code == 202 and resp.json()["job"]["state"] == "running"
    path, args = started[0]
    assert path == model
    assert args[:4] == ["--rows", "1,2", "--tokens", "256,2048"] and "--write" in args
    prompts = Path(args[args.index("--prompts") + 1]).read_text().splitlines()
    assert prompts == ["my first prompt", "second"]  # one line per prompt


def test_a_second_start_while_one_runs_is_refused(client, monkeypatch):
    http, _, _ = client

    def busy(path, args):
        raise RuntimeError("a speculation tuning job is already running")

    monkeypatch.setattr(tune_job, "start", busy)
    assert http.post("/v1/yunshu/models/m/tune/spec").status_code == 409


def test_a_model_with_only_spec_off_cannot_be_tuned(client, monkeypatch):
    http, _, _ = client
    monkeypatch.setattr(
        spec_tune,
        "available_modes",
        lambda path, models_dir=None: [spec_tune.Mode("off", "off")],
    )
    assert http.post("/v1/yunshu/models/m/tune/spec").status_code == 400
