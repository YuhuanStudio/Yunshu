"""An mflux-saved picture model has nothing but folders at its root: one model, complete only with all its parts, and
pulled and registered like any other."""

import json
from pathlib import Path

import pytest

from yunshu_engine.model_discovery import (
    discover_models,
    scan_models_dir,
    weights_complete,
)


def _mflux(root: Path) -> None:
    for part, shards in (("text_encoder", 2), ("transformer", 2), ("vae", 1)):
        (root / part).mkdir(parents=True)
        names = [f"{i}.safetensors" for i in range(shards)]
        for name in names:
            (root / part / name).write_bytes(b"\0" * 16)
        (root / part / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {f"w{i}": n for i, n in enumerate(names)}})
        )
    (root / "tokenizer").mkdir()
    (root / "tokenizer" / "tokenizer.json").write_text("{}")


def _break(root: Path, how: str) -> None:
    if how == "shard":
        (root / "transformer" / "1.safetensors").unlink()
    elif how == "part":
        for f in (root / "vae").iterdir():
            f.unlink()
        (root / "vae").rmdir()
    else:
        partial = root / ".cache" / "huggingface" / "download" / "vae"
        partial.mkdir(parents=True)
        (partial / "x.incomplete").write_bytes(b"")


def test_an_mflux_folder_is_one_picture_model(tmp_path):
    _mflux(tmp_path / "Z-Image-Turbo-mflux-4bit")
    _mflux(tmp_path / "org" / "Z-Image-Turbo-mflux-8bit")
    assert weights_complete(tmp_path / "Z-Image-Turbo-mflux-4bit") == (True, "complete")
    found = discover_models(tmp_path)
    assert sorted(found) == ["Z-Image-Turbo-mflux-4bit", "Z-Image-Turbo-mflux-8bit"]
    assert {m.model_type for m in found.values()} == {"image_gen"}
    assert [m["name"] for m in scan_models_dir(tmp_path)] == [
        "Z-Image-Turbo-mflux-4bit",
        "org/Z-Image-Turbo-mflux-8bit",
    ]


@pytest.mark.parametrize(
    ("how", "why"),
    [
        ("shard", "1 weight shard(s) missing in transformer/"),
        ("part", "no weights in vae/"),
        ("half", "interrupted download"),
    ],
)
def test_an_unfinished_mflux_folder_is_not_a_model_and_neither_are_its_parts(
    tmp_path, how, why
):
    root = tmp_path / "org" / "Z-Image-Turbo-mflux-4bit"
    _mflux(root)
    _break(root, how)
    assert weights_complete(root) == (False, why)
    assert discover_models(tmp_path) == {}
    assert scan_models_dir(tmp_path) == []


@pytest.fixture
def hub(monkeypatch):
    """``snapshot_download`` that writes the fake folder; no network."""
    import huggingface_hub

    state = {"how": None}

    def download(repo_id, local_dir, **_kw):
        _mflux(Path(local_dir))
        if state["how"]:
            _break(Path(local_dir), state["how"])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    return state


@pytest.mark.parametrize("how", [None, "shard"])
def test_pull_and_the_console_download_step(tmp_path, monkeypatch, hub, how):
    from types import SimpleNamespace

    import typer

    from yunshu_cli import model as cli_model
    from yunshu_engine import model_discovery
    from yunshu_gateway.routers import admin_models

    hub["how"] = how
    repo = "filipstrand/Z-Image-Turbo-mflux-4bit"
    monkeypatch.setattr(model_discovery, "scan_hf_cache", lambda: [])
    monkeypatch.setattr(cli_model, "_check_fit", lambda *a: None)
    emitted = []
    monkeypatch.setattr(cli_model, "emit", lambda data, **kw: emitted.append(data))
    if how:
        with pytest.raises(typer.Exit):
            cli_model.pull(repo, str(tmp_path), None, False)
    else:
        cli_model.pull(repo, str(tmp_path), None, False)
        assert emitted[-1]["status"] == "downloaded"
        assert emitted[-1]["type"] == "IMAGE_GEN"

    target = tmp_path / "filipstrand" / "Z-Image-Turbo-mflux-4bit"
    registered = []
    manager = SimpleNamespace(
        list_entries=lambda: [],
        register_model=lambda *a, **kw: registered.append((a, kw)),
    )
    registry = SimpleNamespace(model_manager=manager)
    job = SimpleNamespace(patterns=None, path=str(target), repo=repo)
    if how:
        with pytest.raises(RuntimeError, match="shard"):
            admin_models._on_complete(registry, job)
        assert registered == []
    else:
        admin_models._on_complete(registry, job)
        assert registered[0][0] == (repo, str(target))
        assert registered[0][1]["estimated_bytes"] > 0
