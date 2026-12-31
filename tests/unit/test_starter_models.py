"""F12: the starter list only names checkpoints with a passing receipt and picks by memory."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from yunshu_cli import model as model_cli
from yunshu_gateway import starters

SUPPORT = (
    Path(__file__).resolve().parents[2] / "frontend/docs/guides/model-support.mdx"
).read_text()


def _receipt(name: str) -> list[str]:
    row = next(x for x in SUPPORT.splitlines() if x.startswith(f"| `{name}`"))
    return [c.strip() for c in row.strip("|").split("|")]


def test_every_starter_has_a_passing_receipt_row():
    for s in starters.STARTERS:
        cells = _receipt(s.receipt)
        assert s.repo.endswith(s.receipt)
        assert cells[2:6] == ["pass"] * 4, (s.repo, cells)  # load, chat, stream, tools


def test_fit_follows_memory():
    by_repo = lambda ram: {r["repo"]: r["fits"] for r in starters.starters_for(ram)}  # noqa: E731
    assert not any(by_repo(4).values())
    small = by_repo(8)
    assert (
        small["mlx-community/Qwen3.5-0.8B-MLX-bf16"]
        and not small["mlx-community/Qwen3.5-9B-MLX-4bit"]
    )
    assert all(by_repo(128).values())


def test_one_starter_is_recommended():
    pick = lambda ram: [
        r["repo"] for r in starters.starters_for(ram) if r["recommended"]
    ]  # noqa: E731
    assert pick(4) == []
    assert pick(64) == ["mlx-community/Qwen3.5-9B-MLX-4bit"]


def test_cli_lists_starters_as_json(monkeypatch):
    monkeypatch.setattr(
        "yunshu_gateway.diagnostics.common._sysctl", lambda key: str(16 * 1024**3)
    )
    monkeypatch.setattr(
        "yunshu_gateway.model_fit.total_memory_bytes", lambda: 16 * 1024**3
    )
    monkeypatch.setattr(
        "yunshu_gateway.model_fit.working_set_bytes", lambda: 12 * 1024**3
    )
    got = []
    monkeypatch.setattr(model_cli, "is_json", lambda: True)
    monkeypatch.setattr(model_cli, "emit", got.append)
    r = CliRunner().invoke(model_cli.model_app, ["starters"])
    assert r.exit_code == 0, r.output
    (data,) = got
    assert data["ram_gb"] == 16
    (pick,) = [x for x in data["starters"] if x["recommended"]]
    assert pick["repo"] == "mlx-community/Qwen3.5-9B-MLX-4bit"


def test_a_first_run_with_nothing_on_disk_offers_the_starters(tmp_path, monkeypatch):
    import importlib

    from yunshu_cli import app

    setup = importlib.import_module("yunshu_cli.setup")

    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(
        "yunshu_gateway.model_fit.total_memory_bytes", lambda: 36 * 1024**3
    )
    monkeypatch.setattr(
        "yunshu_gateway.model_fit.working_set_bytes", lambda: 27 * 1024**3
    )
    monkeypatch.setattr(setup, "_interactive", lambda: True)
    monkeypatch.setattr("yunshu_engine.model_discovery.scan_hf_cache", lambda: [])
    pulled = []

    def fake_pull(repo, **kwargs):
        pulled.append(repo)
        d = tmp_path / ".yunshu/models" / repo
        d.mkdir(parents=True)
        (d / "config.json").write_text('{"model_type": "qwen3"}')

    monkeypatch.setattr(model_cli, "pull", fake_pull)
    r = CliRunner().invoke(
        app, ["setup"], input="\n"
    )  # the default is the recommended one
    assert r.exit_code == 0, r.output
    assert pulled == ["mlx-community/Qwen3.5-9B-MLX-4bit"]
    assert "recommended for this Mac" in r.output
