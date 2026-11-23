"""`recalibrate-est --model` prints declared vs recalibrated est_s per cell from stored runs, fails closed without runs, writes nothing."""

import json
from pathlib import Path
from types import SimpleNamespace

from yunshu_verify import cli, spec

MODEL = "m"


def write_run(root: Path, name: str, rows: list[tuple[str, float]]) -> None:
    d = root / "ab" / f"{name}-x"
    d.mkdir(parents=True, exist_ok=True)
    lines = [
        {"t": "cell", "model": MODEL, "cell_id": cid, "status": "PASS", "wall_s": w}
        for cid, w in rows
    ]
    (d / "a0.a1.events.jsonl").write_text("\n".join(json.dumps(x) for x in lines))


def fake_cells(monkeypatch) -> None:
    cells = [
        SimpleNamespace(id="slow_cell", est_s=99.0),
        SimpleNamespace(id="two_runs", est_s=50.0),
    ]
    monkeypatch.setattr(spec, "load_cells", lambda *a, **k: cells)


def snapshot(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_changed_cell_is_printed_with_ratio_and_short_history_is_not(
    tmp_path, monkeypatch, capsys
):
    fake_cells(monkeypatch)
    for i in range(3):
        write_run(tmp_path, f"r{i}", [("slow_cell", 10.0), ("two_runs", 20.0)])
    write_run(tmp_path, "solo", [("two_runs", 20.0)])  # two_runs now has 4 runs
    write_run(tmp_path, "solo2", [])  # no effect
    before = snapshot(tmp_path)
    rc = cli.cmd_recalibrate_est(SimpleNamespace(model=MODEL, results=str(tmp_path)))
    out = capsys.readouterr().out.strip().splitlines()
    assert rc == 0
    assert out[0] == "slow_cell  99  13  x0.13  n=3"
    assert out[-1] == "2 of 2 cells change"
    assert snapshot(tmp_path) == before


def test_cell_with_fewer_than_three_runs_keeps_its_value(tmp_path, monkeypatch, capsys):
    fake_cells(monkeypatch)
    for i in range(3):
        write_run(tmp_path, f"r{i}", [("slow_cell", 10.0)])
    write_run(tmp_path, "two", [("two_runs", 20.0), ("two_runs", 22.0)])
    cli.cmd_recalibrate_est(SimpleNamespace(model=MODEL, results=str(tmp_path)))
    out = capsys.readouterr().out
    assert "two_runs" not in out
    assert "1 of 2 cells change" in out


def test_model_without_stored_runs_fails_closed(tmp_path, monkeypatch, capsys):
    fake_cells(monkeypatch)
    write_run(tmp_path, "r0", [("slow_cell", 10.0)])
    before = snapshot(tmp_path)
    rc = cli.cmd_recalibrate_est(SimpleNamespace(model="other", results=str(tmp_path)))
    assert rc == 1
    assert "no stored runs for other" in capsys.readouterr().out
    assert snapshot(tmp_path) == before
