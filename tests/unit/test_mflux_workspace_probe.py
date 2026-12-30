"""The real-weight workspace probe exercises the same native steps with tiny weights."""

import importlib.util
import json
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_mflux_native_tiny import model_for

from yunshu_engine.arch.formats.picture_families import KLEIN, SEEDVR2
from yunshu_engine.mflux_image_engine import MfluxImageEngine

spec = importlib.util.spec_from_file_location(
    "mflux_workspace",
    Path(__file__).resolve().parents[2] / "scripts/research/mflux_workspace.py",
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


@pytest.mark.parametrize("family,references", [(KLEIN, 0), (KLEIN, 4), (SEEDVR2, 1)])
def test_workspace_records_each_slice_and_actual_decode(tmp_path, family, references):
    engine = MfluxImageEngine(family.key)
    engine._model = model_for(family)
    # Tiny CPU test geometry; the queued probe always uses 1024px references.
    row = probe.measure(engine, 64, references, tmp_path)
    assert all(row["checks"].values())
    assert row["weights_bytes"] > 0
    assert row["workspace_bytes"] >= 0
    assert row["peak_above_weights_bytes"] >= 0
    assert row["slices"][-1]["phase"] == "decode_finish"
    assert (
        len([s for s in row["slices"] if isinstance(s["phase"], int)]) == family.steps
    )
    assert all(s["seconds"] >= 0 for s in row["slices"])
    assert engine._model.callbacks.in_loop == []
    assert (tmp_path / f"64-{references}.png").is_file()


def test_workspace_probe_refuses_unqueued_execution(tmp_path, monkeypatch):
    monkeypatch.delenv("GPUQ_JOB_ID", raising=False)
    with pytest.raises(SystemExit):
        probe.main(
            [
                "--model",
                str(tmp_path),
                "--size",
                "512",
                "--references",
                "0,4",
                "--memory-budget-gb",
                "28",
                "--artifacts-dir",
                str(tmp_path),
            ]
        )


@pytest.mark.parametrize("count,reference_side", [(1, 64), (1, 128), (2, 64), (2, 128)])
def test_reference_geometry_is_independent_of_count_and_output(
    tmp_path, count, reference_side
):
    engine = MfluxImageEngine(KLEIN.key)
    engine._model = model_for(KLEIN)
    out = tmp_path / f"references-{reference_side}"
    row = probe.measure(engine, 64, count, out, reference_side)
    assert row["references"] == count
    assert row["reference_side"] == reference_side
    assert row["side"] == 64
    assert all(row["checks"].values())
    assert (out / f"64-{count}.png").is_file()


@pytest.mark.parametrize("fails", [False, True])
def test_reference_matrix_loads_once_and_releases_even_after_a_failed_row(
    tmp_path, monkeypatch, fails
):
    import os

    import mlx.core as mx

    from yunshu_engine import mflux_image_engine

    calls = []

    def submit(call):
        result = Future()
        try:
            result.set_result(call())
        except Exception as exc:
            result.set_exception(exc)
        return result

    class Engine:
        def __init__(self, path):
            self._family = SimpleNamespace(
                key=KLEIN.key,
                references=4,
                minimum_references=0,
                complete=lambda _: (True, "complete"),
            )
            self._executor = SimpleNamespace(submit=submit)

        async def start(self):
            calls.append("load")

        async def stop(self):
            calls.append("release")

    def measure(engine, side, references, out, reference_side):
        calls.append((side, references, out.name, reference_side))
        if fails:
            raise ValueError("measurement failed")
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        return {"checks": {"size": True, "nonconstant": True}}

    monkeypatch.setattr(mflux_image_engine, "MfluxImageEngine", Engine)
    monkeypatch.setattr(probe, "measure", measure)
    monkeypatch.setattr(mx, "set_memory_limit", lambda _: None)
    monkeypatch.setenv("GPUQ_JOB_ID", "unit-test-no-gpu")
    for name in ["HOME", "HF_HOME", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN"]:
        monkeypatch.setenv(name, os.environ.get(name, ""))
    args = [
        "--model",
        str(tmp_path / KLEIN.key),
        "--size",
        "1024",
        "--references",
        "0,1,4",
        "--reference-sides",
        "512,1024",
        "--memory-budget-gb",
        "21",
        "--artifacts-dir",
        str(tmp_path),
    ]
    if fails:
        with pytest.raises(ValueError, match="measurement failed"):
            probe.main(args)
        assert calls == ["load", (1024, 0, "references-512", 512), "release"]
    else:
        assert probe.main(args) == 0
        assert calls == [
            "load",
            (1024, 0, "references-512", 512),
            (1024, 1, "references-512", 512),
            (1024, 4, "references-512", 512),
            (1024, 1, "references-1024", 1024),
            (1024, 4, "references-1024", 1024),
            "release",
        ]
        result = json.loads((tmp_path / "result.json").read_text())
        assert len(result["rows"]) == 5 and result["complete"]
