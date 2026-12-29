"""The queued real-weight probe is also exercised with real tiny upstream models on CPU."""

import importlib.util
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_mflux_native_tiny import drain, model_for

from yunshu_engine.arch.formats.picture_families import (
    KLEIN,
    MING,
    QWEN_EDIT,
    SEEDVR2,
    PictureWorkspace,
)
from yunshu_engine.mflux_image_engine import MfluxImageEngine

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "verify_mflux_family", ROOT / "scripts/verify/verify_mflux_family.py"
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


@pytest.fixture
def queue_digest(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/dev"))
    return importlib.import_module("gpuq_digest")


def test_precheck_never_loads_or_downloads_and_missing_is_not_success(
    tmp_path, monkeypatch
):
    with pytest.raises(ValueError, match="not present"):
        probe.main(["--model", str(tmp_path), "--check"])
    tmp_path = tmp_path / SEEDVR2.key
    tmp_path.mkdir()
    for name in SEEDVR2.flat_weights:
        (tmp_path / name).write_bytes(b"test")
    assert probe.main(["--model", str(tmp_path), "--check"]) == 0
    monkeypatch.delenv("GPUQ_JOB_ID", raising=False)
    with pytest.raises(SystemExit, match="priority -3"):
        probe.main(["--model", str(tmp_path), "--out", str(tmp_path / "output")])


@pytest.mark.parametrize("family", [KLEIN, SEEDVR2, QWEN_EDIT, MING])
async def test_real_probe_records_exact_png_parity_for_every_declaration(
    tmp_path, family, monkeypatch, queue_digest
):
    engine = MfluxImageEngine(family.key)
    engine._model = model_for(family)
    # This fixture has tiny random weights, not the real checkpoint measured for
    # serving. Keep the pipeline parity test independent of full-weight admission.
    engine._family = replace(
        family,
        workspace=(
            PictureWorkspace(64, family.references, 1 << 20, "tiny CPU parity fixture"),
        ),
    )

    # Tiny arrays were built on this test's CPU stream; keep both reference and candidate
    # there. The real probe uses the engine's single MLX executor, which also loads weights.
    def submit(call):
        future = Future()
        try:
            future.set_result(call())
        except Exception as exc:
            future.set_exception(exc)
        return future

    monkeypatch.setattr(engine, "_executor", SimpleNamespace(submit=submit))

    async def stepped(make_steps, cancel_event=None):
        return drain(make_steps())[0]

    monkeypatch.setattr(engine, "_run", stepped)
    result = await probe.verify(
        engine, tmp_path / family.key, 64, 1 if family is SEEDVR2 else 3
    )
    assert result["complete"], result
    assert result["family"] == family.key
    assert len(result["png_sha256"]) == 64
    assert (tmp_path / family.key / "result.json").is_file()
    job = {
        "outputs": [str(tmp_path / family.key / "result.json")],
        "expect_complete": True,
        "cmd": [
            "python",
            "verify_mflux_family.py",
            "--artifacts-dir",
            str(tmp_path / family.key),
        ],
    }
    assert queue_digest.output_issues(job) == []
    monkeypatch.syspath_prepend(str(ROOT / "scripts/research"))
    device_evidence = importlib.import_module("device_evidence")
    device_evidence.stamp_output(job["outputs"][0], "m5", host="unit-test")
    assert queue_digest.output_issues(job) == []
    if family is SEEDVR2:
        from PIL import Image

        with Image.open(tmp_path / family.key / "source.png") as source:
            assert source.size == (32, 32)
        assert result["checks"]["upscale_2x"]
    assert engine._model.callbacks.in_loop == []


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("output_flag", ["--out", "--artifacts-dir"])
def test_main_loads_once_isolates_home_and_always_releases(
    tmp_path, monkeypatch, fails, output_flag
):
    import os

    import yunshu_engine.mflux_image_engine as native

    root = tmp_path / SEEDVR2.key
    root.mkdir()
    for name in SEEDVR2.flat_weights:
        (root / name).write_bytes(b"test")
    old_home = os.environ["HOME"]
    calls = []

    class Engine:
        def __init__(self, path, quantize=None):
            assert path == str(root)

        async def start(self):
            calls.append("load")

        async def stop(self):
            calls.append("release")

    async def verify(_engine, _out, _size, _steps):
        calls.append("verify")
        assert os.environ["HOME"] != old_home
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
        if fails:
            raise ValueError("verification failed")
        return {"complete": True}

    monkeypatch.setattr(native, "MfluxImageEngine", Engine)
    monkeypatch.setattr(probe, "verify", verify)
    monkeypatch.setenv("GPUQ_JOB_ID", "unit-test-no-gpu")
    # Restore the environment after exercising the probe's process-isolation entry point.
    for name in ["HOME", "HF_HOME", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN"]:
        monkeypatch.setenv(name, os.environ.get(name, ""))
    args = ["--model", str(root), output_flag, str(tmp_path / "result")]
    if fails:
        with pytest.raises(ValueError, match="verification failed"):
            probe.main(args)
    else:
        assert probe.main(args) == 0
    assert calls == ["load", "verify", "release"]
