"""gpu_probe.certified: a hardware self-test runs once per device + OS + MLX; a pass is remembered on disk, a failure is not (CPU, synthetic caps)."""

import pytest

from yunshu_engine.kernels import gpu_probe


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    gpu_probe.reset_caps_for_tests()
    c = gpu_probe.build_caps(
        {"architecture": "applegpu_g17s", "device_name": "Apple M5 Max"},
        os_version="26.2",
        mlx_version="0.32.4",
        metallib_nax=True,
    )
    monkeypatch.setattr(gpu_probe, "caps", lambda: c)
    yield tmp_path
    gpu_probe.reset_caps_for_tests()


def _counter(result=True):
    calls = []

    def run():
        calls.append(1)
        return result

    return run, calls


def test_a_pass_runs_once_and_survives_a_restart(home):
    run, calls = _counter(True)
    assert gpu_probe.certified("lane", run) and gpu_probe.certified("lane", run)
    assert len(calls) == 1
    gpu_probe._CERTS.clear()  # a new process: the in-process memo is gone, the file is not
    assert gpu_probe.certified("lane", run)
    assert len(calls) == 1
    assert (home / ".yunshu" / "cache" / "device_certs.json").is_file()


def test_a_failure_is_not_stored(home):
    run, calls = _counter(False)
    assert not gpu_probe.certified("lane", run)
    gpu_probe._CERTS.clear()
    assert not gpu_probe.certified("lane", run)
    assert len(calls) == 2


def test_another_device_os_or_self_test_version_certifies_again(home, monkeypatch):
    run, calls = _counter(True)
    gpu_probe.certified("lane", run)
    gpu_probe._CERTS.clear()
    assert (
        gpu_probe.certified("lane", run, version="2") and len(calls) == 2
    )  # the self-test changed
    other = gpu_probe.build_caps(
        {"architecture": "applegpu_g17s", "device_name": "Apple M5 Max"},
        os_version="26.3",
        mlx_version="0.32.4",
        metallib_nax=True,
    )
    monkeypatch.setattr(gpu_probe, "caps", lambda: other)  # a macOS update
    gpu_probe._CERTS.clear()
    assert gpu_probe.certified("lane", run) and len(calls) == 3


def test_a_corrupt_store_is_ignored(home):
    f = home / ".yunshu" / "cache" / "device_certs.json"
    f.parent.mkdir(parents=True)
    f.write_text("{not json")
    run, calls = _counter(True)
    assert gpu_probe.certified("lane", run) and len(calls) == 1
