"""The m5_gpu marker is registered, and the gate decides M5 from the GPU architecture string alone."""

import pytest
from m5_gpu_gate import m5_gpu_allowed


def test_the_m5_gpu_marker_is_registered(pytestconfig):
    markers = pytestconfig.getini("markers")
    assert any(line.startswith("m5_gpu:") for line in markers)


@pytest.mark.parametrize(
    "architecture", ["applegpu_g15p", "applegpu_g16g", "applegpu_g14s", "", "garbage"]
)
def test_non_m5_architectures_do_not_run_m5_tests(architecture):
    assert m5_gpu_allowed(architecture) is False


@pytest.mark.parametrize(
    "architecture", ["applegpu_g17p", "applegpu_g17g", "applegpu_g18s"]
)
def test_m5_architectures_run_m5_tests(architecture):
    assert m5_gpu_allowed(architecture) is True


def test_the_env_override_wins_over_the_architecture():
    assert m5_gpu_allowed("applegpu_g15p", override="1") is True
    assert m5_gpu_allowed("applegpu_g17p", override="0") is False


def test_gpu_tests_need_a_gpuq_job(monkeypatch):
    from m5_gpu_gate import inside_gpuq, m5_gpu_run_here

    assert inside_gpuq({"GPUQ_JOB_ID": "7"}) is True
    assert inside_gpuq({"CI_LOCAL_GPUQ_JOB_ID": "ci-7"}) is True
    assert inside_gpuq({}) is False
    monkeypatch.delenv("GPUQ_JOB_ID", raising=False)
    monkeypatch.delenv("CI_LOCAL_GPUQ_JOB_ID", raising=False)
    monkeypatch.setenv("YUNSHU_TEST_M5_GPU", "1")
    assert m5_gpu_run_here() is False
    monkeypatch.setenv("GPUQ_JOB_ID", "7")
    assert m5_gpu_run_here() is True
