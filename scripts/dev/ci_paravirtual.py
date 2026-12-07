"""Pytest plugin that makes a physical Mac look like the hosted macOS runner's VM.

Load with ``pytest -p scripts.dev.ci_paravirtual``. What the runner has that a physical M-series does not, and what this
models (capability selection, not VM performance or Metal implementation):

- the device is Apple's paravirtual Metal device (``device_info`` names it and an ``air64_v*`` architecture), so every
  ``gpu_probe.caps()`` consumer sees a VM: no NAX, no lane / tile kernels;
- a 7 GiB machine whose recommended Metal working set is ~5.25 GiB (a hosted macos-15 runner: 3.7 GiB free after a
  small model), so memory admission and the APC memory gate behave as there;
- the MetalPerformancePrimitives header is missing there, so the tensor-op self-tests (tile attention, lane matmul)
  fail instead of certifying.

Tests may explicitly override the ``force_paravirtual_metal`` fixture to exercise a physical path; the identification
tests build their own device info and stay unpatched.
"""

from functools import lru_cache

import pytest

GIB = 1 << 30
RUNNER_MEMORY_BYTES = 7 * GIB
RUNNER_WORKING_SET_BYTES = int(5.25 * GIB)
# the self-tests that need MetalPerformancePrimitives, absent from the runner's SDK
RUNNER_FAILING_CERTS = ("tensor_ops", "lane_qmm")


def runner_info(real: dict) -> dict:
    """``device_info`` as the hosted runner reports it (pure: tested without a GPU)."""
    info = dict(real)
    info["device_name"] = "Apple Paravirtual device"
    info["architecture"] = "air64_v27"
    info["memory_size"] = RUNNER_MEMORY_BYTES
    info["max_recommended_working_set_size"] = RUNNER_WORKING_SET_BYTES
    return info


def pytest_configure(config):
    try:
        import mlx.core as mx
    except ImportError:
        return
    real = mx.device_info

    def device_info(*args, **kwargs):
        return runner_info(real(*args, **kwargs))

    mx.device_info = device_info
    if hasattr(mx, "metal") and hasattr(mx.metal, "device_info"):
        mx.metal.device_info = device_info
    from yunshu_engine.kernels import gpu_probe

    certified = gpu_probe.certified

    def runner_certified(name, run, **kwargs):
        if name in RUNNER_FAILING_CERTS:
            return False
        return certified(name, run, **kwargs)

    gpu_probe.certified = runner_certified
    gpu_probe._read_caps.cache_clear()


@pytest.fixture(autouse=True)
def force_paravirtual_metal(monkeypatch, request):
    if request.node.name.startswith("test_identification_requires_both_vm_identifiers"):
        return
    from yunshu_engine.utils import hardware

    monkeypatch.setattr(hardware, "is_paravirtual_metal", lru_cache()(lambda: True))
