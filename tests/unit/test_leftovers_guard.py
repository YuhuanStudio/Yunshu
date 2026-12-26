"""The guard that names the test which leaves a patch on an upstream module or class (tests/support/leftovers.py)."""

import sys
import types
from unittest.mock import MagicMock

import pytest

from tests.support import cpu_only
from tests.support.leftovers import PRODUCT, Watch, is_fake, is_fake_or_hook


def _real_forward(self, x):
    return x


_real_forward.__module__ = "yunshu_engine.kernels.something"


@pytest.fixture
def upstream(monkeypatch):
    module = types.ModuleType("mlx_vlm.models.guardprobe")

    class Attention:
        def forward(self, x):
            return x

    Attention.__module__ = module.__name__
    Attention.__qualname__ = "Attention"
    Attention.forward.__module__ = module.__name__
    module.Attention = Attention
    monkeypatch.setitem(sys.modules, module.__name__, module)
    watch = Watch(names=lambda n: n == module.__name__)
    watch.check(None)
    return watch, Attention


def test_a_test_value_left_behind_is_named_and_put_back(upstream):
    watch, Attention = upstream
    original = Attention.forward
    Attention.forward = lambda self, x: 0
    watch.check("test_a.py::test_leaks")
    watch.check("test_b.py::test_innocent")
    assert watch.take_fakes() == [
        "test_a.py::test_leaks left its own value on mlx_vlm.models.guardprobe.Attention.forward"
    ]
    assert Attention.forward is original
    assert watch.take_fakes() == [] and watch.installs() == []


def test_a_mock_added_as_a_new_method_is_removed(upstream):
    watch, Attention = upstream
    Attention.extra = MagicMock()
    watch.check("t::leak")
    assert len(watch.take_fakes()) == 1
    assert "extra" not in vars(Attention)


def test_a_restored_patch_is_not_reported(upstream):
    watch, Attention = upstream
    original = Attention.forward
    Attention.forward = lambda self, x: 0
    watch.check("t::patches")
    Attention.forward = original
    watch.check("t::restores")
    assert watch.take_fakes() == [] and watch.installs() == []


def test_a_product_install_stays_and_is_listed_with_its_first_test(upstream):
    watch, Attention = upstream
    Attention.forward = _real_forward
    watch.check("t::loads_an_engine")
    watch.check("t::later")
    assert watch.take_fakes() == []
    assert watch.installs() == [
        "mlx_vlm.models.guardprobe.Attention.forward  first replaced in t::loads_an_engine"
    ]
    assert Attention.forward is _real_forward


def test_what_counts_as_a_test_value():
    assert is_fake(MagicMock())
    assert is_fake(staticmethod(test_what_counts_as_a_test_value))
    assert not is_fake(_real_forward)
    assert not is_fake(len)
    assert not is_fake(3)


def test_a_module_imported_and_patched_within_one_test_is_listed(monkeypatch):
    module = types.ModuleType("mlx_vlm.models.guardlate")
    watch = Watch(names=lambda n: n == module.__name__)
    watch.check(None)  # not imported yet
    module.kernel = _real_forward
    monkeypatch.setitem(sys.modules, module.__name__, module)
    watch.check("t::loads_and_installs")
    assert watch.installs() == [
        "mlx_vlm.models.guardlate.kernel  first replaced in t::loads_and_installs"
    ]


@pytest.mark.skipif(not cpu_only.requested(), reason="the CPU-only stand-in for MLX")
def test_the_cpu_only_kernel_is_no_value_of_a_test():
    """A module that is imported for the first time during a test keeps such a kernel (mlx_lm's bitlinear layers)."""
    import mlx.core as mx

    kernel = mx.fast.metal_kernel(name="k", input_names=[], output_names=[], source="")
    assert not is_fake(kernel)
    with pytest.raises(pytest.skip.Exception):
        kernel(inputs=[])
    assert is_fake(lambda: None)


def test_a_hook_of_the_capture_tool_left_on_the_driver_is_named_and_put_back():
    """Two hooks of a capture server stayed on the round driver and stopped 370 tests after them (2026-12-27)."""
    from yunshu_engine.round_driver import driver

    real = driver.RoundDriver._pipeline_ok

    def hook(self):
        return False

    hook.__module__ = "kldcap.qhooks"
    watch = Watch(names=PRODUCT.__contains__, fake=is_fake_or_hook)
    watch.check(None)
    driver.RoundDriver._pipeline_ok = hook
    try:
        watch.check("test_x")
        assert watch.take_fakes() == [
            "test_x left its own value on yunshu_engine.round_driver.driver.RoundDriver._pipeline_ok"
        ]
        assert driver.RoundDriver._pipeline_ok is real
    finally:
        driver.RoundDriver._pipeline_ok = real
