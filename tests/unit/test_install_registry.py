"""The install registry: every PatchSet module registers, restore_all puts every upstream class back, newest first."""

from __future__ import annotations

import importlib
import pathlib
import subprocess

import pytest

from tests.unit.test_patchset_installs import _keep_process_patches  # noqa: F401
from yunshu_engine.kernels import install_registry as reg
from yunshu_engine.kernels.patching import PatchSet

ROOT = pathlib.Path(__file__).resolve().parents[2] / "python"


class _Target:
    a = 1
    b = 2


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(reg, "_ENTRIES", {})
    return reg


def _module(name, attr, value, log, requires=()):
    ps = PatchSet()
    state = {"on": False}

    def install():
        ps.setattr(_Target, attr, value)
        state["on"] = True

    def uninstall():
        log.append(name)
        ps.restore()
        state["on"] = False

    reg.register(name, uninstall, patches=ps, requires=requires)
    return install, state


def test_restore_all_undoes_newest_install_first(fresh):
    log: list[str] = []
    first, _ = _module("first", "a", 10, log)
    second, _ = _module("second", "b", 20, log)
    second()
    first()  # installed later than "second": restored first, whatever the registration order
    assert reg.active() == ["second", "first"]
    assert reg.restore_all() == ["first", "second"]
    assert log == ["first", "second"]
    assert (_Target.a, _Target.b) == (1, 2)
    assert reg.active() == [] and reg.restore_all() == []


def test_entry_without_patchset_uses_its_probe_and_touch_order(fresh):
    log: list[str] = []
    flag = {"on": False}
    reg.register(
        "flagged",
        lambda: (log.append("flagged"), flag.update(on=False)),
        active=lambda: flag["on"],
    )
    inst, _ = _module("plain", "a", 5, log)
    flag["on"] = True
    reg.touched("flagged")
    inst()
    assert reg.restore_all() == ["plain", "flagged"]
    assert not flag["on"] and _Target.a == 1


def test_register_needs_a_way_to_know_it_is_installed(fresh):
    with pytest.raises(ValueError):
        reg.register("bad", lambda: None)


def test_install_order_is_dependency_closed_and_detects_cycles(fresh):
    for n, r in (("a", ()), ("b", ("a",)), ("c", ("b", "a"))):
        reg.register(n, lambda: None, patches=PatchSet(), requires=r)
    assert reg.install_order(["c"]) == ["a", "b", "c"]
    reg.register("x", lambda: None, patches=PatchSet(), requires=("y",))
    reg.register("y", lambda: None, patches=PatchSet(), requires=("x",))
    with pytest.raises(ValueError, match="cycle"):
        reg.install_order(["x"])
    with pytest.raises(KeyError):
        reg.install_order(["nope"])


def _patchset_modules() -> list[str]:
    out = subprocess.check_output(
        [
            "grep",
            "-rl",
            "^_PATCHES = PatchSet()",
            "python/yunshu_engine",
            "--include=*.py",
        ],
        cwd=ROOT.parent,
        text=True,
    ).split()
    mods = []
    for f in out:
        m = f.removeprefix("python/")[:-3].replace("/", ".")
        m = m.removesuffix(".__init__")
        if not m.endswith("kernels.patching"):
            mods.append(m)
    return sorted(mods)


@pytest.mark.parametrize("module", _patchset_modules())
def test_every_patchset_module_registers_its_own_patchset(module):
    mod = importlib.import_module(module)
    name = module.removeprefix("yunshu_engine.")
    entry = reg._ENTRIES.get(name)
    assert entry is not None, (
        f"{module} must call install_registry.register(..., patches=_PATCHES)"
    )
    assert isinstance(mod._PATCHES, PatchSet) and entry.patches is not None


def test_restore_all_restores_real_upstream_classes(monkeypatch):
    preempt = importlib.import_module("yunshu_engine.kernels.preempt")
    cache_restore = importlib.import_module("yunshu_engine.kernels.cache_restore")
    try:
        from mlx_vlm import apc_adapters
        from mlx_vlm.models.qwen3_5.language import Qwen3_5DecoderLayer
    except ImportError:
        pytest.skip("mlx_vlm not installed")
    # only these two entries: a global restore_all would uninstall patches other tests in this process rely on
    mine = {n: reg._ENTRIES[n] for n in ("kernels.preempt", "kernels.cache_restore")}
    monkeypatch.setattr(reg, "_ENTRIES", mine)
    reg.restore_all()
    stock_call = Qwen3_5DecoderLayer.__dict__["__call__"]
    stock_clone = apc_adapters.clone_cache_entry
    assert preempt.install() in (True, None)
    assert cache_restore.install() in (True, None)
    assert Qwen3_5DecoderLayer.__call__ is not stock_call
    assert apc_adapters.clone_cache_entry is not stock_clone
    assert reg.restore_all() == ["kernels.cache_restore", "kernels.preempt"]
    assert Qwen3_5DecoderLayer.__dict__["__call__"] is stock_call
    assert apc_adapters.clone_cache_entry is stock_clone
    assert reg.active() == []
