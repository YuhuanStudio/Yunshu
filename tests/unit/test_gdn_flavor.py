"""CPU-only tests for the GDN flavor registry (kernels must not name an arch family)."""

import ast
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
KERNELS = REPO / "python" / "yunshu_engine" / "arch" / "qwen35" / "kernels"
FORBIDDEN_LITERALS = (
    "Qwen4ExpGatedDeltaNet",
    "_Qwen4Verifier",
    "Qwen4ExpBatchInvariantForward",
    "arch.qwen4",
)


def _kernel_files():
    return sorted(KERNELS.rglob("*.py"))


def test_qwen35_kernels_name_no_qwen4_arch_class_or_import():
    offenders = []
    for path in _kernel_files():
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO).as_posix()
        for lit in FORBIDDEN_LITERALS:
            if lit in text:
                offenders.append(f"{rel}: contains {lit!r}")
        tree = ast.parse(text, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("yunshu_engine.arch.qwen4"):
                    offenders.append(f"{rel}:{node.lineno}: from {node.module} import")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("yunshu_engine.arch.qwen4"):
                        offenders.append(f"{rel}:{node.lineno}: import {alias.name}")
    assert offenders == [], "\n".join(offenders)


@pytest.fixture
def gdn_flavor():
    from yunshu_engine.kernels import gdn_flavor

    return gdn_flavor


@pytest.fixture
def fake_flavor(gdn_flavor):
    name = "fake_flavor_test"
    mod_name = "fake_flavor_test_pkg.language"
    gdn_flavor.register_flavor(
        name,
        gdn_class="FakeGDN",
        verifier_classes=("FakeVerifier", "FakeBatchForward"),
        module_names=lambda sub="language": (
            (f"fake_flavor_test_pkg.{sub}",) if sub else ("fake_flavor_test_pkg",)
        ),
    )
    yield name, mod_name
    gdn_flavor._FLAVORS.pop(name, None)


def test_unregistered_flavor_is_empty_and_false(gdn_flavor):
    cls = type("Anything", (), {})
    assert gdn_flavor.module_names("no_such_flavor_xyz") == ()
    assert gdn_flavor.gdn_class_name("no_such_flavor_xyz") in ("", None)
    assert gdn_flavor.verifier_class_names("no_such_flavor_xyz") == ()
    assert gdn_flavor.is_flavor_module_name("no_such_flavor_xyz", "x") is False
    assert gdn_flavor.is_flavor_class("no_such_flavor_xyz", cls) is False
    assert gdn_flavor.loaded_modules("no_such_flavor_xyz") == []


def test_registered_flavor_class_and_module_names(gdn_flavor, fake_flavor):
    name, mod_name = fake_flavor
    assert gdn_flavor.gdn_class_name(name) == "FakeGDN"
    assert gdn_flavor.verifier_class_names(name) == ("FakeVerifier", "FakeBatchForward")
    assert gdn_flavor.module_names(name, "language") == (mod_name,)
    assert gdn_flavor.is_flavor_module_name(name, mod_name) is True
    assert gdn_flavor.is_flavor_module_name(name, "other.module") is False

    cls_good = type("FakeGDN", (), {"__module__": mod_name})
    cls_wrong_name = type("Other", (), {"__module__": mod_name})
    cls_wrong_mod = type("FakeGDN", (), {"__module__": "elsewhere"})
    assert gdn_flavor.is_flavor_class(name, cls_good) is True
    assert gdn_flavor.is_flavor_class(name, cls_wrong_name) is False
    assert gdn_flavor.is_flavor_class(name, cls_wrong_mod) is False


def test_reregistration_is_idempotent(gdn_flavor, fake_flavor):
    name, _ = fake_flavor
    gdn_flavor.register_flavor(
        name,
        gdn_class="FakeGDN",
        verifier_classes=("FakeVerifier",),
        module_names=lambda sub="language": (f"fake_flavor_test_pkg.{sub}",),
    )
    assert gdn_flavor.verifier_class_names(name) == ("FakeVerifier",)


def test_loaded_modules_only_returns_present_modules(
    gdn_flavor, fake_flavor, monkeypatch
):
    name, mod_name = fake_flavor
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    assert gdn_flavor.loaded_modules(name) == []
    injected = types.ModuleType(mod_name)
    monkeypatch.setitem(sys.modules, mod_name, injected)
    assert gdn_flavor.loaded_modules(name) == [injected]
    assert gdn_flavor.loaded_modules(name, "missing_sub") == []


def test_qwen4_install_kernels_registers_the_flavor():
    import ast
    import inspect
    import textwrap

    from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks
    from yunshu_engine.kernels import gdn_flavor

    gdn_flavor._FLAVORS.pop("qwen4", None)
    assert gdn_flavor.gdn_class_name("qwen4") == ""
    Qwen4Hooks().register_gdn_flavor()
    assert gdn_flavor.gdn_class_name("qwen4") == "Qwen4ExpGatedDeltaNet"
    src = inspect.getsource(Qwen4Hooks.install_kernels)
    calls = [
        n.func.attr
        for n in ast.walk(ast.parse(textwrap.dedent(src)))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    ]
    assert "register_gdn_flavor" in calls
