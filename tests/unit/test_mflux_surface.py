"""Every interface of the installed mflux has a row in ``scripts/dev/mflux_surface.tsv``, and a row that says Yunshu
offers it through a request field names a field there is.

The interfaces are read from mflux's source, never imported: the installed package (the imagegen extra), or the
unpacked wheel ``YUNSHU_TEST_MFLUX_SRC`` points to (``installed`` demands the installed one). With that variable or
``CI`` set a missing mflux fails; elsewhere the reading is skipped."""

from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "mflux_surface", ROOT / "scripts" / "dev" / "mflux_surface.py"
)
surface = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(surface)


def test_offered_fields_exist_in_a_request_model():
    from yunshu_gateway.routers import images

    fields = set()
    for name in ("ImageGenerateRequest", "ImageEditsRequest", "ImageVariationsRequest"):
        fields |= set(getattr(images, name).model_fields)
    for family, capabilities in surface.OFFERED.items():
        for capability, (where, proof) in capabilities.items():
            assert proof, (family, capability)
            for field in re.findall(r"HTTP:(\w+)", where):
                # ``image`` of an edit is also a multipart file
                assert field in fields, (family, capability, field)


def _mflux(env) -> Path | None:
    """The mflux package to read; fails instead of returning None where one is expected."""
    wanted = env.get("YUNSHU_TEST_MFLUX_SRC", "")
    if wanted and wanted != "installed":
        pkg = Path(wanted) / "mflux"
        assert pkg.is_dir(), f"YUNSHU_TEST_MFLUX_SRC={wanted} holds no mflux/"
        return pkg
    pkg = surface.package_dir()
    if pkg is None and (wanted or env.get("CI")):
        pytest.fail("mflux is not installed here: uv sync --extra imagegen")
    return pkg


def test_a_missing_mflux_is_a_failure_where_one_is_expected(monkeypatch, tmp_path):
    monkeypatch.setattr(surface, "package_dir", lambda: None)
    assert _mflux({}) is None
    for env in ({"CI": "true"}, {"YUNSHU_TEST_MFLUX_SRC": "installed"}):
        with pytest.raises(pytest.fail.Exception):
            _mflux(env)
    with pytest.raises(AssertionError):
        _mflux({"YUNSHU_TEST_MFLUX_SRC": str(tmp_path)})


def test_the_table_covers_mflux():
    pkg = _mflux(os.environ)
    if pkg is None:
        pytest.skip("mflux (the imagegen extra) is not installed")
    table = surface.rows(pkg)
    unknown = sorted({r[2] for r in table if not r[3]})
    assert unknown == [], (
        "give each new mflux name a capability in scripts/dev/mflux_surface.py"
    )
    assert all(r[6] for r in table if r[4] == "offered"), (
        "an offered row names its proof"
    )
    assert surface.TABLE.read_text() == surface.render(pkg), (
        "run scripts/dev/mflux_surface.py --write"
    )
