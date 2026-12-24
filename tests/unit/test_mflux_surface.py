"""Every interface of the installed mflux has a row in ``scripts/dev/mflux_surface.tsv``, and a row that says Yunshu
offers it through a request field names a field there is. Skipped without the imagegen extra."""

from __future__ import annotations

import importlib.util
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


def test_the_table_covers_the_installed_mflux():
    pkg = surface.package_dir()
    if pkg is None:
        pytest.skip("mflux (the imagegen extra) is not installed")
    unknown = sorted({r[2] for r in surface.rows(pkg) if not r[3]})
    assert unknown == [], (
        "give each new mflux name a capability in scripts/dev/mflux_surface.py"
    )
    assert surface.TABLE.read_text() == surface.render(pkg), (
        "run scripts/dev/mflux_surface.py --write"
    )
