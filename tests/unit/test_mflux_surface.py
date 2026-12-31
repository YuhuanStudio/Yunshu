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


@pytest.mark.parametrize("locale", ["en", "zh-TW", "zh-CN"])
def test_the_guide_answers_every_option_the_installed_mflux_takes(locale):
    """``frontend/docs/guides/pictures.mdx`` carries one row per interface of the installed mflux, in the words of a person. An
    upgrade that brings an option makes this red and names it: the row has to say whether we offer it or why not."""
    pkg = _mflux(os.environ)
    if pkg is None:
        pytest.skip("mflux (the imagegen extra) is not installed")
    page = (
        surface.GUIDE
        if locale == "en"
        else surface.GUIDE.with_name(surface.GUIDE.stem + "." + locale + ".mdx")
    )
    text = page.read_text()
    assert surface.DOC_BEGIN in text and surface.DOC_END in text, (
        "the guide holds no interface table: run scripts/dev/mflux_surface.py --doc"
    )
    block = text.partition(surface.DOC_BEGIN)[2].partition(surface.DOC_END)[0].strip()
    assert block, (
        "the guide's interface table is empty: run scripts/dev/mflux_surface.py --doc"
    )
    assert block == surface.render_doc(pkg, locale).strip(), (
        "frontend/docs/guides/pictures.mdx is out of date: run scripts/dev/mflux_surface.py --doc"
    )
    taken = {surface._flag(n) for _family, _command, n in surface.cli_interfaces(pkg)}
    unanswered = sorted(taken - set(re.findall(r"`(--[\w-]+)`", block)))
    assert not unanswered, (
        f"the guide does not answer these mflux options: {unanswered}"
    )


def test_doc_writer_updates_each_locale_and_preserves_surrounding_text(
    tmp_path, monkeypatch
):
    page = tmp_path / "pictures.mdx"
    monkeypatch.setattr(surface, "GUIDE", page)
    monkeypatch.setattr(surface, "doc_names", lambda pkg: {"prompt": ["--prompt"]})
    pages = [
        page,
        *[page.with_name("pictures." + loc + ".mdx") for loc in ("zh-TW", "zh-CN")],
    ]
    for target in pages:
        target.write_text(
            "Before\n" + surface.DOC_BEGIN + "\nold\n" + surface.DOC_END + "\nAfter\n"
        )
    surface.write_doc(tmp_path)
    first = [target.read_text() for target in pages]
    surface.write_doc(tmp_path)
    assert [target.read_text() for target in pages] == first
    for text in first:
        assert text.startswith("Before\n") and text.endswith("After")
        assert "`--prompt`" in text
    assert "畫什麼" in first[1] and "画什么" in first[2]
