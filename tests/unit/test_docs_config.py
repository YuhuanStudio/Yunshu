"""The console docs' generated configuration pages (frontend/scripts/gen_docs_config.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "frontend" / "scripts" / f"{name}.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mdx_safe_escapes_outside_code_only():
    gc = _load("gen_docs_config")
    assert gc.mdx_safe("a {b} <c> `{keep}`") == "a &#123;b&#125; &lt;c&gt; `{keep}`"


def test_sanitize_keeps_fenced_blocks():
    gc = _load("gen_docs_config")
    text = "x {y}\n```toml\na = {b = 1}\n```\n"
    out = gc.sanitize(text)
    assert "x &#123;y&#125;" in out and "a = {b = 1}" in out


def _data(path):
    """Text of a fixture or doc the test feeds to the code under test (a data read, not a source scan)."""
    return path.read_text()


def test_configuration_pages_cover_every_stable_setting(tmp_path, monkeypatch):
    gc = _load("gen_docs_config")
    monkeypatch.setattr(gc, "OUT", tmp_path)
    gc.main()
    from yunshu_engine.settings import REGISTRY

    for suffix in ("", ".zh-TW", ".zh-CN"):
        page = _data(tmp_path / f"configuration{suffix}.mdx")
        assert page.startswith("---\ntitle: ")
        for name, s in REGISTRY.items():
            if s.stability == "stable":
                assert f"`{name}`" in page


def test_public_generator_writes_and_checks_a_pointer_and_delegates_pages(
    tmp_path, monkeypatch
):
    spec = importlib.util.spec_from_file_location(
        "public_config_docs", ROOT / "scripts/gen_config_docs.py"
    )
    assert spec and spec.loader
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    out = tmp_path / "CONFIGURATION.md"
    monkeypatch.setattr(gen, "ROOT", tmp_path)
    monkeypatch.setattr(gen, "OUT", out)
    calls = []
    monkeypatch.setattr(
        gen, "configuration_pages", lambda *, check: calls.append(check) or 0
    )
    monkeypatch.setattr(gen.sys, "argv", ["gen_config_docs.py"])
    assert gen.main() == 0
    assert out.read_text() == gen.pointer()
    monkeypatch.setattr(gen.sys, "argv", ["gen_config_docs.py", "--check"])
    assert gen.main() == 0 and calls == [False, True]
    out.write_text("stale")
    assert gen.main() == 1 and calls == [False, True]
