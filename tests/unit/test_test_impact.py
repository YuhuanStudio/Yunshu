"""The test-impact fast lane on a toy repository: which test files a change selects, and when it must say 'full suite'."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "test_impact", Path(__file__).resolve().parents[2] / "scripts/dev/test_impact.py"
)
ti = importlib.util.module_from_spec(SPEC)
sys.modules["test_impact"] = ti
SPEC.loader.exec_module(ti)


def put(root: Path, rel: str, text: str = "") -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def toy(tmp_path: Path) -> Path:
    r = tmp_path
    put(r, "python/pk/__init__.py")
    put(r, "python/pk/low.py", "X = 1\n")
    put(r, "python/pk/mid.py", "from pk import low\n")
    put(r, "python/pk/top.py", "def f():\n    from .mid import X\n")  # lazy + relative
    put(r, "python/pk/data.toml", "a = 1\n")
    put(r, "python/other/__init__.py")
    put(r, "python/other/solo.py", "Y = 2\n")
    put(r, "scripts/dev/tool.py", "Z = 3\n")
    put(r, "tests/unit/test_top.py", "from pk.top import f\n")
    put(r, "tests/unit/test_solo.py", "import other.solo\n")
    put(
        r,
        "tests/unit/test_tool.py",
        "import sys\nsys.path.insert(0, 'scripts/dev')\nimport tool\n",
    )
    put(
        r,
        "tests/unit/test_guard.py",
        "from pathlib import Path\nlist(Path('python').rglob('*.py'))\n",
    )
    put(r, "tests/unit/test_docs.py", "open('docs/GUIDE.md')\n")
    put(r, "docs/GUIDE.md")
    put(r, "docs/OTHER.md")
    return r


def sel(root, *files):
    g = ti.Graph(root)
    return ti.impacted(g, list(files))


def names(r):
    return sorted(Path(t).name for t in r[0]) if r[0] is not None else None


def test_a_leaf_change_selects_the_transitive_importers_and_the_repo_scanners(tmp_path):
    r = toy(tmp_path)
    assert names(sel(r, "python/pk/low.py")) == [
        "test_guard.py",
        "test_top.py",
    ]  # low <- mid <- top (lazy, relative) <- test_top
    assert names(sel(r, "python/other/solo.py")) == ["test_guard.py", "test_solo.py"]


def test_a_script_imported_by_bare_name_is_found(tmp_path):
    assert "test_tool.py" in names(sel(toy(tmp_path), "scripts/dev/tool.py"))


def test_a_data_file_selects_the_tests_of_its_package_and_a_named_doc_its_namer(
    tmp_path,
):
    r = toy(tmp_path)
    assert names(sel(r, "python/pk/data.toml")) == ["test_top.py"]
    assert names(sel(r, "docs/GUIDE.md")) == ["test_docs.py"]
    assert names(sel(r, "docs/OTHER.md")) == []  # documentation nothing names: no test


def test_conftest_and_an_unreferenced_non_doc_file_mean_the_full_suite(tmp_path):
    r = toy(tmp_path)
    assert sel(r, "tests/conftest.py")[0] is None
    put(r, "tests/unit/conftest.py")
    assert sel(r, "tests/unit/conftest.py")[0] is None
    put(r, "tools/unknown.cfg")
    res = sel(r, "tools/unknown.cfg")
    assert res[0] is None and "nothing refers to it" in res[1]


def test_the_parse_cache_reparses_only_a_changed_file(tmp_path):
    r = toy(tmp_path)
    cache = tmp_path / "cache.json"
    assert ti.Graph(r, cache).parsed > 0
    assert ti.Graph(r, cache).parsed == 0
    put(r, "python/pk/low.py", "X = 2  # edited\n")
    assert ti.Graph(r, cache).parsed == 1
