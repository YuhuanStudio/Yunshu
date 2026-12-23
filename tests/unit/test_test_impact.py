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


def test_a_source_named_by_path_in_a_string_is_a_dependency(tmp_path):
    r = toy(tmp_path)
    put(
        r,
        "tests/unit/test_loader.py",
        "import importlib.util\nfrom pathlib import Path\nspec = importlib.util.spec_from_file_location('t', Path('.') / 'scripts' / 'dev' / 'loaded.py')\n",
    )
    put(r, "scripts/dev/loaded.py", "A = 1\n")
    assert "test_loader.py" in names(sel(r, "scripts/dev/loaded.py"))


def test_the_retro_replay_counts_commits_whose_own_test_was_selected(tmp_path):
    import subprocess

    r = toy(tmp_path)

    def git(*a):
        subprocess.run(
            ["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@t", *a],
            check=True,
            capture_output=True,
        )

    git("init", "-q", "-b", "main")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    put(r, "python/pk/low.py", "X = 2\n")
    put(r, "tests/unit/test_top.py", "from pk.top import f\n# changed\n")
    git("add", "-A")
    git("commit", "-q", "-m", "fix")  # the source and its covering test change together
    put(r, "python/other/solo.py", "Y = 3\n")
    put(
        r,
        "tests/unit/test_docs.py",
        "open('docs/GUIDE.md')  # unrelated to the other package\n",
    )
    git("add", "-A")
    git("commit", "-q", "-m", "gap")  # the test changed is not one the source reaches
    res = ti.retro(r, 5)
    assert res["commits"] == 2 and res["selected"] == 1
    assert [m["missing"] for m in res["missed"]] == [["tests/unit/test_docs.py"]]


def test_a_bare_module_name_shared_by_two_files_makes_both_dependencies(tmp_path):
    r = toy(tmp_path)
    put(r, "scripts/dev/shared.py", "A = 1\n")
    put(
        r, "python/pk/shared.py", "B = 1\n"
    )  # same stem: `import shared` after a sys.path insert could be either
    put(
        r,
        "tests/unit/test_shared.py",
        "import sys\nsys.path.insert(0, 'scripts/dev')\nimport shared\n",
    )
    assert "test_shared.py" in names(sel(r, "scripts/dev/shared.py"))
    assert "test_shared.py" in names(sel(r, "python/pk/shared.py"))


def test_an_extensionless_script_path_and_a_long_module_word_name_their_source(
    tmp_path,
):
    r = toy(tmp_path)
    put(r, "scripts/dev/runner_tool.py", "A = 1\n")
    put(r, "python/pk/long_module_name.py", "B = 1\n")
    put(
        r,
        "tests/unit/test_by_path.py",
        "import subprocess\nsubprocess.run(['scripts/dev/runner_tool'])\n",
    )
    put(
        r,
        "tests/unit/test_by_word.py",
        "import importlib\nimportlib.import_module('x.' + 'long_module_name')\n",
    )
    assert "test_by_path.py" in names(sel(r, "scripts/dev/runner_tool.py"))
    assert "test_by_word.py" in names(sel(r, "python/pk/long_module_name.py"))


def test_touched_names_include_what_the_new_code_starts_and_stops_calling():
    old = "def route(engine):\n    return engine.generate(1)\n\n\ndef other():\n    pass\n"
    new = "def route(engine):\n    return engine.generate_image(1)\n\n\ndef other():\n    pass\n"
    assert ti.changed_names(old, new) == {"route", "generate", "generate_image"}
    cls = "class Row:\n    def __init__(self):\n        self.a = {}\n"
    assert ti.changed_names("", cls) == {"Row"}


def test_names_list_holds_the_stand_in_nobody_would_run(tmp_path):
    r = toy(tmp_path)
    put(r, "python/pk/route.py", "def handle(e):\n    return e.paint_picture()\n")
    put(
        r,
        "tests/unit/test_fake.py",
        "from pk import route\n\n\nclass Painter:\n    def paint(self):\n        pass\n",
    )
    put(
        r,
        "tests/unit/test_patch.py",
        "from pk import route\n\n\ndef test_x(monkeypatch):\n    monkeypatch.setattr(route, 'handle', None)\n",
    )
    put(r, "tests/unit/test_elsewhere.py", "def paint():\n    pass\n")
    g = ti.Graph(r)
    changed = ["python/pk/route.py"]
    found = ti.by_names(
        g,
        ti.impacted(g, changed)[0],
        changed,
        lambda f: "def handle(e):\n    return e.paint()\n",
    )
    assert found == {
        "tests/unit/test_fake.py": ["paint"],
        "tests/unit/test_patch.py": ["handle"],
    }
