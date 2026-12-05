"""refactor-parity: a deleted path needs a complete PARITY.tsv row; renames and non-code paths do not (master scope rule 2)."""

import subprocess

import pytest

from yunshu_verify import refactor_parity as rp

HEAD = "path\tmechanism\tlives now in / why not needed\tevidence\n"


def rows(body: str):
    return rp.load_rows(HEAD + body)


def test_exact_prefix_glob_and_list_cells_cover_a_path():
    r = rows(
        "python/a.py python/b/\tm\tw\te\npython/c_*.py\tm\tw\te\nscripts/x.py tests/unit/test_x.py\tm\tw\te\n"
    )
    gone = [
        "python/a.py",
        "python/b/deep/z.py",
        "python/c_foo.py",
        "tests/unit/test_x.py",
        "python/other.py",
        "docs/gone.md",
    ]
    assert rp.uncovered(gone, r) == ["python/other.py"]  # docs are not checked


def test_a_row_with_an_empty_cell_does_not_count_and_a_bad_file_fails_closed():
    r = rows("python/a.py\tm\t\te\n")
    assert rp.uncovered(["python/a.py"], r) == ["python/a.py"]
    with pytest.raises(rp.ParityError, match="header"):
        rp.load_rows("a\tb\n")
    with pytest.raises(rp.ParityError, match="cells"):
        rp.load_rows(HEAD + "python/a.py\tonly\n")


def _git(repo, *a):
    subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)


def test_deleted_paths_come_from_the_diff_and_renames_are_moves(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "python").mkdir()
    body = "".join(
        f"line {i} of the module with enough text to be recognised as the same file\n"
        for i in range(40)
    )
    (tmp_path / "python/gone.py").write_text(body + "a\n")
    (tmp_path / "python/moved.py").write_text(body + "b\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    _git(tmp_path, "checkout", "-q", "-b", "cand")
    (tmp_path / "python/gone.py").unlink()
    _git(tmp_path, "mv", "python/moved.py", "python/renamed.py")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "cand")
    assert rp.removed_paths("main", "cand", tmp_path) == ["python/gone.py"]
    pf = tmp_path / "PARITY.tsv"
    pf.write_text(HEAD)
    missing, n = rp.check("main", "cand", pf, tmp_path)
    assert missing == ["python/gone.py"] and n == 1
    pf.write_text(HEAD + "python/gone.py\tm\tlives in x\tcell y\n")
    assert rp.check("main", "cand", pf, tmp_path)[0] == []
    with pytest.raises(rp.ParityError, match="not found"):
        rp.check("main", "cand", tmp_path / "nope.tsv", tmp_path)


def test_symbol_rows_cover_removed_functions_and_whole_file_rows_cover_symbols():
    r = rows(
        "python/a.py::Cls.*\tm\tw\te\npython/b.py::f\tm\tw\te\npython/c.py\tm\tw\te\n"
    )
    gone = [
        "python/a.py::Cls.x",
        "python/a.py::other",
        "python/b.py::f",
        "python/b.py::g",
        "python/c.py::h",
    ]
    assert rp.uncovered(gone, r) == ["python/a.py::other", "python/b.py::g"]


def test_removed_symbols_ignore_moves_and_renames(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "python").mkdir()
    (tmp_path / "python/a.py").write_text(
        "def keep(x):\n    return x + 1\n\ndef dead(x):\n    return x * 99\n\ndef moved(x):\n    return x - 7\n\n"
        "def old_name(x):\n    return x ** 3\n\nclass C:\n    def m(self):\n        return 1\n    def n(self):\n        return 2\n"
    )
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    _git(tmp_path, "checkout", "-q", "-b", "cand")
    (tmp_path / "python/a.py").write_text(
        "def keep(x):\n    return x + 1\n\ndef new_name(x):\n    return x ** 3\n\nclass C:\n    def m(self):\n        return 1\n"
    )
    (tmp_path / "python/b.py").write_text("def moved(x):\n    return x - 7\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "cand")
    assert rp.removed_symbols("main", "cand", tmp_path) == [
        "python/a.py::dead",
        "python/a.py::C.n",
    ]
    pf = tmp_path / "PARITY.tsv"
    pf.write_text(HEAD + "python/a.py::dead\tm\tw\te\n")
    missing, _ = rp.check("main", "cand", pf, tmp_path, symbols=True)
    assert missing == ["python/a.py::C.n"]
    # path level only: nothing deleted
    assert rp.check("main", "cand", pf, tmp_path)[0] == []


def test_cli_symbols_flag_reaches_check(tmp_path, monkeypatch):
    from yunshu_verify import cli_parser

    seen = {}

    def fake(base, cand, pf, repo, symbols=False):
        seen["symbols"] = symbols
        return [], 0

    monkeypatch.setattr(rp, "check", fake)
    pf = tmp_path / "p.tsv"
    pf.write_text(HEAD)
    assert cli_parser.main(["refactor-parity", "--parity", str(pf), "--symbols"]) == 0
    assert seen == {"symbols": True}
    assert cli_parser.main(["refactor-parity", "--parity", str(pf)]) == 0
    assert seen == {"symbols": False}
