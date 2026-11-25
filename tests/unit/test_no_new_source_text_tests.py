"""MS-124: a test exercises behaviour; it does not grep the implementation's source for a string.

The known offenders are listed in tests/fixtures/source_text_tests_known.txt and the list only shrinks. A new test that reads
source and asserts a substring fails here; rewrite it to call the code, or (for a repo-wide structure guard) put
``# source-scan: <reason>`` in the function.
"""

from __future__ import annotations

from pathlib import Path

from tests.support.source_text_scan import offenders

ROOT = Path(__file__).resolve().parents[2]
KNOWN = {
    line.strip()
    for line in (ROOT / "tests/fixtures/source_text_tests_known.txt")
    .read_text()
    .splitlines()
    if line.strip() and not line.startswith("#")
}


def test_no_new_source_text_tests():
    new = offenders(ROOT / "tests/unit") - KNOWN
    assert not new, (
        f"source-text tests (run the code instead, or mark a structure guard with '# source-scan: reason'): {sorted(new)}"
    )


def test_the_known_list_only_shrinks():
    gone = KNOWN - offenders(ROOT / "tests/unit")
    assert not gone, (
        f"fixed or removed, delete these rows from tests/fixtures/source_text_tests_known.txt: {sorted(gone)}"
    )


def test_the_detector_finds_a_source_grep_and_honours_the_marker(tmp_path):
    (tmp_path / "test_a.py").write_text(
        "import inspect\nimport mod\n\n"
        "def test_greps():\n    assert 'x = 1' in inspect.getsource(mod)\n\n"
        "def test_runs():\n    assert mod.x == 1\n\n"
        "def test_structure():\n    # source-scan: no hard-coded paths anywhere\n    assert 'x' not in inspect.getsource(mod)\n"
    )
    assert offenders(tmp_path) == {"test_a.py::test_greps"}
