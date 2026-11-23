"""unit_test_problem parses a test file once per file version, not once per referenced test (the suite's verify tests spent 6 s each on it)."""

import ast

from yunshu_verify import coverage as cov


def test_a_test_file_is_parsed_once_for_many_refs(tmp_path, monkeypatch):
    f = tmp_path / "tests" / "unit" / "test_x.py"
    f.parent.mkdir(parents=True)
    f.write_text("def test_a():\n    pass\n\n\ndef test_b():\n    pass\n")
    monkeypatch.setattr(cov, "REPO_ROOT", tmp_path)
    cov._function_names.cache_clear()
    calls = []
    real = ast.parse
    monkeypatch.setattr(ast, "parse", lambda *a, **k: calls.append(1) or real(*a, **k))
    refs = ["tests/unit/test_x.py::test_a", "tests/unit/test_x.py::test_b"] * 5
    assert [cov.unit_test_problem(r) for r in refs] == [None] * 10
    assert len(calls) == 1
    assert "no function test_c" in cov.unit_test_problem("tests/unit/test_x.py::test_c")
    f.write_text("def test_c():\n    pass\n")  # a new file version is parsed again
    assert cov.unit_test_problem("tests/unit/test_x.py::test_c") is None
