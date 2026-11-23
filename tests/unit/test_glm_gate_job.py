"""scripts/research/glm_gate_job.py: the three GLM parts run in order, a failing part does not stop the others, the summary
lines and the exit code follow the parts, and a part passes only on exit 0 with a PASS verdict (stubbed parts; a fake script
for the subprocess path)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "glm_gate_job.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("glm_gate_job_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def gate():
    return _load()


def test_parts_in_order_with_the_gate_argv(gate):
    assert [name for name, _, _ in gate.PARTS] == [
        "admission_n4_ctx65536",
        "admission_n8_ctx32768",
        "apc_variant_restore",
    ]
    assert gate.PARTS[0][1:] == (
        "concurrent_admission.py",
        ["--n", "4", "--ctx", "65536"],
    )
    assert gate.PARTS[1][1:] == (
        "concurrent_admission.py",
        ["--n", "8", "--ctx", "32768"],
    )
    assert gate.PARTS[2][1:] == ("apc_variant_restore.py", [])


def test_sequencing_and_arguments(gate, tmp_path, capsys):
    calls = []

    def runner(name, script, extra, model, work):
        calls.append((name, script, extra, model, work))
        return True, "rc=0 VERDICT PASS []"

    results = gate.run_all("/m/glm", str(tmp_path), runner=runner)
    assert [c[0] for c in calls] == [
        "admission_n4_ctx65536",
        "admission_n8_ctx32768",
        "apc_variant_restore",
    ]
    assert all(c[3] == "/m/glm" for c in calls)
    assert [c[4] for c in calls] == [str(tmp_path / n) for n, _, _ in gate.PARTS]
    assert all(ok for _, ok, _ in results)
    out = capsys.readouterr().out
    assert out.count("GLM_PART ") == 3
    assert "GLM_PART admission_n4_ctx65536 PASS rc=0 VERDICT PASS []" in out


def test_failing_part_does_not_stop_the_others(gate, tmp_path, monkeypatch, capsys):
    calls = []

    def runner(name, script, extra, model, work):
        calls.append(name)
        if name == "admission_n8_ctx32768":
            return False, "rc=0 VERDICT FAIL [('x',)]"
        return True, "rc=0 VERDICT PASS []"

    monkeypatch.setattr(gate, "run_part", runner)
    code = gate.main(["--model", "/m/glm", "--work", str(tmp_path)])
    assert calls == [name for name, _, _ in gate.PARTS]
    out = capsys.readouterr().out
    assert "GLM_PART admission_n8_ctx32768 FAIL" in out
    assert "GLM_PART apc_variant_restore PASS" in out
    assert out.strip().splitlines()[-1] == "GLM_GATE FAIL"
    assert code == 1


def test_all_pass_exits_zero(gate, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gate, "run_part", lambda *a: (True, "rc=0 VERDICT PASS []"))
    assert gate.main(["--model", "/m/glm", "--work", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "GLM_GATE PASS"


@pytest.mark.parametrize(
    "rc, out, ok",
    [
        (0, "x\nVERDICT PASS []\n", True),
        (0, "VERDICT FAIL [('a',)]\n", False),
        (1, "VERDICT PASS []\n", False),  # a nonzero exit fails even with a PASS line
        (0, "no verdict printed\n", False),  # no VERDICT line fails closed
        (0, "", False),
        (
            0,
            "VERDICT FAIL []\nVERDICT PASS []\n",
            True,
        ),  # the last verdict line decides
        (0, "VERDICT PASS []\nVERDICT FAIL []\n", False),
    ],
)
def test_parse_verdict(gate, rc, out, ok):
    got, detail = gate.parse_verdict(rc, out)
    assert got is ok
    assert detail.startswith(f"rc={rc}")


def test_memory_override_is_never_passed(gate, monkeypatch):
    env = {"YUNSHU_MAX_MEMORY_GB": "48", "YUNSHU_DRAFT": "off", "PATH": "/bin"}
    child = gate.child_env(env)
    assert "YUNSHU_MAX_MEMORY_GB" not in child
    assert child == {"YUNSHU_DRAFT": "off", "PATH": "/bin"}
    for _, script, extra in gate.PARTS:
        argv = gate.part_argv(script, "/m/glm", "/w", extra)
        assert not any("YUNSHU_MAX_MEMORY_GB" in a for a in argv)
        assert argv[1] == str(gate.SCRIPTS / script)
        assert argv[2:6] == ["--model", "/m/glm", "--work", "/w"]


def test_run_part_subprocess_reads_the_verdict(gate, tmp_path, monkeypatch, capsys):
    """The real subprocess path: a fake part that exits 0 but prints FAIL must not pass; one that prints PASS must."""
    fake = tmp_path / "fake_part.py"
    fake.write_text(
        "import sys\n"
        "print('part ran', sys.argv[1:])\n"
        "print('VERDICT ' + ('PASS []' if '--n' not in sys.argv else 'FAIL [1]'))\n"
    )
    monkeypatch.setattr(gate, "SCRIPTS", tmp_path)
    ok, detail = gate.run_part(
        "p", "fake_part.py", ["--n", "4"], "/m/glm", str(tmp_path / "w")
    )
    assert ok is False and "FAIL" in detail
    ok, detail = gate.run_part("p", "fake_part.py", [], "/m/glm", str(tmp_path / "w"))
    assert ok is True and detail == "rc=0 VERDICT PASS []"
    out = capsys.readouterr().out
    assert "part ran" in out
    assert (tmp_path / "w").is_dir()
