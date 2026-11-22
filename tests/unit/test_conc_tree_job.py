import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/research/conc_tree_job.sh"


def _run(*args):
    return subprocess.run(
        ["bash", str(SCRIPT), *args], capture_output=True, text=True, timeout=30
    )


def test_missing_arguments_fail_closed():
    r = _run()
    assert r.returncode == 2 and "usage" in r.stderr


def test_a_missing_tree_or_model_fails_before_any_server_starts(tmp_path):
    assert "no yunshu tree" in _run(str(tmp_path), "m", "t", str(tmp_path)).stderr
    (tmp_path / "python/yunshu_engine").mkdir(parents=True)
    r = _run(str(tmp_path), str(tmp_path / "nomodel"), "t", str(tmp_path / "o"))
    assert r.returncode == 2 and "no model" in r.stderr


def test_the_probe_is_told_the_server_runs_without_observe_mode():
    """Speed A/Bs keep the server off observe mode (it costs TTFT); conc_probe refuses a non-observe engine without this flag."""
    assert "--allow-no-observe" in SCRIPT.read_text()


def test_the_length_fit_uses_the_served_models_tokenizer():
    """conc_probe fits prompt lengths with a tokenizer; its default is another model's (glm5 failed: cannot construct served length 4096)."""
    assert '--tokenizer "$MODEL_DIR"' in SCRIPT.read_text()


def test_the_exit_trap_does_not_turn_a_complete_run_into_rc_137():
    """wait on the kill -9'd server returns 137 and, as the trap's last status under set -e, failed complete runs (dsv4 r6 printed complete: true, rc=137)."""
    trap = next(x for x in SCRIPT.read_text().splitlines() if x.startswith("trap "))
    assert "wait $SRV 2>/dev/null || true;" in trap
