"""CPU checks of the memory A/B harness (no server, no GPU)."""

import importlib.util
import pathlib
import sys

import pytest

from tests.support.harness_path import harness_path, use_harness
from tests.support.model_paths import model_dir

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load():
    path = harness_path() / "memory_ab.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("memory_ab_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("size", [8192, 32768])
def test_turn1_document_is_sized_in_tokens(size):
    # the 7B and 3B Qwen2.5 checkpoints share one tokenizer
    tokenizer_dir = next(
        (
            d
            for d in (
                model_dir("Qwen2.5-7B-Instruct-4bit"),
                model_dir("Qwen2.5-3B-Instruct-4bit"),
            )
            if (d / "tokenizer.json").exists()
        ),
        None,
    )
    if tokenizer_dir is None:
        pytest.skip("tokenizer checkpoint not on this machine")
    m = _load()
    import prompt_len

    tok = prompt_len.load_tokenizer(tokenizer_dir)
    doc = m.turn1_document(tok, size)
    served = prompt_len.served_tokens(tok, doc)
    assert abs(served - size) <= 0.02 * size


def test_code_doc_is_deterministic_and_sized():
    m = _load()
    a, b = m.code_doc(7, 2000), m.code_doc(7, 2000)
    assert a == b and a != m.code_doc(8, 2000)
    assert len(a) > 2000


def test_arm_env_is_per_arm(monkeypatch, tmp_path):
    m = _load()
    seen = {}

    def fake_run(name, tree, model, port, rep, emit, extra_env=None):
        seen[name] = dict(extra_env or {})

    monkeypatch.setattr(m, "run_arm", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "memory_ab.py",
            "--arm",
            "a=/x",
            "--arm",
            "b=/y",
            "--arm-env",
            "b:YUNSHU_APC_MEMORY_GB=0",
            "--model",
            "/m",
            "--reps",
            "1",
            "--out",
            str(tmp_path / "o.jsonl"),
        ],
    )
    m.main()
    assert seen == {"a": {}, "b": {"YUNSHU_APC_MEMORY_GB": "0"}}
    assert '"complete": true' in (tmp_path / "o.jsonl").read_text()


def test_trim_ttft_summary_is_a_per_phase_median():
    use_harness()
    import trim_ttft

    rows = [
        {"phase": "hit_now", "secs": 0.9},
        {"phase": "hit_now", "secs": 1.1},
        {"phase": "hit_now", "secs": 1.0},
        {"phase": "hit_after_idle", "secs": 1.3},
    ]
    assert trim_ttft.summarize(rows) == {"hit_now": 1.0, "hit_after_idle": 1.3}


def test_apc_clone_probe_parses_arguments():
    import pytest

    use_harness()
    import apc_clone_probe

    with pytest.raises(SystemExit) as exc:
        apc_clone_probe.main(["--help"])
    assert exc.value.code == 0


def test_apc_restore_probe_parses_arguments():
    import pytest

    use_harness()
    import apc_restore_probe

    with pytest.raises(SystemExit) as exc:
        apc_restore_probe.main(["--help"])
    assert exc.value.code == 0


def test_apc_restore_time_parses_arguments():
    import pytest

    use_harness()
    import apc_restore_time

    with pytest.raises(SystemExit) as exc:
        apc_restore_time.main(["--help"])
    assert exc.value.code == 0


def test_server_that_died_at_startup_reports_its_log_and_stops_cleanly(tmp_path):
    import subprocess

    m = _load()
    log = tmp_path / "server.log"
    log.write_text("Cannot listen on 127.0.0.1:18995: Address already in use\n")
    assert "Address already in use" in m.log_tail(str(log))
    assert "no log" in m.log_tail(str(tmp_path / "missing.log"))
    proc = subprocess.Popen(["true"], start_new_session=True)
    proc.wait()
    m.stop_server(proc)  # the process group is gone: must not raise
