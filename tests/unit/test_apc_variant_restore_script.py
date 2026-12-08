"""scripts/research/apc_variant_restore.py: every phase runs and the verdict logic names the failures (a stubbed server)."""

import importlib.util
import sys
from pathlib import Path

from tests.support.timing import wall_clock

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "apc_variant_restore.py"
)


def _load():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location(
        "apc_variant_restore_under_test", SCRIPT
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _result(cached=0, text="ok", lp=(("t", -0.5, ()),)):
    return {"text": text, "lp": list(lp), "cached": cached}


def _runner(overrides=None, calls=None):
    overrides = overrides or {}

    def phase(model, work, home, name, env, prompts, port, drain=False):
        if calls is not None:
            calls.append((name, home, dict(env), len(prompts), drain))
        out = [
            _result(cached=42 if (name in ("p1", "p4") and i == 1) else 0)
            for i in range(len(prompts))
        ]
        if name == "p2":
            out = [_result(cached=21400)]
        out = overrides.get(name, out)
        return out

    return phase


def test_every_phase_runs_and_a_clean_run_passes(tmp_path):
    mod = _load()
    calls: list = []
    r = mod.run_phases(_runner(calls=calls), "m", str(tmp_path), 18994, "A", "B")
    assert [c[0] for c in calls] == ["p1", "p2", "p3", "p4", "p5", "p6"]
    assert calls[0][4] is True and all(not c[4] for c in calls[1:])
    assert calls[2][2] == {"YUNSHU_DRAFT": "off"} and calls[5][2] == {
        "YUNSHU_APC_MEMORY_GB": "0"
    }
    assert (
        len({c[1] for c in calls if c[0] in ("p1", "p4", "p5", "p6")}) == 4
    )  # their own homes
    assert mod.verdict(r) == []
    text = mod.report(r)
    assert "p6 (APC off) 0" in text and "p6-p1.B 0.0" in text


def test_each_gate_names_its_failure(tmp_path):
    mod = _load()
    off = _result(lp=(("t", -0.65, ()),))
    for phase, replacement, needle in (
        ("p2", [_result(cached=42)], "p2: no SSD hit"),
        ("p3", [_result(cached=7)], "p3: a checkpoint of another variant"),
        ("p5", [off], "p5: differs from p1.B"),
        ("p6", [off], "p6: differs from p1.B"),
    ):
        r = mod.run_phases(
            _runner({phase: replacement}), "m", str(tmp_path), 18994, "A", "B"
        )
        assert any(needle in b for b in mod.verdict(r)), (phase, mod.verdict(r))
    r = mod.run_phases(
        _runner({"p4": [_result(), off]}), "m", str(tmp_path), 18994, "A", "B"
    )
    assert any(b.startswith("p4: differs") for b in mod.verdict(r))
    r = mod.run_phases(_runner({"p3": [off]}), "m", str(tmp_path), 18994, "A", "B")
    assert any("p3: differs from the plain cold run p5" in b for b in mod.verdict(r))


def test_main_runs_end_to_end_on_stubs(tmp_path, monkeypatch, capsys):
    mod = _load()
    monkeypatch.setattr(mod.prompt_len, "load_tokenizer", lambda model: object())
    monkeypatch.setattr(mod.probe, "make_prompt", lambda tok, n: "word " * 4)
    monkeypatch.setattr(mod, "phase", _runner())
    monkeypatch.setattr(sys, "argv", ["x", "--model", "m", "--work", str(tmp_path)])
    mod.main()
    out = capsys.readouterr().out
    assert "VERDICT PASS" in out and "p6 (APC off)" in out
    monkeypatch.setattr(mod, "phase", _runner({"p6": [_result(lp=(("t", -0.9, ()),))]}))
    try:
        mod.main()
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("a differing p6 must exit 1")
    assert "VERDICT FAIL" in capsys.readouterr().out


@wall_clock
def test_a_long_request_prints_while_it_waits(capsys):
    """gpuq kills a job silent for 10 minutes; the GLM runs of 2026-11-17 died that way waiting on a streamed prefill."""
    import time

    sys.path.insert(0, str(SCRIPT.parent))
    import apc_restart_probe as probe

    with probe.heartbeat("t", every=0.05):
        time.sleep(0.3)
    assert capsys.readouterr().out.count("[t] still running") >= 3


def test_swap_onset_probe_parses_the_macos_counters():
    sys.path.insert(0, str(SCRIPT.parent))
    import swap_onset_probe as sp

    assert (
        sp.parse_swapusage(
            "vm.swapusage: total = 5120.00M  used = 3771.94M  free = 1348.06M  (encrypted)"
        )
        == 3771.94
    )
    assert (
        sp.parse_swapusage("vm.swapusage: total = 8.00G  used = 2.00G  free = 6.00G")
        == 2048.0
    )
    assert (
        sp.parse_swapouts("Pages free: 5.\nSwapins:  10.\nSwapouts:   20480.\n")
        == 20480
    )
    assert sp.parse_swapouts("Pages free: 5.") == 0


def test_the_task_vm_info_reads_this_process():
    from yunshu_engine.footprint_sampler import self_footprint_bytes, self_task_vm_info

    vm = self_task_vm_info()
    assert vm["resident"] > 0 and vm["compressed"] >= 0
    assert 0.5 < vm["phys_footprint"] / max(1, self_footprint_bytes()) < 2.0
