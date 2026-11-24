"""gate.sh and `yunshu-verify gate` read one stage table, so their stage names cannot drift apart."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path

from yunshu_verify import gate

ROOT = Path(__file__).resolve().parents[2]
TABLE = tomllib.loads((ROOT / "python/yunshu_verify/gate_stages.toml").read_text())


def _helper():
    spec = importlib.util.spec_from_file_location(
        "gate_stages", ROOT / "scripts/release/gate_stages.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_verify_stages_are_the_table_rows_it_runs():
    assert set(gate.GATE_STAGES) == {
        n for n, s in TABLE["stage"].items() if s["runner"] in ("both", "verify")
    }
    assert TABLE["default"] == gate.DEFAULT_STAGES
    assert set(gate.DEFAULT_STAGES) <= set(gate.GATE_STAGES)


def test_sh_expands_aliases_and_refuses_unknown_and_verify_only_stages():
    h = _helper()
    assert h.expand("install,soak", TABLE) == ["install", "soak-mmlu", "soak-realistic"]
    assert h.expand("service, install", TABLE) == ["service", "install"]
    assert h.expand("soak,soak-mmlu", TABLE) == ["soak-mmlu", "soak-realistic"]
    for bad in ("nope", "long"):
        try:
            h.expand(bad, TABLE)
        except ValueError as exc:
            assert bad in str(exc)
        else:
            raise AssertionError(bad)


def test_sh_stage_names_in_the_script_are_all_in_the_table():
    # every `has <name>` / `log "stage <name>"` the script reacts to is a table stage or alias
    import re

    names = set(TABLE["stage"]) | set(TABLE["alias"])
    text = (ROOT / "scripts/release/gate.sh").read_text()
    used = set(re.findall(r"\bhas ([a-z0-9-]+)", text))
    assert used <= names, used - names


def test_helper_cli_exits_2_on_an_unknown_stage():
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts/release/gate_stages.py"), "install,bogus"],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2 and "bogus" in run.stderr
    ok = subprocess.run(
        [sys.executable, str(ROOT / "scripts/release/gate_stages.py"), "soak"],
        capture_output=True,
        text=True,
    )
    assert ok.stdout.strip() == "soak-mmlu,soak-realistic"
