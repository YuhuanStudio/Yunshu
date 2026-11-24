"""CPU preflight for the GPU web tool probe and its validator (yunshu_verify.probes)."""

import importlib.util
from pathlib import Path

from tests.support.harness_path import harness_path

ROOT = Path(__file__).resolve().parents[2]


def load_probe():
    spec = importlib.util.spec_from_file_location(
        "websearch_probe", harness_path("websearch_probe.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parser_and_fail_closed_evidence():
    module = load_probe()
    args = module.parser().parse_args(
        ["--model", "/model", "--src", "/tree/python", "--out", "/output.jsonl"]
    )
    assert not args.baseline
    assert module.validate([])[0] is False
    assert module.validate([{"complete": True}])[0] is False
    assert (
        module.validate([{"check": "search", "pass": False}, {"complete": True}])[0]
        is False
    )
    assert (
        module.validate(
            [{"check": "search", "pass": True}, {"complete": True, "pass": True}]
        )[0]
        is True
    )


def test_probe_dependency_import_order_in_fresh_cpu_process():
    import subprocess
    import sys

    script = harness_path("websearch_probe.py")
    code = "import sys; sys.path.insert(0, sys.argv[1]); import websearch_probe; deps = websearch_probe.load_dependencies(); assert len(deps) == 5"
    result = subprocess.run(
        [sys.executable, "-c", code, str(script.parent)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
