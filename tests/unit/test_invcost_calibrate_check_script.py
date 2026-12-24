"""scripts/research/invcost_calibrate_check.py loads and uses the served-check helpers."""

import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[2] / "scripts/research/invcost_calibrate_check.py"
spec = importlib.util.spec_from_file_location("invcost_calibrate_check", PATH)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_it_waits_for_its_own_server_and_names_the_model():
    for name in ("wait_up", "model_name", "stream", "own"):
        assert callable(getattr(script.served, name))
