import importlib.util
import pathlib
from types import SimpleNamespace

import pytest

_p = pathlib.Path(__file__).resolve().parents[2] / "scripts/research/warm_ttft_probe.py"
_s = importlib.util.spec_from_file_location("warm_ttft_probe", _p)
probe = importlib.util.module_from_spec(_s)
_s.loader.exec_module(probe)


def test_error_body_is_in_the_exception() -> None:
    with pytest.raises(RuntimeError, match="too long"):
        probe.check(SimpleNamespace(status_code=400, text="prompt too long"))
    probe.check(SimpleNamespace(status_code=200, text="ok"))
