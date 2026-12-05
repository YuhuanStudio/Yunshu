"""scripts/research/fn_step_dispatches.py: the capture window brackets exactly the step (CPU, fake interposer)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "fn_step_dispatches",
    Path(__file__).parents[2] / "scripts/research/fn_step_dispatches.py",
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class FakeLib:
    def __init__(self):
        self.log = []

    def metalrt_cap_begin(self):
        self.log.append("begin")

    def metalrt_cap_end(self):
        self.log.append("end")
        return 7


def test_count_brackets_step_between_syncs():
    lib = FakeLib()
    log = lib.log
    got = mod.count(lib, lambda: log.append("step"), 2, lambda: log.append("sync"))
    assert got == [7, 7]
    assert log[:5] == ["sync", "begin", "step", "sync", "end"]
