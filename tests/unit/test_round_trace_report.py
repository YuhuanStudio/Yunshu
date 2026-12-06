import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "round_trace_report",
    Path(__file__).parents[2] / "scripts/research/round_trace_report.py",
)
rtr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rtr)


def test_split_and_summarize():
    recs = [
        {"k": "round", "t": 0.01 * i, "drafted": 2, "landed": i % 3} for i in range(60)
    ]
    recs += [
        {"k": "round", "t": 10 + 0.01 * i, "drafted": 1, "landed": 1} for i in range(60)
    ]
    segs = rtr.split(recs, 0.5)
    assert [len(s) for s in segs] == [60, 60]
    s = rtr.summarize(segs[0])
    assert s["depth"][2]["n"] == 59
    assert s["accept_pos"][0] > s["accept_pos"][1]
    assert rtr.summarize(segs[1])["accept_pos"] == {0: 1.0}
