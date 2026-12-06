import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "prefill_split", Path(__file__).parents[2] / "scripts/research/prefill_split.py"
)
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)


def test_summarize_and_counts():
    rec = ps.Recorder()
    for span in range(2):
        rec.new_span(2048)
        for layer in range(2):
            rec.op("hc", 1.0, 0.1)
            rec.op("gdn" if layer == 0 else "qsa", 2.0, 0.2)
            rec.op("moe", 3.0, 0.3)
            rec.op("hc", 1.0, 0.1)
            rec.end_layer(0.1 * (layer + 1) + span, 0.01 * (layer + 1))
    s = ps.summarize(rec)
    assert s["mean_ms_per_span"]["hc"] == 4.0
    assert s["mean_ms_per_span"]["moe"] == 6.0
    assert s["span_total_ms"]["0"] == 14.0
    assert s["layers"]["1"][1]["retained_gib"] == 0.1
    want = ps.expected_counts(1, 1, 0)
    assert ps.check_counts(s["counts_first_span"], want) == []
    assert ps.check_counts({"gdn": 0}, want)


def test_summarize_sub_sums_gdn_inner_ops_per_span():
    rec = ps.Recorder()
    rec.span = 0
    rec.sub += [
        (0, "conv", 1.0),
        (0, "conv", 2.0),
        (0, "qk_norm", 0.5),
        (1, "conv", 4.0),
    ]
    assert ps.summarize_sub(rec) == {
        "0": {"conv": 3.0, "qk_norm": 0.5},
        "1": {"conv": 4.0},
    }
