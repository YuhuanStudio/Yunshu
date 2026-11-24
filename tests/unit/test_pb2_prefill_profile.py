import importlib.util

from tests.support.harness_path import harness_path


def test_summarize():
    p = harness_path("pb2_prefill_profile.py")
    spec = importlib.util.spec_from_file_location("pp", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    s = m.summarize([(0, "gdn", 0.1), (1, "gdn", 0.3), (3, "attn", 0.2)])
    assert s["gdn"] == {"total": 0.4, "calls": 2, "mean_ms": 200.0}
    assert s["attn"]["calls"] == 1
