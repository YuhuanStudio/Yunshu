import importlib.util

from tests.support.harness_path import harness_path

spec = importlib.util.spec_from_file_location(
    "apc_chunked_restore_probe", harness_path("apc_chunked_restore_probe.py")
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_plan_matches_qwen4_scale():
    p = m.plan(819200, 12, 2, 256)
    assert p["per_token"] == 12 * 2 * 2 * 256 * 2
    assert p["total"] == p["per_token"] * 819200
    assert 18 < p["total_gib"] < 20
