import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import recover_ab_receipt as r  # noqa: E402


def test_receipt_means_and_identity():
    on = [{"dec_tps": 80.0, "ttft_s": 1.0}, {"dec_tps": 60.0, "ttft_s": 3.0}]
    off = [{"dec_tps": 40.0, "ttft_s": None}]
    out = r.receipt(on, off, [])
    assert out["identical"] and out["on"]["dec_tps"] == 70.0
    assert out["on"]["ttft_s"] == 2.0 and out["off"]["ttft_s"] is None


def test_receipt_reports_problems():
    assert not r.receipt([], [], ["x"])["identical"]


def test_single_problems():
    assert r.single_problems([]) == ["no decode rows"]
    assert r.single_problems([{"ctx": 1, "dec_tps": 5.0}]) == []
    assert r.single_problems([{"ctx": 2, "dec_tps": None}])


def test_tfbench_argv_carries_env_and_ctx():
    argv = r.tfbench_argv("M", Path("o"), ["A=1"], [1024, 8192])
    assert argv.count("--only-ctx") == 2 and "A=1" in argv
