import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "sdpa_split_probe",
    Path(__file__).resolve().parents[2] / "scripts/research/sdpa_split_probe.py",
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_window_mask_is_causal_and_bounded():
    m = probe.window_mask(10, 3, 5, 8, 4)  # queries 10..12, keys 5..12, window 4
    assert m[0] == [False, False, False, False, False, False, False, False][:0] + [
        k > 6 and k <= 10 for k in range(5, 13)
    ]
    assert m[2][-1] and not m[2][0] and sum(m[2]) == 4
