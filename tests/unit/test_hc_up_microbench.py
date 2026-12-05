"""scripts/research/hc_up_microbench.py: the stand-in projection and the median helper (CPU only)."""

import importlib.util
from pathlib import Path

path = Path(__file__).parents[2] / "scripts/research/hc_up_microbench.py"
spec = importlib.util.spec_from_file_location("hc_up_microbench", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_median():
    assert mod.median_us([3.0, 1.0, 2.0]) == 2.0


def test_quantized_is_a_dict_with_bits_and_group_size():
    class FakeMx:
        uint32 = "u32"

        class random:
            @staticmethod
            def randint(*a):
                return FakeArr()

            @staticmethod
            def uniform(**k):
                return FakeArr()

    class FakeArr:
        def astype(self, d):
            return self

        def __mul__(self, o):
            return self

        def __add__(self, o):
            return self

        def __sub__(self, o):
            return self

    q = mod.Quantized(FakeMx, 8, 256, 8, 64, "bf16")
    assert set(q) == {"weight", "scales", "biases"} and (q.bits, q.group_size) == (
        8,
        64,
    )
