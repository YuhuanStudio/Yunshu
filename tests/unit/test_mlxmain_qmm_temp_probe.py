from tests.support.harness_path import use_harness

use_harness()
import mlxmain_qmm_temp_probe as m  # noqa: E402


def test_shapes_group_divides_k():
    assert all(k % g == 0 for k, _n, _b, g in m.SHAPES)
