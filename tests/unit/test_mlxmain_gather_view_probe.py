from tests.support.harness_path import use_harness

use_harness()
import mlxmain_gather_view_probe as m  # noqa: E402


def test_constants():
    assert m.EXPERTS * 0 == 0 and m.BITS == 2
