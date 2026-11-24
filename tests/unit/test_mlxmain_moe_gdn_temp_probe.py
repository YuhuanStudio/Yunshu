from tests.support.harness_path import use_harness

use_harness()
import mlxmain_moe_gdn_temp_probe as m  # noqa: E402


def test_constants():
    assert m.EXPERTS == 512 and m.TOPK == 10
