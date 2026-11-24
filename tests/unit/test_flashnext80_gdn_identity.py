from tests.support.harness_path import use_harness

use_harness()
import flashnext80_gdn_identity as gi  # noqa: E402


def test_parser():
    a = gi.build_parser().parse_args(
        ["--model", "/m", "--rows", "2", "3", "--out", "/o"]
    )
    assert a.rows == [2, 3] and a.layers == 3
