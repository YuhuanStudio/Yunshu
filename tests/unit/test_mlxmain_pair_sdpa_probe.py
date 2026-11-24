from tests.support.harness_path import use_harness

use_harness()
import mlxmain_pair_sdpa_probe as m  # noqa: E402


def test_modes():
    assert m.pair_modes() == ["none", "causal", "array"]
