from tests.support.harness_path import use_harness

use_harness()
import mlxmain_sdpa_probe as m  # noqa: E402


def test_modes():
    assert m.modes(2048, 32768) == ["causal", "array_bool", "array_add"]
