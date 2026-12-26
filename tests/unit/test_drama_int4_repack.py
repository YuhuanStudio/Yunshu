"""The repack's names and the arithmetic it rests on, without a checkpoint."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))


def test_an_expert_key_is_read():
    import drama_int4_repack as r

    m = r.EXPERT.fullmatch(
        "model.language_model.layers.3.mlp.experts.17.up_proj.scales"
    )
    assert m.groups() == ("3", "17", "up", "scales")
    assert r.mlx_name("3", "up") == "backbone.model.layers.3.mlp.switch_mlp.up_proj"


def test_the_packed_zero_point_is_eight_in_every_nibble():
    import drama_int4_repack as r

    word = r.PACKED_EIGHTS & 0xFFFFFFFF
    assert [(word >> (4 * k)) & 15 for k in range(8)] == [8] * 8
