"""Warm-layer allocation: some layers filled completely out of the same total slots (numpy only, no MLX).
The setting YUNSHU_ESTREAM_WARM_LAYERS carries it into expert_stream.attach (tests/unit/test_expert_stream_warm.py)."""

import numpy as np

from yunshu_engine import expert_policy as ep
from yunshu_engine import settings

E = 32
LAYERS = [0, 1, 2, 3]
EXPERTS = dict.fromkeys(LAYERS, E)
FLOORS = dict.fromkeys(LAYERS, 4)


def _counts():
    """Layer 0 concentrated on 3 experts, 1 on 10, 2 spread over all, 3 on 20: spread order 2, 3, 1, 0."""
    out = {}
    for ly, n in zip(LAYERS, (3, 10, 32, 20), strict=True):
        c = np.zeros(E)
        c[:n] = np.arange(n, 0, -1) + 50
        out[ly] = c
    return out


def test_warm_zero_is_the_concentration_allocation():
    c = _counts()
    assert ep.warm_slots(c, LAYERS, EXPERTS, FLOORS, 64, 0) == ep.layer_slots(c, LAYERS, EXPERTS, FLOORS, 64)


def test_the_most_spread_layers_are_filled_and_the_total_is_kept():
    c = _counts()
    out = ep.warm_slots(c, LAYERS, EXPERTS, FLOORS, 64, 1)
    assert out[2] == E and sum(out.values()) == 64
    out2 = ep.warm_slots(c, LAYERS, EXPERTS, FLOORS, 80, 2)
    assert out2[2] == E and out2[3] == E and sum(out2.values()) == 80
    assert all(out2[ly] >= FLOORS[ly] for ly in LAYERS)


def test_too_many_warm_layers_for_the_budget_fill_fewer_never_overspend():
    c = _counts()
    for warm in range(0, 9):
        out = ep.warm_slots(c, LAYERS, EXPERTS, FLOORS, 48, warm)
        assert sum(out.values()) <= 48 and all(out[ly] >= FLOORS[ly] for ly in LAYERS)
    assert sum(1 for v in ep.warm_slots(c, LAYERS, EXPERTS, FLOORS, 48, 8).values() if v == E) == 1


def test_a_layer_without_a_profile_entry_counts_as_the_most_spread():
    c = _counts()
    del c[0]
    out = ep.warm_slots(c, LAYERS, EXPERTS, FLOORS, 64, 1)
    assert out[0] == E  # unknown traffic: the safest layer to fill is the one nothing is known about


def test_the_setting_exists_default_off_and_is_experimental():
    s = settings.REGISTRY["YUNSHU_ESTREAM_WARM_LAYERS"]
    assert s.default == 0 and s.stability == "experimental" and s.decide and s.added
