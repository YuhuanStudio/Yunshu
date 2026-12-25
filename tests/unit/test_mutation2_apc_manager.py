"""Kill tests for yunshu_engine/apc_manager.py survivors (hk-mut-engine).

No MLX device is used: the coordinator and manager are built with __new__ plus stub attributes,
and mlx_vlm's adjust_prefix_to_text_suffix_boundary is replaced by a monkeypatched identity.
"""

import pytest

from yunshu_engine import apc_manager as am

# ---- thin_chain (pure) ----


def test_thin_chain_drops_a_redundant_anchor_between_close_neighbours():  # 0
    assert am.thin_chain({"k0": 3111, "k1": 4971, "k2": 4656}, 8182) == ["k0", "k1"]


def test_thin_chain_judges_the_newest_anchor_against_its_predecessor_gap():  # 1
    assert am.thin_chain({"k0": 7469, "k1": 1825}, 4098) == ["k1", "k0"]


# ---- YunshuAPCManager.last_user_boundary / _head_boundary_loop (pure token scans) ----


def _mgr_stub(head_marker, prefill_alignment=0):
    m = am.YunshuAPCManager.__new__(am.YunshuAPCManager)
    m.head_marker = head_marker
    m.prefill_alignment = prefill_alignment
    return m


def test_head_boundary_loop_finds_the_marker_pair_it_starts_on():  # 10, 11, 12
    m = _mgr_stub((7, 8))
    assert m._head_boundary_loop([1, 2, 7, 8, 3]) == 2
    assert m._head_boundary_loop([1, 7, 5, 6, 7]) == 0  # 7 not followed by 8
    assert (
        m._head_boundary_loop([1, 7, 9, 8, 3]) == 0
    )  # 8 two tokens later is not a marker


# 10, 11
def test_head_boundary_loop_a_leading_pair_is_the_system_turn_not_a_boundary():
    m = _mgr_stub((7, 8))
    assert m._head_boundary_loop([7, 8, 1, 2, 3]) == 0


def test_last_user_boundary_sees_a_marker_at_the_last_possible_index():  # 13
    m = _mgr_stub((7, 8))
    assert m.last_user_boundary([1, 2, 7, 8]) == 2


def test_last_user_boundary_returns_the_latest_marker():
    m = _mgr_stub((7, 8))
    assert m.last_user_boundary([7, 8, 1, 7, 8, 2]) == 3


# ---- _Coordinator.checkpoint_lengths (stub manager, identity adjust) ----


class _StubMgr:
    prefill_alignment = 0
    block_size = 64
    checkpoint_interval_tokens = 0
    keep_interval_checkpoint = True
    exact_cache_min_tokens = 1
    prefill_stride = 0
    divergence_cuts = False
    _generation = 0
    prefill_grid = None
    aligned_points = am.YunshuAPCManager.aligned_points

    def __init__(self, **kw):
        self.__dict__.update(kw)
        self.head_value = kw.get("head_value", 0)
        self.turn_value = kw.get("turn_value", 0)
        self.div_value = kw.get("div_value", 0)

    def divergence_point(self, ids, keep=None):
        return self.div_value

    def tail_cut(self, ids, after=0):
        return 0

    def fork_points(self, final):
        return []

    def register_fork_points(self, ids, points):
        pass

    def last_turn_start(self, ids):
        return self.turn_value

    def head_boundary(self, ids):
        return self.head_value

    def note_head(self, *a, **k):
        pass

    def begin_request(self):
        pass

    def align_prefill_boundary(self, n):
        return n

    def semantic_boundaries(self, ids):
        return []


def _coord(mgr, final):
    c = am._Coordinator.__new__(am._Coordinator)
    c.manager = mgr
    c.checkpoint_len = lambda ids, media: final
    c.request = lambda ids: None
    return c


@pytest.fixture
def identity_adjust(monkeypatch):
    seen = {}

    def adjust(token_ids, n, media, max_prefix_tokens=None):
        seen.setdefault("calls", []).append(n)
        return n

    monkeypatch.setattr(
        am._upstream_apc, "adjust_prefix_to_text_suffix_boundary", adjust
    )
    return seen


def test_interval_checkpoint_is_the_last_full_interval_before_final(
    identity_adjust,
):  # 3
    mgr = _StubMgr(checkpoint_interval_tokens=64)
    assert _coord(mgr, 128).checkpoint_lengths(list(range(128)), set()) == [64, 128]


def test_interval_checkpoint_equal_to_the_minimum_is_kept(identity_adjust):  # 4
    mgr = _StubMgr(checkpoint_interval_tokens=64, exact_cache_min_tokens=128)
    assert _coord(mgr, 130).checkpoint_lengths(list(range(130)), set()) == [128, 130]


def test_turn_checkpoint_equal_to_the_minimum_is_kept(identity_adjust):  # 5
    mgr = _StubMgr(prefill_stride=1000, exact_cache_min_tokens=100, turn_value=100)
    assert _coord(mgr, 130).checkpoint_lengths(list(range(130)), set()) == [100, 130]


def test_head_reset_to_zero_is_not_a_checkpoint(identity_adjust, monkeypatch):  # 6
    mgr = _StubMgr(head_value=50, exact_cache_min_tokens=1)
    monkeypatch.setattr(
        am._upstream_apc,
        "adjust_prefix_to_text_suffix_boundary",
        lambda ids, n, media, max_prefix_tokens=None: (
            n - 1
        ),  # the media cut moves the head
    )
    assert _coord(mgr, 100).checkpoint_lengths(list(range(100)), set()) == [100]


def test_head_equal_to_the_minimum_is_kept(identity_adjust):  # 7
    mgr = _StubMgr(head_value=50, exact_cache_min_tokens=50)
    assert _coord(mgr, 100).checkpoint_lengths(list(range(100)), set()) == [50, 100]


def test_no_divergence_cut_adds_no_checkpoint_at_token_one(identity_adjust):  # 8
    mgr = _StubMgr(exact_cache_min_tokens=1, div_value=0)
    assert _coord(mgr, 100).checkpoint_lengths(list(range(100)), set()) == [100]
