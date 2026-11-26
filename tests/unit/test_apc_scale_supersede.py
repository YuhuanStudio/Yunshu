"""_supersede must not re-hash the prefix of every retained anchor (O(anchors x tokens) per store)."""

import numpy as np

from yunshu_engine import apc_manager as am


def _manager():
    return am.YunshuAPCManager(
        num_blocks=8,
        block_size=16,
        overrides={"memory_max_gb": 1},
        head_marker=(900, 901),
    )


def _hashed_tokens(monkeypatch, anchors: int, n: int, *, with_sig: bool = True) -> int:
    m = _manager()
    rng = np.random.default_rng(0)
    for _ in range(anchors):
        seq = [int(x) for x in rng.integers(1, 50000, n)]
        key = am._sequence_hash(tuple(seq), 0, m.block_size)
        m._anchors[key] = n
        if with_sig:
            m._anchor_sig[key] = (seq[n - 1], seq[n // 2])
    new = [int(x) for x in rng.integers(1, 50000, 2 * n)]
    real = am._sequence_hash
    total = [0]

    def counting(ids, extra, bs):
        total[0] += len(ids)
        return real(ids, extra, bs)

    monkeypatch.setattr(am, "_sequence_hash", counting)
    m._supersede(new, 0, m._generation)
    return total[0]


def test_unrelated_anchors_are_not_hashed_and_cost_does_not_grow(monkeypatch):
    work = [_hashed_tokens(monkeypatch, a, 2000) for a in (16, 64, 256)]
    assert work == [0, 0, 0]


def test_related_anchor_still_chains_among_unrelated_ones(monkeypatch):
    m = _manager()
    rng = np.random.default_rng(1)
    new = [int(x) for x in rng.integers(1, 50000, 4000)]
    n = 1500
    key = am._sequence_hash(tuple(new[:n]), 0, m.block_size)
    m._anchors[key] = n
    for _ in range(50):
        seq = [int(x) for x in rng.integers(1, 50000, n)]
        m._anchors[am._sequence_hash(tuple(seq), 0, m.block_size)] = n
    # an anchor recorded before signatures existed is still recognised by hashing
    m._supersede(new, 0, m._generation)
    assert key in m._anchors
    assert m._anchor_sig[key] == (new[n - 1], new[n // 2])


def test_4096_unrelated_anchors_cost_no_prefix_hashing(monkeypatch):
    assert _hashed_tokens(monkeypatch, am._BORN_KEEP, 300) == 0


def test_anchor_with_equal_signature_but_a_different_body_is_rejected_by_the_hash(
    monkeypatch,
):
    m = _manager()
    rng = np.random.default_rng(7)
    new = [int(x) for x in rng.integers(1, 50000, 3000)]
    n = 1000
    genuine = am._sequence_hash(tuple(new[:n]), 0, m.block_size)
    forged_body = list(new[:n])
    forged_body[5] += 1  # same first / middle / last tokens, different body
    forged = am._sequence_hash(tuple(forged_body), 0, m.block_size)
    m._anchors[genuine] = m._anchors[forged] = n
    m._anchor_sig[genuine] = m._anchor_sig[forged] = (new[n - 1], new[n // 2])
    seen = {}
    real = am.thin_chain
    monkeypatch.setattr(
        am, "thin_chain", lambda chain, total: seen.update(chain) or real(chain, total)
    )
    m._supersede(new, 0, m._generation)
    assert genuine in seen and forged not in seen


def test_dropped_anchors_drop_their_signature():
    m = _manager()
    m._anchors[1] = 10
    m._anchor_sig[1] = (1, 2)
    m._drop_anchor_keys([1])
    assert 1 not in m._anchors and 1 not in m._anchor_sig


def test_request_state_memo_is_invalidated_after_the_dict_changed(monkeypatch):
    c = object.__new__(am._Coordinator)
    c.manager = _manager()
    ids = tuple(range(50))
    c._current_ids = ids
    assert c._request_state(ids) == (False, None)
    seen = []
    real = c._bump_req_gen

    def bump():
        seen.append(
            (
                dict(c.__dict__.get("_requests", {})),
                dict(c.__dict__.get("_store_off", {})),
            )
        )
        real()

    monkeypatch.setattr(c, "_bump_req_gen", bump)
    policy = {"points": [], "writes": []}
    c.set_request(ids, policy)
    assert seen[-1][0], "bumped before the request was registered"
    assert c._request_state(ids)[1] is policy
    c.set_store_off(ids)
    assert seen[-1][1], "bumped before the opt-out was registered"
    assert c._request_state(ids)[0] is True
    c.release_store_off(ids)
    assert not seen[-1][1] and c._request_state(ids)[0] is False
    c.release_request(ids, policy)
    assert not seen[-1][0] and c._request_state(ids)[1] is None
