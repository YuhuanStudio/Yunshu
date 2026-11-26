"""DFlash partial accept: a rejected draft leaves the row as decoding only the accepted tokens would.

The round is real: packed verify, the accept walk (host or GPU-walked), ``tree_commit`` and the
drafter ring append all run. Only the proposal tree is scripted, so the accepted length is chosen.
The reference is plain width-1 decode of the accepted tokens on a copy of the pre-round cache.
"""

import copy

import pytest

from tests.support.driver_layers import layer_for

mx = pytest.importorskip("mlx.core")

VOCAB = 512  # tiny Qwen3.5 config


@pytest.fixture(scope="module", autouse=True)
def restore_probe_lane_mode():
    # The probe enables a process-global kernel route for the tiny model.
    from yunshu_engine.blocks import kv as ragged_kv

    previous = ragged_kv._STATE["dense_lane"]
    yield
    ragged_kv.set_dense_lane(previous)


@pytest.fixture(scope="module")
def lm():
    from scripts.research.phaseb_verify import tiny

    from yunshu_engine.kernels.ragged_attention import tile_ready

    if not mx.metal.is_available() or not tile_ready():
        pytest.skip("needs lane-capable Metal")
    return tiny()[0]


def _verifier():
    from mlx_vlm.models.qwen3_5 import language as q35

    from yunshu_engine.arch.qwen35.dflash_fast import Verifier

    return Verifier(q35._EXACT_SPECULATIVE_VERIFIER)


def _eq(x, y):
    if isinstance(x, mx.array) or isinstance(y, mx.array):
        return (
            isinstance(x, mx.array)
            and isinstance(y, mx.array)
            and x.shape == y.shape
            and bool(mx.array_equal(x, y).item())
        )
    return x == y


def _state(cache):
    """Live cache state: KV sliced to its offset, GDN states, offsets; no stale buffer rows."""
    out = []
    for c in cache:
        assert getattr(c, "_omlx_gdn_pending", None) is None
        arrays = [mx.array(a) for a in c.state if a is not None]
        out.append((arrays, getattr(c, "offset", None), getattr(c, "lengths", None)))
    return out


def _same_state(got, want):
    assert len(got) == len(want)
    for (ga, goff, glen), (wa, woff, wlen) in zip(got, want, strict=True):
        assert len(ga) == len(wa)
        assert all(_eq(x, y) for x, y in zip(ga, wa, strict=True))
        assert _eq(goff, woff) and _eq(glen, wlen)


def _forward(lm, cache, token, capture_ids, rope, verifier):
    from yunshu_engine.arch.qwen35 import tree_verify as tv
    from yunshu_engine.arch.qwen35.packed_verify import Window, forward

    return forward(
        lm,
        [Window(mx.array([[token]]), tv.TreeShape([-1]), cache, rope)],
        capture_ids,
        verifier=verifier,
    )[0]


def _greedy(lm, cache, pending, n, rope, verifier):
    """The next n greedy tokens after ``pending``, decoded serially on a copy of ``cache``."""
    from yunshu_engine.arch.qwen35 import tree_verify as tv
    from yunshu_engine.arch.qwen35.forward import logits
    from yunshu_engine.constrained_spec import normalize_rows

    c = copy.deepcopy(cache)
    out, tok = [], pending
    for _ in range(n):
        res = _forward(lm, c, tok, (), rope, verifier)
        # the driver's greedy target: argmax of the bf16 log-softmax, not of the raw logits
        tok = mx.argmax(normalize_rows(logits(lm, res.hidden[0])[None]), axis=-1).item()
        tv.tree_commit(lm, c, res, [0])
        out.append(tok)
    return out


def _feed(lm, cache, tokens, capture_ids, rope, verifier):
    """Decode ``tokens`` one at a time into ``cache``; the captured rows, [1, len, D]."""
    from yunshu_engine.arch.qwen35 import tree_verify as tv

    caps = []
    for tok in tokens:
        res = _forward(lm, cache, tok, capture_ids, rope, verifier)
        caps.append(mx.concatenate(res.captured, axis=-1))
        tv.tree_commit(lm, cache, res, [0])
    return mx.concatenate(caps, axis=1)


def _chain_tree(g, m, n):
    """A tree of n nodes whose accepted path is root, then m nodes with the greedy tokens g[0..m-1].

    A wrong sibling of g[0] comes first (when 1 <= m < n), so the accepted path is not rows
    1..m and ``tree_commit`` must compact. Every other node is a wrong child, so the walk stops
    at depth m."""
    toks, parents = [], [-1]

    def add(tok, parent):
        toks.append(tok)
        parents.append(parent)
        return len(parents) - 1

    last = 0
    if 1 <= m < n:
        add((g[0] + 1) % VOCAB, 0)
    for i in range(m):
        last = add(g[i], last)
    while len(toks) < n:
        add((g[m] + 1) % VOCAB, last)
    return toks, parents


def _depth(parents):
    depth = [0] * len(parents)
    for i in range(1, len(parents)):
        depth[i] = depth[parents[i]] + 1
    return max(depth)


def _ring_snapshot(ring):
    return dict(
        cap=ring.cap,
        keep=ring.keep,
        empty=ring.empty,
        pos=mx.array(ring.pos),
        slot=mx.array(ring.slot_pos),
        keys=[mx.array(k) for k in ring.keys],
        values=[mx.array(v) for v in ring.values],
    )


def _ring_from(snap, drafter, hidden, count):
    """A ring holding ``snap`` then appended with ``hidden``'s first ``count`` rows."""
    from yunshu_engine.arch.qwen35.dflash_ring import Ring

    ring = Ring(drafter, snap["cap"], snap["keep"])
    ring.keys = [mx.array(k) for k in snap["keys"]]
    ring.values = [mx.array(v) for v in snap["values"]]
    ring.slot_pos = mx.array(snap["slot"])
    ring.pos = mx.array(snap["pos"])
    ring.empty = snap["empty"]
    ring.append(drafter, hidden, mx.array([count], dtype=mx.int32))
    return ring


def _check_ring(actual, expected, pos_before, committed):
    """The drafter context holds exactly the committed positions, bit-equal to the reference."""
    pos = int(actual.pos.item())
    assert pos == pos_before + committed
    assert pos == int(expected.pos.item())
    sa, se = actual.slot_pos.tolist(), expected.slot_pos.tolist()
    fresh = sorted(p for p in sa if p >= pos_before)
    assert fresh == list(range(pos_before, pos_before + committed))
    lo = pos - actual.keep
    valid_a = {s for s, p in enumerate(sa) if p >= 0 and p >= lo}
    valid_e = {s for s, p in enumerate(se) if p >= 0 and p >= lo}
    assert valid_a == valid_e
    assert all(sa[s] == se[s] for s in valid_e)
    idx = mx.array(sorted(valid_e), dtype=mx.int32)
    for ka, ke in zip(actual.keys, expected.keys, strict=True):
        assert _eq(ka[:, :, idx, :], ke[:, :, idx, :])
    for va, ve in zip(actual.values, expected.values, strict=True):
        assert _eq(va[:, :, idx, :], ve[:, :, idx, :])


def _run_round(lm, monkeypatch, prompts, accepts, *, tokens=40):
    """Run to a decode round, script one round to accept accepts[k] drafts per row, check every row.

    Returns each row's post-round snapshot (keyed by handle) for cross-scenario comparison."""
    from tests.support.round_driver_dflash_support import _draft, _run
    from yunshu_engine.arch.qwen35 import dflash as rd
    from yunshu_engine.arch.qwen35 import mtp_lane
    from yunshu_engine.arch.qwen35 import tree_verify as tv
    from yunshu_engine.arch.qwen35.dflash_plan import FastShape
    from yunshu_engine.round_driver.driver import Request, RoundDriver
    from yunshu_engine.spec_schedule import NodeBudget

    # The copy drafter would propose its own windows; this test scripts the proposals.
    monkeypatch.setattr(mtp_lane, "copy_rows_for_model", lambda lm, rows=None: 0)
    # A lone row's budget may choose 0 nodes; pin it so the round always drafts.
    monkeypatch.setattr(NodeBudget, "choose", lambda self, room: min(15, room))
    mx.random.seed(11)
    driver = RoundDriver(lm, layer=layer_for(lm), dflash_drafter=_draft(lm), chunk=16)
    for i, p in enumerate(prompts):
        driver.add(Request(p, tokens, handle=i, draft=True))
    out = [[] for _ in prompts]

    def step():
        events = driver.step()
        for e in events:
            out[e.handle].append(e.token)
        return events

    for _ in range(50):
        if len(driver.batch.rows) == len(prompts) and all(
            r.pending is not None for r in driver.batch.rows
        ):
            break
        step()
    else:
        raise AssertionError("prefill did not finish")

    verifier = _verifier()
    capture = list(driver.dflash.capture_ids)
    draft = driver.dflash.draft
    rows = list(driver.batch.rows)
    pre = []
    for r in rows:
        rope = getattr(r.req, "rope_delta", 0)
        pre.append(
            dict(
                cache=copy.deepcopy(r.cache),
                ring=_ring_snapshot(driver.dflash.rings[id(r)]),
                pending=r.pending,
                n=r.n,
                generated=r.generated,
                rope=rope,
                g=_greedy(lm, r.cache, r.pending, 16, rope, verifier),
            )
        )

    calls, commits = [], []
    real_plan, real_commit = rd.plan_window_tree, tv.tree_commit

    def plan(lat, nodes, max_depth=15):
        k = len(calls)
        calls.append(nodes)
        m = min(accepts[k], nodes)
        pre[k]["m"], pre[k]["nodes"] = m, nodes
        toks, parents = _chain_tree(pre[k]["g"], m, nodes)
        shape = FastShape(mx.array(parents, dtype=mx.int32), _depth(parents))
        return mx.array(toks, dtype=mx.int32), parents, None, shape

    def commit(lm_, cache, res, path, *, prepared=None):
        commits.append((id(cache), list(path), prepared is not None))
        return real_commit(lm_, cache, res, path, prepared=prepared)

    acc0, drafted0 = driver.accepted, driver.drafted
    monkeypatch.setattr(rd, "plan_window_tree", plan)
    monkeypatch.setattr(tv, "tree_commit", commit)
    events = step()
    monkeypatch.setattr(rd, "plan_window_tree", real_plan)
    monkeypatch.setattr(tv, "tree_commit", real_commit)

    assert len(calls) == len(rows), "every row must draft in the scripted round"
    assert driver.accepted - acc0 == sum(p["m"] for p in pre)
    assert driver.drafted - drafted0 == sum(p["nodes"] for p in pre)
    post = {}
    for k, r in enumerate(rows):
        p = pre[k]
        m, n, handle = p["m"], p["nodes"], r.req.handle
        emitted = [e.token for e in events if e.handle == handle]
        # (d) zero accept emits the plain next token; any accept emits the greedy run
        assert emitted == p["g"][: m + 1]
        path = [c for c in commits if c[0] == id(r.cache)]
        assert len(path) == 1, "one tree_commit per row"
        _, kept, prepared = path[0]
        assert len(kept) == m + 1
        if 1 <= m < n:
            assert kept != list(range(m + 1)), "the accepted path must not be a prefix"
        # the lone row takes the GPU-walked prepared commit; packed rows take the host commit
        assert prepared == (len(rows) == 1)
        assert r.n - p["n"] == m + 1 and r.generated - p["generated"] == m + 1
        # (a) target caches equal decoding only the accepted tokens one at a time
        ref_cache = copy.deepcopy(p["cache"])
        ref_hidden = _feed(
            lm, ref_cache, [p["pending"], *p["g"][:m]], capture, p["rope"], verifier
        )
        _same_state(_state(r.cache), _state(ref_cache))
        # (b) drafter context holds only the committed positions
        expected = _ring_from(p["ring"], draft, ref_hidden, m + 1)
        _check_ring(
            driver.dflash.rings[id(r)], expected, int(p["ring"]["pos"].item()), m + 1
        )
        post[handle] = dict(
            state=_state(r.cache),
            ring=_ring_snapshot(driver.dflash.rings[id(r)]),
            tokens=emitted,
        )
    # the rest of the generation continues from the committed state: plain decode
    while driver.busy():
        step()
    # logprobs=False on both sides: with logprobs the sampler casts logits to float32, which flips bf16 near-ties
    want = _run(lm, prompts, draft=False, tokens=tokens, logprobs=False)[0]
    assert out == [[t for t, _ in row] for row in want]
    return post


@pytest.mark.parametrize("accept", [0, 1, 4, 8, 15])
def test_lone_row_partial_accept_equals_sequential_decode(lm, monkeypatch, accept):
    _run_round(lm, monkeypatch, [list(range(4, 25))], [accept])


@pytest.mark.parametrize("neighbour", [0, 4, 15])
def test_packed_neighbour_row_is_bit_unchanged_by_rejection(lm, monkeypatch, neighbour):
    """Row 1 accepts ``neighbour`` drafts; row 0 accepts 0, 4 or all 15. Row 1's state after the
    round must not depend on row 0's rejection."""
    prompts = [list(range(4, 25)), list(range(10, 47))]
    posts = [_run_round(lm, monkeypatch, prompts, [a, neighbour]) for a in (0, 4, 15)]
    for post in posts[1:]:
        _same_state(post[1]["state"], posts[0][1]["state"])
        assert post[1]["tokens"] == posts[0][1]["tokens"]
        assert all(
            _eq(x, y)
            for x, y in zip(
                post[1]["ring"]["keys"], posts[0][1]["ring"]["keys"], strict=True
            )
        )
        assert _eq(post[1]["ring"]["slot"], posts[0][1]["ring"]["slot"])
