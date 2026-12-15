"""The request plan and the scoring of the quality gate (scripts/kldcap/qplan.py, qjudge.py): windows -> requests, records -> per-token scores."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from kldcap import metrics, qjudge, qplan  # noqa: E402


class FakeTok:
    """One token per character (ids = code points), so a prefix always re-tokenizes to itself."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def _rows(per_domain=7, n=2100, long=(3000,)):
    rows = [
        {
            "id": f"{d}-{i}",
            "group": d,
            "text": "".join(chr(97 + (j * 7 + i) % 26) for j in range(n)),
        }
        for i in range(per_domain)
        for d in qplan.DOMAINS
    ]
    rows += [
        {
            "id": f"long-{i}",
            "group": "long",
            "text": "".join(chr(97 + (j * j + i) % 26) for j in range(t)),
        }
        for i, t in enumerate(long)
    ]
    return rows


def test_plain_requests_prefill_a_prefix_and_force_the_true_continuation():
    rows = _rows()
    groups = qplan.build(FakeTok(), rows, "plain")
    assert len(groups) == 28
    r = groups[0].reqs[0]
    ids = qplan.canonical(FakeTok(), rows[0]["text"])
    assert r.ids == ids[: r.prompt_len] and r.forced == ids[r.prompt_len :]
    assert len(r.forced) == qplan.STEPS["plain"] + 1 and r.max_tokens == len(r.forced)
    assert r.tail == ids[r.prompt_len - qplan.TAIL : r.prompt_len] and r.record_prefill


def test_rows_sets_hold_one_window_of_every_domain_and_do_not_record_prefill():
    groups = qplan.build(FakeTok(), _rows(), "rows")
    assert len(groups) == 4 and all(g.concurrent and len(g.reqs) == 4 for g in groups)
    assert [r.wid.split("-")[0] for r in groups[0].reqs] == list(qplan.DOMAINS)
    assert not any(r.record_prefill for g in groups for r in g.reqs)


def test_spec_requests_carry_the_oracle_widths_and_apc_seeds_a_shorter_prefix():
    spec = qplan.build(FakeTok(), _rows(), "spec")[0].reqs[0]
    assert spec.spec_widths == list(qplan.SPEC_WIDTHS) and max(spec.spec_widths) <= 8
    apc = qplan.build(FakeTok(), _rows(), "apc")
    seed, main = apc[0].reqs[0], apc[1].reqs[0]
    assert (
        seed.seed
        and not main.seed
        and seed.prompt_len < main.prompt_len
        and seed.prompt_len % 64 == 0
    )
    assert main.ids[: seed.prompt_len] == seed.ids


def test_chunk_requests_name_their_chunk_and_long_windows_are_the_long_group():
    c = qplan.build(FakeTok(), _rows(), "chunk")
    assert (
        len(c) == 12
        and c[0].reqs[0].chunk == qplan.CHUNK_VARIANT
        and c[0].reqs[0].forced == []
    )
    assert [g.reqs[0].wid for g in qplan.build(FakeTok(), _rows(), "long")] == [
        "long-0"
    ]


def test_reference_shards_isolate_the_long_windows():
    groups = qplan.reference_group(FakeTok(), _rows(long=(3000, 5000)))
    shards = [qplan.shard(groups, k, 5) for k in range(5)]
    assert [g.reqs[0].wid for g in shards[3]] == ["long-0"] and [
        g.reqs[0].wid for g in shards[4]
    ] == ["long-1"]
    assert sorted(g.reqs[0].wid for s in shards for g in s) == sorted(
        g.reqs[0].wid for g in groups
    )


def test_unstable_cut_is_moved_back_to_a_token_boundary():
    class Merging(FakeTok):
        def encode(
            self, text, add_special_tokens=False
        ):  # "ab" is one token: a cut between them does not survive a round trip
            out, i = [], 0
            while i < len(text):
                out.append(1000 if text[i : i + 2] == "ab" else ord(text[i]))
                i += 2 if text[i : i + 2] == "ab" else 1
            return out

        def decode(self, ids):
            return "".join("ab" if i == 1000 else chr(i) for i in ids)

    tok = Merging()
    ids = tok.encode("a" + "ab" * 40 + "c" * 80)
    assert qplan.stable_cut(tok, ids, 30) <= 30


# ---- scoring -------------------------------------------------------------------------------------------------------------------------


def _window(rng, n, k=32, vocab=500):
    ids = np.stack([rng.permutation(vocab)[:k] for _ in range(n)]).astype(np.int32)
    lp = np.sort(np.log(rng.dirichlet(np.ones(k) * 0.3, n) * 0.95 + 1e-9), axis=1)[
        :, ::-1
    ].astype(np.float32)
    return metrics.Window(
        ids,
        lp,
        rng.normal(-2, 1, n).astype(np.float32),
        rng.integers(0, vocab, n).astype(np.int32),
    )


def _record(ref, pos, noise=0.0, rng=None):
    pos = np.asarray(pos)
    lp = ref.lp[pos] + (
        rng.normal(0, noise, ref.lp[pos].shape).astype(np.float32) if noise else 0
    )
    return dict(
        pos=pos.astype(np.int32),
        ids=ref.ids[pos],
        lp=lp,
        next_lp=ref.next_lp[pos] + (noise if noise else 0),
        tokens=ref.tokens[pos],
    )


def test_an_arm_equal_to_the_reference_scores_zero_kld_and_full_top1():
    rng = np.random.default_rng(0)
    ref = {"prose-0": _window(rng, 600), "code-0": _window(rng, 600)}
    recs = {w: _record(ref[w], np.arange(100, 500)) for w in ref}
    s = qjudge.scores(ref, recs)
    assert (
        len(s) == 800
        and s.kld.max() < 1e-9
        and s.top1.min() == 1.0
        and abs(s.reg).max() < 1e-6
    )
    assert set(np.unique(s.stratum)) == {
        qjudge.STRATA.index("prose"),
        qjudge.STRATA.index("code"),
    }


def test_a_shifted_token_is_an_error_not_a_silent_mismatch():
    rng = np.random.default_rng(1)
    ref = {"prose-0": _window(rng, 300)}
    rec = _record(ref["prose-0"], np.arange(10, 200))
    rec["tokens"] = rec["tokens"].copy()
    rec["tokens"][5] += 1
    with pytest.raises(qjudge.RecordError, match="differs from the reference"):
        qjudge.scores(ref, {"prose-0": rec})


def test_positions_outside_the_reference_are_refused():
    rng = np.random.default_rng(2)
    ref = {"prose-0": _window(rng, 100)}
    rec = _record(ref["prose-0"], np.arange(10, 90))
    rec["pos"] = rec["pos"] + 50
    with pytest.raises(qjudge.RecordError):
        qjudge.scores(ref, {"prose-0": rec})


def test_two_arms_with_different_token_sets_are_aligned_on_the_common_ones():
    rng = np.random.default_rng(3)
    ref = {"prose-0": _window(rng, 600)}
    a = qjudge.scores(ref, {"prose-0": _record(ref["prose-0"], np.arange(0, 500))})
    b = qjudge.scores(
        ref, {"prose-0": _record(ref["prose-0"], np.arange(5, 505), 0.05, rng)}
    )
    a2, b2 = qjudge.align(a, b)
    assert len(a2) == len(b2) == 495
    c = qjudge.compare_scores(a, b, boot=50)
    assert not c["identical"] and c["cand"]["kld"] > c["base"]["kld"]


def test_long_apc_cells_restore_a_prefix_past_the_shared_threshold_from_the_long_windows():
    rows = _rows(long=(20000, 30000))
    for kind in qplan.APC_LONG:
        groups = qplan.build(FakeTok(), rows, kind)
        seeds = [g.reqs[0] for g in groups if g.reqs[0].seed]
        assert len(seeds) == 2 and all(
            s.prompt_len >= qplan.MIN_RESTORED and s.prompt_len % 64 == 0 for s in seeds
        )
        assert {r.wid.split("@")[0] for g in groups for r in g.reqs} >= {
            "long-0",
            "long-1",
        }


def test_the_shared_cell_is_three_concurrent_rows_over_one_seed_with_distinct_tails():
    rows = _rows(long=(20000,))
    groups = qplan.build(FakeTok(), rows, "apcshare")
    seed, rowset = groups[0].reqs[0], groups[1]
    assert seed.seed and rowset.concurrent and len(rowset.reqs) == len(qplan.SHARE_ROWS)
    assert [r.wid for r in rowset.reqs] == ["long-0", "long-0@b", "long-0@c"]
    assert len({tuple(r.tail) for r in rowset.reqs}) == 3
    assert all(r.ids[: seed.prompt_len] == seed.ids for r in rowset.reqs)
    assert not any(r.record_prefill for r in rowset.reqs)
    ids = qplan.canonical(FakeTok(), rows[-1]["text"])
    for r in rowset.reqs:  # the forced continuation is the true one, inside the window
        assert r.forced == ids[r.prompt_len : r.prompt_len + len(r.forced)]
        assert r.max_tokens == len(r.forced) and r.prompt_len + len(r.forced) <= len(
            ids
        )
    assert qplan.ref_wid("long-0@c") == "long-0" == qplan.ref_wid("long-0")
