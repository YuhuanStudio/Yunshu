"""The request plan and the scoring of the quality gate (scripts/kldcap/qplan.py, qjudge.py): windows -> requests, records -> per-token scores."""

import dataclasses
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
    assert len(groups) == 7 and all(g.concurrent and len(g.reqs) == 4 for g in groups)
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


def test_the_long_spec_cell_passes_the_start_of_the_sparse_verify_and_takes_back_every_second_window():
    """H93 B1: the ``spec`` windows are 2,048 tokens and Qwen4's sparse verify starts at 2,052, so no scored window ever reached it."""
    from kldcap import qhooks

    groups = qplan.build(FakeTok(), _rows(), "longspec")
    assert [g.reqs[0].wid for g in groups] == ["long-0"]
    r = groups[0].reqs[0]
    assert r.spec_widths == list(qplan.SPEC_WIDTHS) and not r.record_prefill
    assert len(r.forced) == qplan.STEPS["longspec"] + 1
    real = [w for w in qplan.corpus()[0] if w["group"] == "long"]
    assert len(real) == 2 and 2 * qplan.STEPS["longspec"] >= 1500
    assert "longspec" in qplan.GROUPS["B"] and "long_spec" in qplan.PATHS
    tap = qhooks.RowTap(r.__dict__, qhooks.SCORED_DECODE["longspec"], spec=True)
    kinds = []
    while tap.i < len(tap.forced) - 9:
        draft = tap.draft()
        true = tap.forced[tap.i + 1 : tap.i + 1 + len(draft)]
        kinds.append(draft == true)
        tap.i += tap.keep or len(draft) + 1
    assert kinds[::2] == [True] * len(kinds[::2])
    assert kinds[1::2] == [False] * len(kinds[1::2]) and len(kinds) > 100


def test_chunk_requests_name_their_chunk_and_long_windows_are_the_long_group():
    c = qplan.build(FakeTok(), _rows(), "chunk")
    assert (
        len(c) == 28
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


def test_two_arms_with_different_token_sets_are_not_compared():
    rng = np.random.default_rng(3)
    ref = {"prose-0": _window(rng, 600)}
    a = qjudge.scores(ref, {"prose-0": _record(ref["prose-0"], np.arange(0, 500))})
    b = qjudge.scores(
        ref, {"prose-0": _record(ref["prose-0"], np.arange(5, 505), 0.05, rng)}
    )
    with pytest.raises(qjudge.RecordError, match="share only 495 of 500 / 500"):
        qjudge.compare_scores(a, b, boot=50)
    a2, b2 = qjudge.common(a, b)  # what two capture levels share: asked for by name
    assert len(a2) == len(b2) == 495


def test_a_number_that_is_missing_is_a_fault_and_never_left_out():
    """H124 R2: NaN on 2 % of the positions, or on the same positions of both arms, was dropped and passed."""
    rng = np.random.default_rng(4)
    ref = {"prose-0": _window(rng, 600)}
    ref["prose-0"].next_lp[-1] = np.nan  # the text ends there
    whole = _record(ref["prose-0"], np.arange(600))
    assert len(qjudge.scores(ref, {"prose-0": whole})) == 599
    for field, value in (("next_lp", np.nan), ("next_lp", np.inf), ("lp", np.nan)):
        rec = {k: v.copy() for k, v in whole.items()}
        rec[field][7] = value
        with pytest.raises(qjudge.RecordError, match="NaN or inf at 1 positions, the first 7"):  # fmt: skip
            qjudge.scores(ref, {"prose-0": rec})
    ref["prose-0"].next_lp[9] = np.nan
    with pytest.raises(qjudge.RecordError, match="the reference holds NaN"):
        qjudge.scores(ref, {"prose-0": whole})
    empty = {k: v[:0] for k, v in whole.items()}
    with pytest.raises(qjudge.RecordError, match="empty"):
        qjudge.scores(ref, {"prose-0": empty})


def test_identical_means_every_recorded_field():
    """H124 R3: another order of tied tokens and another probability of the true token were called bit-identical."""
    rng = np.random.default_rng(5)
    ref = {"prose-0": _window(rng, 600)}
    base = _record(ref["prose-0"], np.arange(500), 0.05, rng)
    a = qjudge.scores(ref, {"prose-0": base})
    assert a.identical(qjudge.scores(ref, {"prose-0": {k: v.copy() for k, v in base.items()}}))  # fmt: skip
    for field in ("ids", "lp", "next_lp"):
        rec = {k: v.copy() for k, v in base.items()}
        if field == "ids":  # two of the least likely tokens change places
            rec["ids"][3, [-1, -2]] = rec["ids"][3, [-2, -1]]
        else:
            rec[field][3] = np.nextafter(rec[field][3], np.float32(0))
        assert not a.identical(qjudge.scores(ref, {"prose-0": rec})), field
    # a field no score sees: KLD, regret and top-1 agree and the records do not
    assert a.mark is not None
    other = dataclasses.replace(a, mark=a.mark.copy())
    assert a.identical(other)
    other.mark[7] ^= np.uint64(1)
    assert not a.identical(other)


def test_a_record_that_is_cut_short_in_both_arms_is_found(tmp_path):
    rng = np.random.default_rng(6)
    n = 1200
    ref = {w: _window(rng, n) for w in ("prose-0", "code-0")}
    steps = qplan.STEPS["plain"]
    spans = {"prefill": (0, n - 1 - steps), "decode": (n - 1 - steps, n - 1), "chunk": (0, n)}  # fmt: skip

    def write(path, low, high, only=None):
        d = tmp_path / "A" / "id" / path
        d.mkdir(parents=True, exist_ok=True)
        for w in ref:
            if only in (None, w):
                np.savez(d / f"{w}.npz", **_record(ref[w], np.arange(low, high)))

    for path, span in spans.items():
        write(path, *span)
    qjudge.check_whole(ref, tmp_path, tuple(spans))
    for path, span, why in (
        ("chunk", (0, 1000), "ends at 999"),
        ("prefill", (0, 1000), "not where the reply begins"),
        ("prefill", (64, n - 1 - steps), "starts at 64"),
        ("decode", (n - 1 - steps, n - 40), "of 1198"),
        ("decode", (n - 60, n - 1), "holds 59 steps"),
    ):
        write(path, *span, only="code-0")
        with pytest.raises(qjudge.RecordError, match=why):
            qjudge.check_whole(ref, tmp_path, (path,))
        write(path, *spans[path])
    at = np.delete(np.arange(n), 5)
    np.savez(tmp_path / "A" / "id" / "chunk" / "code-0.npz", **_record(ref["code-0"], at))  # fmt: skip
    with pytest.raises(qjudge.RecordError, match="gaps"):
        qjudge.check_whole(ref, tmp_path, tuple(spans))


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
