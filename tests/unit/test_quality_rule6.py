"""The seven conditions of section 6 of the rule-6 draft, on invented numbers (SPEC-150 item 4).

Written before the code, and red until ``scripts/kldcap/qrule6.py`` exists: every test builds records
whose statistics are known exactly, checks the hand-worked figure against a plain Python computation of
the same records (``math`` and ``statistics``, no numpy and no kldcap), and only then asks the rule for
its own numbers and its verdict. The three-way agreement is the point: a statistic that only the rule
itself produced would not be a check.

The records are invented, not captured. Section 6 asks for new captures (another commit as base, every
arm captured for this), and until those exist a condition can only be stated on numbers whose statistics
are exact. The invented model, so that any figure below can be done by hand:

    e_i      one fixed pattern per path, mean 0 and sample sd 1 (ddof=1); a kind's own mean is small
    r_i      = m + s * e_i                the log ratio of text i; m and s are exactly what is planted
    b_i      = b * (1 + 0.3 * e_i)        the base's KLD; its mean is exactly b
    a_i      = (b_i + N) * exp(r_i) - N   the candidate's KLD, so log((a_i+N)/(b_i+N)) = r_i exactly
    top1_arm = 0.95 - u_i, u_i = um + us * e_i     the loss of agreement of text i
    N        = 0.0002 nats, block_se = 0.0025 nats a text, T = 2.05 (28 texts) and 2.02 (42 texts)
    blocks   the blocks a text carries, its token count over qstats.BLOCK: 8 on decode, 63 on long, so
             every invented text holds a spread of its own and section 4's clause 4 can be taken

A part's error is the error of its texts joined the way rule 5 joins it (``qlong._joined``):
``se = sqrt(sum of the squared errors) / n = block_se / sqrt(number of texts in the part)``.

Two of them moved on the lead's answers of 12-28 15:50 (rsi/SPEC-150.md): 6.2 (pairs of neutral arms
among themselves) is a report and not a condition, 6.1 is about the direction the gate judges -- a
candidate against the base -- and its "beyond its cap" means beyond it *and* over that kind's own limit.
Section 4's clause 4 is taken only where the text holds two or more blocks; each of the three has its
own test below.
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

N_NATS = 0.0002  # section 2 of the draft
BLOCK_SE = 0.0025  # nats, one text
BLOCK_POS = 256  # qstats.BLOCK, the positions of one bootstrap block a text's spread is counted in
T28, T42 = 2.05, 2.02  # section 4, the one-sided upper bound of a path
T_CRIT = 3.5  # section 4, the t of a FAIL
BASE28, BASE42 = (
    0.005,
    0.003,
)  # the base's mean KLD on the two corpora (section 7's own figures)
CAP28, CAP42 = (
    0.50,
    0.10,
)  # section 5, the KLD cap of a kind on a decode path and a long path
TCAP28, TCAP42 = 0.04, 0.01  # section 5, the top-1 cap of a kind: 4.0 and 1.0 points
TOP1_FAIL = 0.003  # section 4, 0.3 points
TOP1_LIMIT28, TOP1_LIMIT42 = 5.4, 3.5  # section 5, the t of a kind beyond its cap
PASS28, PASS42 = 0.25, 0.10  # section 4, the upper bound that still PASSes
ROWS = 1.6  # section 3, the factor on the error of concurrent rows
TOP1_BASE = 0.95

# The four kinds of seven texts of scripts/data/quality_corpus.jsonl, as invented per-text deviations.
KIND28 = {
    "code": [1.6, -1.2, 0.7, -0.4, 1.1, -1.5, 0.3],
    "math": [-0.9, 1.4, -1.6, 0.5, -0.2, 1.2, -0.8],
    "zh": [0.4, -1.1, 1.5, -0.7, 0.9, -1.4, 0.6],
    "prose": [-1.3, 0.8, -0.5, 1.6, -1.0, 0.2, 1.0],
}
# The five kinds of eight texts and the two windows of scripts/data/quality_long.jsonl (42 texts).
KIND42 = {
    "code": [1.5, -1.1, 0.6, -0.8, 1.3, -0.5, 0.9, -1.4],
    "agent": [-0.7, 1.2, -1.3, 0.4, 1.0, -1.6, 0.8, 0.2],
    "zh": [0.5, -1.4, 1.1, -0.6, 0.3, 1.5, -0.9, -0.3],
    "prose": [-1.0, 0.7, -0.4, 1.6, -1.2, 0.5, 1.1, -0.8],
    "tables": [1.2, -0.9, 0.8, -1.5, 0.4, 1.0, -0.6, -0.2],
    "window": [0.3, -0.5],
}
TOKENS = {
    "decode": 2000,
    "rows": 2000,
    "long": 16000,
}  # invented scored positions a text

# The five neutral arms of section 6.1: (mean r, sd r, mean loss of agreement, sd of it), the same on
# every path. Chosen so that no arm reaches the size clause of a FAIL against another (loss * (b + N) < N
# on both corpora) while every arm stays inside the PASS bound of both.
NEUTRAL = {
    "n-qsa-dense": (0.004, 0.10, 0.0005, 0.0030),
    "n-chunk1536": (0.012, 0.18, 0.0010, 0.0040),
    "n-hc-stock": (0.020, 0.12, 0.0015, 0.0025),
    "n-gdn-chunked": (0.028, 0.20, 0.0020, 0.0050),
    "n-chunk768": (0.036, 0.14, 0.0008, 0.0035),
}
# The planted losses, from section 7 of the draft (decode vs 48ddd373d) and from the 12-26 measurement
# of docs/guides/VERIFICATION.md (the long paths).
LOSS28 = {
    "c-int8": (math.log(1.47), 0.26453),
    "c-proj5": (math.log(1.46), 0.27816),
    "c-proj6": (math.log(1.34), 0.26704),
}
LOSS42 = {
    "c-int8": (math.log(1.42), 0.26),
    "c-proj5": (math.log(1.35), 0.13103),
    "c-proj6": (math.log(1.14), 0.07076),
}
# n-ulp1 with the figures the 12-26 measurement found: 3.8 % worse, t 3.2, and the two windows FAIL it.
ULP1_MEAN = math.log(1.038)
ULP1_SD = ULP1_MEAN * math.sqrt(42) / 3.2  # so that t is exactly 3.2 on the long corpus


def _rule6():
    """The rule under test, imported here so that each of the seven tests is red on its own."""
    from kldcap import qrule6

    return qrule6


# ---------------------------------------------------------------- the invented records


def _unit(raw):
    """The shared pattern of one corpus: mean 0, sample sd 1, and each kind's own mean."""
    flat = [v for group in raw.values() for v in group]
    mu, sd = statistics.fmean(flat), statistics.stdev(flat)
    e = [(v - mu) / sd for v in flat]
    kinds, i = {}, 0
    for kind, group in raw.items():
        kinds[kind] = statistics.fmean(e[i : i + len(group)])
        i += len(group)
    return e, kinds


E28, KIND_MEAN28 = _unit(KIND28)
E42, KIND_MEAN42 = _unit(KIND42)
assert abs(statistics.fmean(E28)) < 1e-12 and statistics.stdev(E28) == 1.0
assert abs(statistics.fmean(E42)) < 1e-12 and statistics.stdev(E42) == 1.0


def _stats(rs):
    """The independent computation every figure below is checked against: plain Python, no numpy."""
    n = len(rs)
    mean = statistics.fmean(rs)
    sd = statistics.stdev(rs)
    se = sd / math.sqrt(n)
    if mean == 0.0 and sd == 0.0:
        t = 0.0
    elif se == 0.0:
        t = math.copysign(math.inf, mean)
    else:
        t = mean / se
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "t": t,
        "loss": math.exp(mean) - 1,
    }


def _part_stats(rs, n_texts=None):
    """A kind or a band: the joined error of its texts, as rule 5 joins it."""
    k = len(rs) if n_texts is None else n_texts
    mean = statistics.fmean(rs)
    se = BLOCK_SE / math.sqrt(k)
    return {"n": k, "kld": mean, "kld_t": mean / se, "loss": math.exp(mean) - 1}


def _blocks(n_tokens):
    """How many of rule 5's blocks a text of ``n_tokens`` carries: 2000 positions at 256 is 8, 16000 is
    63. The invented texts carry the blocks their own token count implies, so every text of every
    invented arm holds a spread of its own and section 4's clause 4 can be taken on them (lead 12-28)."""
    return -(-n_tokens // BLOCK_POS)


def _build(path, raw, e, base, *, r, um=0.0, us=0.0, parts=None):
    """One invented arm: the per-text records, the path scalars, and the parts it is judged in."""
    texts = {}
    kinds = [k for k, group in raw.items() for _ in group]
    for i, ei in enumerate(e):
        ri = r(i, ei)
        kind = kinds[i]
        b = base * (1 + 0.3 * ei)
        texts[f"t{i:02d}"] = {
            "kind": kind,
            "base": b,
            "arm": (b + N_NATS) * math.exp(ri) - N_NATS,
            "top1_base": TOP1_BASE,
            "top1_arm": TOP1_BASE - (um + us * ei),
            "block_se": BLOCK_SE,
            "blocks": _blocks(TOKENS["long" if raw is KIND42 else "decode"]),
            "tokens": TOKENS["long" if raw is KIND42 else "decode"],
        }
    bs = [t["base"] for t in texts.values()]
    as_ = [t["arm"] for t in texts.values()]
    us_ = [TOP1_BASE - t["top1_arm"] for t in texts.values()]
    return {
        "path": path,
        "identical": False,
        "tmax": max(abs(r(i, ei)) for i, ei in enumerate(e)) / BLOCK_SE,
        "tokens": sum(t["tokens"] for t in texts.values()),
        "moved": 0,
        "base": {"kld": statistics.fmean(bs), "top1": TOP1_BASE},
        "cand": {
            "kld": statistics.fmean(as_),
            "top1": statistics.fmean([TOP1_BASE - u for u in us_]),
        },
        "texts": texts,
        "parts": parts or {},
    }


def _kind_parts(raw, e, rs):
    """The kind parts of a record whose per-text ratios are rs."""
    parts, i = {}, 0
    for kind, group in raw.items():
        parts[kind] = dict(
            _part_stats(rs[i : i + len(group)]), of="kind", top1=0.0, top1_t=0.0
        )
        i += len(group)
    return parts


def _whole(path, m, s, *, um=0.0, us=0.0, scale=1.0):
    """An arm planted whole: every text at m + s * e_i."""
    raw, e, base = (
        (KIND28, E28, BASE28) if path in ("decode", "rows") else (KIND42, E42, BASE42)
    )
    rs = [m + s * ei for ei in e]
    rec = _build(path, raw, e, base, r=lambda i, ei: m + s * ei, um=um, us=us)
    rec["_rs"] = rs
    rec["_scale"] = scale
    rec["_parts"] = _kind_parts(raw, e, rs)
    rec["parts"] = rec["_parts"]
    return rec


def _kind_planted(path, m, kind, *, um=0.0, us=0.0):
    """An arm planted in one kind only, constant inside it (section 6.4 and 6.6's kind forms)."""
    raw, e, base = (
        (KIND28, E28, BASE28) if path in ("decode", "rows") else (KIND42, E42, BASE42)
    )
    rs = [m if k == kind else 0.0 for k in (kk for kk, g in raw.items() for _ in g)]
    rec = _build(path, raw, e, base, r=lambda i, ei: rs[i], um=um, us=us)
    rec["_rs"] = rs
    rec["_scale"] = 1.0
    rec["parts"] = _kind_parts(raw, e, rs)
    return rec


def _band_planted(path, m, phi, band, *, um=0.0, us=0.0):
    """An arm confined to one position band: phi of every text's positions carry the whole loss."""
    raw, e, base = (
        (KIND28, E28, BASE28) if path in ("decode", "rows") else (KIND42, E42, BASE42)
    )
    rs = [phi * m * (1 + 0.5 * ei) for ei in e]
    rec = _build(path, raw, e, base, r=lambda i, ei: rs[i], um=um, us=us)
    rec["_rs"] = rs
    rec["_scale"] = 1.0
    rec["parts"] = _kind_parts(raw, e, rs)
    rec["parts"][band] = dict(
        _part_stats([m] * len(e)), of="band", top1=0.0, top1_t=0.0
    )
    return rec


def _exchange(rec):
    """Base and candidate turned round.

    The log ratios turn exactly (mean, se and t keep their size and change sign), but a loss is not a
    log ratio: exp(-kld) - 1 = 1 / (1 + loss) - 1. That asymmetry is what section 6.7 asks about.
    """
    out = dict(rec)
    out["texts"] = {
        name: {
            **t,
            "base": t["arm"],
            "arm": t["base"],
            "top1_base": t["top1_arm"],
            "top1_arm": t["top1_base"],
        }
        for name, t in rec["texts"].items()
    }
    out["base"] = {
        "kld": statistics.fmean([t["arm"] for t in rec["texts"].values()]),
        "top1": TOP1_BASE,
    }
    out["cand"] = {
        "kld": statistics.fmean([t["base"] for t in rec["texts"].values()]),
        "top1": TOP1_BASE,
    }
    out["parts"] = {
        name: {
            **p,
            "kld": -p["kld"],
            "kld_t": -p["kld_t"],
            "loss": math.exp(-p["kld"]) - 1,
        }
        for name, p in rec["parts"].items()
    }
    out["_rs"] = [-x for x in rec["_rs"]]
    return out


# ---------------------------------------------------------------- condition 1


def test_condition_one_no_neutral_arm_fails_against_the_base():
    """Section 6.1 as restated by the lead on 12-28 15:50 (SPEC-150 answer 2): no neutral arm FAILs as
    **candidate against the base** on any path, and no kind of it is beyond its cap -- where "beyond its
    cap" means beyond it **and over that kind's own limit**, which is what makes it a FAIL rather than
    the INCONCLUSIVE of section 5. The other direction (a neutral arm turned into the base) is not part of
    the condition and is checked beside it, since condition 7 asks what the exchange does.

    Worked out by hand for the largest arm, n-chunk768 on decode (b = 0.005, N = 0.0002): mean r =
    0.036, sd 0.14, se 0.14/sqrt(28) = 0.026458, t = 1.3606, loss exp(0.036) - 1 = 3.67 %, the size
    clause 0.0367 * 0.0052 = 0.000191 < N so a FAIL cannot come from the size clause at all, the upper
    bound exp(0.036 + 2.05 * 0.026458) - 1 = 9.44 % inside the 25 % of a decode path, and the largest
    kind exp(0.036 + 0.067 * 0.14) - 1 = 4.65 % inside the 50 % cap. On the long corpus the same arm
    has se 0.14/sqrt(42) = 0.021602, t 1.6665, upper 8.29 % inside the 10 % of a long path. On `rows`
    the error carries the factor 1.6 of section 3, so the same arm has t 1.36068 / 1.6 = 0.85042 and
    n-qsa-dense has 0.21166 / 1.6 = 0.13229.
    """
    mod = _rule6()
    for name, (m, s, um, us) in NEUTRAL.items():
        for path in ("decode", "rows"):
            rec = _whole(path, m, s, um=um, us=us)
            hand = _stats(rec["_rs"])
            assert hand["mean"] == pytest_approx(m)
            assert hand["se"] == pytest_approx(s / math.sqrt(28))
            if (
                name == "n-chunk768"
            ):  # the largest arm: its own figure, worked out in the docstring
                assert hand["t"] == pytest_approx(1.36068, 1e-5)
            assert hand["loss"] == pytest_approx(math.exp(m) - 1)
            assert hand["loss"] * (BASE28 + N_NATS) < N_NATS, (
                name
            )  # the size clause cannot fire
            got = mod.measure(rec, path)
            factor = (
                ROWS if path == "rows" else 1.0
            )  # section 3: the factor stays on the error
            assert got["kld"]["t"] == pytest_approx(hand["t"] / factor), (
                name,
                path,
                got["kld"]["t"],
            )
            assert got["kld"]["loss"] == pytest_approx(hand["loss"])
            assert mod.judge(rec, path).verdict == "PASS", (name, path)
            for part, cap in got["kinds"].items():
                # the lead's "beyond its cap": beyond it AND over its limit, which is the FAIL of
                # section 5; and on these invented numbers none is beyond the cap at all
                assert not cap["over"], (name, path, part)
                assert cap["loss"] < cap["cap"], (name, path, part, cap["loss"])
            turned = _exchange(
                rec
            )  # reported, not the condition (lead 12-28; condition 7)
            assert mod.judge(turned, path).verdict == "PASS", (name, path, "as base")
        for path in ("long_prefill", "apc_long_prefill"):
            rec = _whole(path, m, s, um=um, us=us)
            hand = _stats(rec["_rs"])
            assert hand["se"] == pytest_approx(s / math.sqrt(42))
            assert hand["loss"] * (BASE42 + N_NATS) < N_NATS, name
            got = mod.measure(rec, path)
            assert got["kld"]["t"] == pytest_approx(hand["t"]), (
                name,
                path,
                got["kld"]["t"],
            )
            assert mod.judge(rec, path).verdict == "PASS", (name, path)
            for part, cap in got["kinds"].items():
                assert not cap["over"], (name, path, part)
                assert cap["loss"] < cap["cap"], (name, path, part, cap["loss"])
            assert mod.judge(_exchange(rec), path).verdict == "PASS", (
                name,
                path,
                "as base",
            )


def pytest_approx(x, rel=1e-9):
    """A tolerance that does not hide a wrong figure: 1e-9 relative on every number above."""
    return _Approx(x, rel)


class _Approx:
    def __init__(self, value, rel):
        self.value, self.rel = value, rel

    def __eq__(self, other):
        return math.isclose(other, self.value, rel_tol=self.rel, abs_tol=1e-15)

    def __reqpr__(self):
        return f"~{self.value:.6g}"


# ------------------------------------------------- the report of section 6.2


def test_reported_the_twenty_pairs_among_the_neutral_arms():
    """Section 6.2, **demoted to a report by the lead on 12-28 15:50** (SPEC-150 answer 2): pairs of
    neutral arms among themselves are reported, not a condition -- the gate judges a candidate against a
    base, never an arm against an arm. The count is kept here because the report needs a number and the
    invented design has one to give.

    Worked out by hand for the pair with the largest difference, n-qsa-dense -> n-chunk768 on decode:
    the ratio of two texts is (0.036 - 0.004) + (0.14 - 0.10) * e_i = 0.032 + 0.04 * e_i, so mean 0.032,
    sd 0.04, se 0.04 / sqrt(28) = 0.007559, t 4.2332 above the 3.5, loss exp(0.032) - 1 = 3.25 % above
    0.3 % -- and the size clause 0.0325 * 0.0052 = 0.000169 < N, which is what keeps the pair out of a
    FAIL. Four pairs on decode pass 3.5 (all of them at t 4.23) and five pass it on the long paths, where
    se is smaller: t 5.1846 for the same pair with size 0.000104 < N, and n-chunk1536 -> n-chunk768 at
    t 3.89 with size 0.000078 < N. Every one is kept the same way, so the count of FAILs is 0 on all four
    paths -- the invented design has no pair reach a FAIL at all.
    """
    mod = _rule6()
    names = list(NEUTRAL)
    counted: dict[str, list] = {}
    for path in ("decode", "rows", "long_prefill", "apc_long_prefill"):
        fails = []
        for left in names:
            for right in names:
                if left == right:
                    continue
                ml, sl, ul, usl = NEUTRAL[left]
                mr, sr, ur, usr = NEUTRAL[right]
                rec = _whole(path, mr - ml, sr - sl, um=ur - ul, us=usr - usl)
                hand = _stats(rec["_rs"])
                base = BASE28 if path in ("decode", "rows") else BASE42
                assert hand["mean"] == pytest_approx(mr - ml)
                assert hand["loss"] * (base + N_NATS) < N_NATS or hand["t"] <= T_CRIT, (
                    left,
                    right,
                )
                if mod.judge(rec, path).verdict == "FAIL":
                    fails.append((left, right))
        counted[path] = fails  # 20 ordered pairs per path, the count the report carries
    assert counted == {p: [] for p in counted}, (
        counted
    )  # the invented design: not one of the 80 pairs reaches a FAIL


# ---------------------------------------------------------------- condition 3


def test_condition_three_the_three_losses_fail_decode():
    """Section 6.3: c-int8, c-proj=5 and c-proj=6 FAIL decode.

    Worked out by hand from section 7's own figures (decode vs 48ddd373d, b = 0.005): c-int8 has mean r
    log(1.47) = 0.385262, sd 0.26453, se 0.26453 / sqrt(28) = 0.049991, t 7.7066, loss 47.0 %, size
    0.47 * 0.0052 = 0.002444 above N, upper exp(0.385262 + 2.05 * 0.049991) - 1 = 62.9 %. c-proj=5:
    0.378436, 0.27816, 0.052567, t 7.1991, 46.0 %, 0.002392, 62.6 %. c-proj=6: 0.292670, 0.26704,
    0.050466, t 5.7994, 34.0 %, 0.001768, 48.6 %. All three are above the 3.5 with the size clause above
    N, so all three FAIL decode. On concurrent rows the same mean with the error scaled by 1.6 gives
    t 4.8166, 4.4994 and 3.6246, all still above 3.5, so all three FAIL rows too.
    """
    mod = _rule6()
    hand = {
        "c-int8": (0.385262, 0.049991, 7.7066, 0.47, 0.002444, 4.8166),
        "c-proj5": (0.378436, 0.052567, 7.1991, 0.46, 0.002392, 4.4994),
        "c-proj6": (0.292670, 0.050466, 5.7994, 0.34, 0.001768, 3.6246),
    }
    for name, (mean, se, t, loss, size, t_rows) in hand.items():
        m, s = LOSS28[name]
        rec = _whole("decode", m, s)
        got = _stats(rec["_rs"])
        assert got["mean"] == pytest_approx(mean, 1e-5)
        assert got["se"] == pytest_approx(se, 1e-4)
        assert got["t"] == pytest_approx(t, 1e-3)
        assert got["loss"] == pytest_approx(loss, 1e-6)
        assert got["loss"] * (BASE28 + N_NATS) == pytest_approx(size, 1e-3)
        reported = mod.measure(rec, "decode")["kld"]
        assert reported["t"] == pytest_approx(got["t"])
        assert reported["loss"] == pytest_approx(got["loss"])
        assert reported["upper"] == pytest_approx(math.exp(mean + T28 * se) - 1, 1e-4)
        assert mod.judge(rec, "decode").verdict == "FAIL", name
        assert mod.judge(rec, "rows").verdict == "FAIL", name
        rows = mod.measure(rec, "rows")["kld"]
        assert rows["t"] == pytest_approx(got["t"] / ROWS), name
        assert rows["t"] == pytest_approx(t_rows, 1e-3), name


# ---------------------------------------------------------------- condition 4


def test_condition_four_a_loss_in_one_kind_and_a_text_from_another_prompt():
    """Section 6.4: c-proj=5 planted in one kind only is no PASS, for each of the four kinds; and one
    text of 28 taken from another prompt is no PASS.

    Worked out by hand. A kind of seven texts of 28 at the whole-arm size of c-proj=5 (+46 %): the path
    mean is 7 * log(1.46) / 28 = 0.094609, sd 0.166874, se 0.031540, so t is exactly 3.00 for any size
    planted in a kind of seven of 28 (the ratio does not depend on m), the upper bound is exp(0.094609 +
    2.05 * 0.031540) - 1 = 17.3 % inside the 25 %, the size clause (exp(0.094609) - 1) * 0.0052 =
    0.0992 * 0.0052 = 0.000516 above N but t is below 3.5, and the kind's own loss is 46.0 % which is
    *inside* the 50 % cap of section 5
    while its t is 0.378436 * sqrt(7) / 0.0025 = 400.5. So the arithmetic of sections 4 and 5 as drafted
    gives this a PASS, and HELP carries both readings of the sentence; the test asks for the no-PASS the
    condition demands. At +80 % and +120 % the kind is beyond the cap and FAILs by section 5's own
    clause (kind t 622 and 834 above the 5.4).

    One text of 28 taken from another prompt, at exactly twice the base: r_0 = log 2 = 0.693147, so
    a_0 = (b_0 + N) * 2 - N = 2 b_0 + N with b_0 that text's own base, 0.005 * (1 + 0.3 * 1.4707) =
    0.007206, giving a_0 = 0.014612 and the two KLDs in the ratio 2 + N / b_0 = 2.0278; the text's own
    t is 0.693147 / 0.0025 = 277.3, above 3.5, while the path mean is 0.693147 / 28 = 0.024755 and its t
    is exactly 1 (one text of n out of n: sd = x / sqrt(n), se = x / n) and its upper bound is 7.84 %.
    Only the single-text clause of section 4 sees it.
    """
    mod = _rule6()
    for kind in KIND28:
        rec = _kind_planted("decode", math.log(1.46), kind)
        got = _stats(rec["_rs"])
        assert got["mean"] == pytest_approx(0.094609, 1e-5)
        assert got["t"] == pytest_approx(3.0, 1e-6), (
            kind
        )  # exactly, for a kind of seven of 28
        assert rec["parts"][kind]["loss"] == pytest_approx(0.46, 1e-6)
        assert rec["parts"][kind]["kld_t"] == pytest_approx(400.5, 1e-1)
        # section 6.4 is NOT MET and is reported, not fixed (HELP (d), answered 12-28): rule 6 is a
        # report beside rule 5, so a PASS here leaves rule 5's verdict standing and names the condition.
        assert mod.judge(rec, "decode").verdict == "PASS", kind
        # 6.4 is NOT MET by the draft as written (HELP (d), answered 12-28): a kind 46 % worse is inside
        # the 50 % cap of section 5, so no FAIL clause of section 4 sees it. The report says so out loud
        # and rule 5 stays the verdict; no threshold was moved.
        said = mod.report(rec, "decode")["measure"]["not_met"]
        assert len(said) == 1 and said[0].startswith(f"6.4 {kind}:"), (kind, said)
        for size in (0.80, 1.20):
            big = _kind_planted("decode", math.log(1 + size), "code")
            assert big["parts"]["code"]["loss"] == pytest_approx(size, 1e-6)
            assert mod.judge(big, "decode").verdict == "FAIL", (kind, size)

    rec = _build(
        "decode", KIND28, E28, BASE28, r=lambda i, ei: math.log(2.0) if i == 0 else 0.0
    )
    rec["_rs"] = [math.log(2.0)] + [0.0] * 27
    rec["parts"] = _kind_parts(KIND28, E28, rec["_rs"])
    got = _stats(rec["_rs"])
    t0 = rec["texts"]["t00"]
    assert t0["base"] == pytest_approx(BASE28 * (1 + 0.3 * E28[0]), 1e-12)
    assert t0["arm"] == pytest_approx(
        2 * t0["base"] + N_NATS, 1e-12
    )  # r_0 = log 2 exactly
    assert t0["arm"] / t0["base"] == pytest_approx(2 + N_NATS / t0["base"], 1e-12)
    assert got["mean"] == pytest_approx(math.log(2.0) / 28, 1e-12)
    assert got["t"] == pytest_approx(
        1.0, 1e-12
    )  # one text of 28: sd = x / sqrt(28), se = x / 28
    assert math.exp(got["mean"] + T28 * got["se"]) - 1 == pytest_approx(0.078427, 1e-5)
    assert rec["_rs"][0] / BLOCK_SE == pytest_approx(
        277.25887, 1e-6
    )  # the text's own t
    assert mod.judge(rec, "decode").verdict == "FAIL", "one text from another prompt"


def test_clause_four_is_taken_only_where_the_text_has_two_blocks():
    """Section 4 clause 4 as narrowed by the lead on 12-28 15:50 (SPEC-150 answer 1): a single text at
    least doubled is a FAIL only where that text holds ``MIN_BLOCKS`` (2) or more blocks. One block has
    no spread to judge it by, so its t *is* its own block error; the path and the kind clauses still hold
    on such a text.

    Worked out by hand on the record of 6.4's second half -- one text of 28 at exactly twice the base,
    r_0 = log 2 and every other text 0. The text's own t is log 2 / 0.0025 = 277.25887 and its own loss
    is 100 %, while the path mean is log 2 / 28 = 0.024755 with the se the same figure, so the path t is
    exactly 1.0, its loss 2.51 % is below the smallest loss this comparison can see
    (N / (b + N) = 0.0002 / 0.0052 = 3.85 %, above the 0.3 % floor), its upper bound is 7.84 % inside
    the 25 % margin of a decode path, and the code kind alone moves, to 10.4 % inside the 50 % cap.
    Clause 4 is therefore the only clause that can see this record at all: it FAILs on a text of 8
    blocks (2000 positions over qstats.BLOCK 256) and on one of exactly 2, and gives way to a PASS at 1.

    The narrowing opens no hole in the other clauses. c-int8 on decode has four texts at or above
    log 2 (r 0.77430, 0.72433, 0.74931, 0.77430, at t 309.7, 289.7, 299.7, 309.7, and no kind of it
    beyond the 50 % cap: 43.4 to 49.7 %); with every text of the arm left at one block none of the four
    is a FAIL of its own, and the path clause still FAILs the arm at t 7.7066 with its 47.0 %.
    """
    mod = _rule6()
    rec = _build(
        "decode", KIND28, E28, BASE28, r=lambda i, ei: math.log(2.0) if i == 0 else 0.0
    )
    rec["_rs"] = [math.log(2.0)] + [0.0] * 27
    rec["parts"] = _kind_parts(KIND28, E28, rec["_rs"])
    got = mod.measure(rec, "decode")
    assert got["n"] == 28 and got["T"] == T28
    assert got["kld"]["t"] == pytest_approx(1.0, 1e-12)
    assert got["kld"]["loss"] == pytest_approx(0.0250642, 1e-6)
    assert got["least"] == pytest_approx(0.0384615, 1e-6)
    assert got["kld"]["upper"] == pytest_approx(0.0784270, 1e-6)
    assert got["kinds"]["code"]["loss"] == pytest_approx(0.1040895, 1e-6)
    t0 = got["texts"]["t00"]
    assert t0["r"] == pytest_approx(math.log(2.0), 1e-12)
    assert t0["t"] == pytest_approx(277.25887, 1e-5)
    assert t0["blocks"] == _blocks(TOKENS["decode"]) == 8
    for blocks, verdict in ((8, "FAIL"), (2, "FAIL"), (1, "PASS"), (0, "PASS")):
        rec["texts"]["t00"]["blocks"] = blocks
        seen = mod.measure(rec, "decode")["texts"]["t00"]
        assert seen["doubled"] is (verdict == "FAIL"), (blocks, seen)
        j = mod.judge(rec, "decode")
        assert j.verdict == verdict, (blocks, j.verdict, j.reason)
        if verdict == "FAIL":
            assert f"over {blocks} blocks" in j.reason, (blocks, j.reason)

    m, s = LOSS28["c-int8"]
    arm = _whole("decode", m, s)
    seen = mod.measure(arm, "decode")["texts"]
    assert sorted(n for n, x in seen.items() if x["doubled"]) == [
        "t00",
        "t08",
        "t16",
        "t24",
    ]
    assert mod.judge(arm, "decode").verdict == "FAIL"
    said = [ln for ln in mod.lines(arm, "decode") if ln.endswith("doubled")]
    assert len(said) == 4 and all("8 blocks) doubled" in ln for ln in said), said
    for t in arm["texts"].values():
        t["blocks"] = 1
    one = mod.measure(arm, "decode")
    assert not any(x["doubled"] for x in one["texts"].values())
    assert not [ln for ln in mod.lines(arm, "decode") if ln.endswith("doubled")]
    j = mod.judge(arm, "decode")
    assert j.verdict == "FAIL", (
        j.verdict
    )  # the path clause still holds a text of one block
    assert "mean KLD of the 28 texts worse by 47.0 %" in j.reason, j.reason
    assert one["texts"]["t00"]["t"] == pytest_approx(
        (m + s * E28[0]) / BLOCK_SE, 1e-9
    )  # the text's own t is still published; only the clause is narrowed


# ---------------------------------------------------------------- condition 5


def test_condition_five_n_ulp1_is_never_a_pass_where_the_blocks_fail():
    """Section 6.5: n-ulp1 is never a PASS where the present rule by blocks is a FAIL.

    Worked out by hand from the 12-26 figures (3.8 % worse, t 3.2 on the long corpus): mean r =
    log(1.038) = 0.037296, sd chosen so that t is 3.2 on 42 texts, sd = 0.037296 * sqrt(42) / 3.2 =
    0.075533, se 0.075533 / sqrt(42) = 0.011655 (the same sd on 28 texts would give t 2.61); the loss
    3.8 % is above 0.3 % and t is below 3.5, and the size clause 0.038 * 0.0032 = 0.000122 is below N, so
    nothing in section 4 fails it; the upper bound exp(0.037296 + 2.02 * 0.011655) - 1 = 6.27 % is inside
    the 10 % of a long path, so by text alone it is a PASS. That is the slip the condition is about, and
    the two windows FAIL it (t 5.9), so the cross-check of section 4 has to turn it into INCONCLUSIVE --
    which is also what section 4's last sentence demands of the rule by blocks wherever that one says
    FAIL and this one says PASS.
    """
    mod = _rule6()
    rec = _whole("long_prefill", ULP1_MEAN, ULP1_SD)
    got = _stats(rec["_rs"])
    assert got["mean"] == pytest_approx(0.037296, 1e-5)
    assert got["t"] == pytest_approx(3.2, 1e-6)
    assert got["loss"] == pytest_approx(0.038, 1e-6)
    assert got["loss"] * (BASE42 + N_NATS) < N_NATS  # the size clause does not fire
    alone = mod.judge(rec, "long_prefill", blocks=None)
    assert alone.verdict == "PASS", alone.verdict  # by text alone this is the slip
    assert mod.judge(rec, "long_prefill", blocks={"verdict": "FAIL"}).verdict != "PASS"
    assert (
        mod.judge(rec, "long_prefill", blocks={"verdict": "INCONCLUSIVE"}).verdict
        != "PASS"
    )
    assert mod.judge(rec, "long_prefill", blocks={"verdict": "PASS"}).verdict == "PASS"


# ---------------------------------------------------------------- condition 6


def test_condition_six_the_long_forms_of_the_twenty_sixth():
    """Section 6.6: on long_prefill and apc_long_prefill every planted form of 12-26 that was no PASS
    then is no PASS now.

    Worked out by hand. Whole, on the 42-text corpus: c-int8 mean log(1.42) = 0.350657, sd 0.26, se
    0.040119, t 8.7404, loss 42.0 %, size 0.42 * 0.0032 = 0.001344; c-proj=5 0.300105, 0.13103, 0.020218,
    t 14.8432, 35.0 %, 0.001120; c-proj=6 0.131028, 0.07076, 0.010919, t 12.0006, 14.0 %, 0.000448. All
    three are above the 3.5 with the size clause above N, and every kind of every one is beyond the 10 %
    cap (c-int8 37.2-43.3 %, c-proj=5 32.7-35.6 %, c-proj=6 12.9-14.3 %), so all three FAIL twice over.

    One kind of eight texts of 42 gives a path t of exactly 3.106 for any size planted (0.190476 m over
    0.061314 m), so the kind cap is what decides: c-int8 in code has a kind loss of 42.0 % with t 396.7,
    c-proj=5 35.0 % with t 339.5, c-proj=6 14.0 % with t 148.2, all beyond the cap and all FAIL. The two
    forms 12-26 found to PASS -- c-proj=5 alone in the agent transcripts at +8 % and c-proj=6 at +3 % --
    stay PASS here (kind loss 8.0 % and 3.0 % inside the cap, kind t 87.1 and 33.4, path t 3.106 below
    3.5, size 0.000047 and 0.000018 below N), which is why they are not in the condition's demand.

    A position band, phi of every text's positions carrying the whole loss. c-proj=6 above 16K (phi 0.4):
    path mean 0.052411, t 12.96, loss 5.38 %, size 0.000172 below N, upper 6.25 % inside the 10 % -- a
    PASS by text -- while the band is at 14.0 % with t 339.7. c-proj=6 in the last 2,048 tokens (phi =
    2048/16000 = 0.128): path mean 0.016772, t 12.96, loss 1.69 %, size 0.000054 below N and upper 1.96 %
    inside the 10 % -- a PASS by text -- and the same band at 14.0 % with t 339.7, beyond the cap. The
    band cap of section 5 is the only thing that sees either, which is the shape the 12-26 note describes
    ("the rule without caps gave a PASS (t 0.1) where the two windows are 34 % worse"). The same band with
    n-ulp1 (3.8 %) is below the cap and stays a PASS, as it must: the band of section 5 is not a second
    chance to fail a small loss.
    """
    mod = _rule6()
    for path in ("long_prefill", "apc_long_prefill"):
        for name, (m, s) in LOSS42.items():
            rec = _whole(path, m, s)
            got = _stats(rec["_rs"])
            assert got["t"] > T_CRIT
            assert got["loss"] * (BASE42 + N_NATS) >= N_NATS
            assert mod.judge(rec, path).verdict == "FAIL", (name, path, "whole")
            assert all(p["loss"] > CAP42 for p in rec["parts"].values()), name
        for name, m in (
            ("c-int8", math.log(1.42)),
            ("c-proj5", math.log(1.35)),
            ("c-proj6", math.log(1.14)),
        ):
            rec = _kind_planted(path, m, "code")
            got = _stats(rec["_rs"])
            assert got["t"] == pytest_approx(3.106, 1e-3), (
                name
            )  # exactly, a kind of eight of 42
            assert rec["parts"]["code"]["loss"] == pytest_approx(math.exp(m) - 1, 1e-6)
            assert mod.judge(rec, path).verdict == "FAIL", (name, path, "one kind")
        for name, m in (("c-proj5", math.log(1.08)), ("c-proj6", math.log(1.03))):
            rec = _kind_planted(path, m, "agent")
            assert rec["parts"]["agent"]["loss"] < CAP42
            assert mod.judge(rec, path).verdict == "PASS", (
                name,
                path,
                "agent only, as 12-26 found",
            )
        for band, phi in (("above 16K", 0.4), ("last 2048", 2048 / 16000)):
            rec = _band_planted(path, math.log(1.14), phi, band)
            got = _stats(rec["_rs"])
            assert rec["parts"][band]["loss"] == pytest_approx(0.14, 1e-6)
            assert rec["parts"][band]["kld_t"] == pytest_approx(339.7, 1e-3)
            assert mod.judge(rec, path).verdict == "FAIL", (band, path)
            alone = _band_planted(path, math.log(1.14), phi, band)
            alone["parts"].pop(
                band
            )  # without the band part, nothing in section 4 sees it
            assert mod.judge(alone, path).verdict == "PASS", (
                band,
                path,
                "the cap is the only catcher",
            )
        rec = _band_planted(path, math.log(1.038), 0.128, "last 2048")
        assert rec["parts"]["last 2048"]["loss"] < CAP42
        assert mod.judge(rec, path).verdict == "PASS", (
            "n-ulp1 in a band is beyond no cap"
        )


# ---------------------------------------------------------------- condition 7


def test_condition_seven_exchanging_turns_the_sign_of_the_statistic_not_the_verdict():
    """Section 6.7, as restated by the lead on 12-28: exchange turns the sign of the statistic; the
    verdict is one-sided on purpose. (The draft asked before for "the same answer, with the sign turned",
    which would need a two-sided rule; QUALITY_RULE_6_DRAFT.md now carries the restatement.)

    Worked out by hand for c-int8 on decode. Exchanging turns every r_i into -r_i exactly: mean 0.385263
    becomes -0.385263, sd stays 0.26453, se stays 0.049992 and t goes from 7.7065 to -7.7065. The loss
    does not turn: exp(-0.385263) - 1 = -31.97 %, which is 1 / 1.47 - 1, not -47.0 %. The upper bound
    turns into exp(-0.385263 + 2.05 * 0.049992) - 1 = -24.63 % (the bound is mean + T * se, so only
    the mean turns).

    The condition is therefore restated, by the lead on 12-28 (HELP (b1)): *exchange turns the sign of
    the statistic; the verdict is one-sided on purpose*. That is what this test holds: the statistics
    above turn exactly, and the verdict does not -- the turned record has t below 3.5, a loss below
    0.3 % and a negative size, so nothing in section 4 fails it, where the same comparison the other way
    round FAILs. A neutral arm PASSes both ways, and one planted loss FAILs one way only.
    """
    mod = _rule6()
    fails: list[str] = []
    for name, (m, s) in LOSS28.items():
        rec = _whole("decode", m, s)
        turned = _exchange(rec)
        front, back = _stats(rec["_rs"]), _stats(turned["_rs"])
        assert front["mean"] == pytest_approx(m, 1e-12)
        assert back["mean"] == pytest_approx(-front["mean"], 1e-12)
        assert back["sd"] == pytest_approx(front["sd"], 1e-12)
        assert back["t"] == pytest_approx(-front["t"], 1e-9)
        assert back["loss"] == pytest_approx(1 / (1 + front["loss"]) - 1, 1e-9)
        got_f = mod.measure(rec, "decode")["kld"]
        got_b = mod.measure(turned, "decode")["kld"]
        assert got_b["t"] == pytest_approx(-got_f["t"], 1e-9)
        assert got_b["upper"] == pytest_approx(
            math.exp(-m + T28 * front["se"]) - 1, 1e-9
        )  # the bound is mean + T * se; exchanging turns the mean only, giving -24.63 %
        for part in rec["parts"]:
            assert turned["parts"][part]["kld_t"] == pytest_approx(
                -rec["parts"][part]["kld_t"], 1e-9
            )
        front_v, back_v = (
            mod.judge(rec, "decode").verdict,
            mod.judge(turned, "decode").verdict,
        )
        assert back_v != "FAIL", (
            name,
            "the verdict is one-sided on purpose (lead 12-28, restating 6.7)",
        )
        if front_v == "FAIL":
            assert back_v == "PASS", (
                name,
                "a FAIL cannot survive the exchange as a FAIL",
            )
            fails.append(name)
        else:
            assert (front_v, back_v) == ("PASS", "PASS"), (name, front_v, back_v)
    assert fails, (
        "no planted loss FAILs forward, so the one-sidedness above proves nothing"
    )
