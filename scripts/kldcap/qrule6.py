"""Rule 6 of the quality gate: the loss seen in the reply, judged by text.

The rule of ``docs/research/accuracy/QUALITY_RULE_6_DRAFT.md`` (draft 2026-12-26, SPEC-150), written
for the two losses the gate let through (B-644, B-636). It reads the same comparison record
``qrule.judge`` reads, but the unit of the statistic is the **text**, not the block of positions:
one number per text, ``r_i = log((a_i + N) / (b_i + N))`` with ``N = 0.0002`` nats added to both
arms, a loss is ``exp(mean r) - 1`` (a share of the base's KLD), and the error is the sample
standard error of the texts (section 2). A block bootstrap over positions pools every text into one
number, so a loss confined to one kind of text, or to one text taken from another prompt, is diluted
by the texts that did not change; here each text counts once and a kind is judged against its own
cap (section 5).

**NOT IN FORCE.** Rule 5 (``qrule``) stays the verdict of every path. Rule 6 is a *report beside it*:
``qfaults`` writes it next to rule 5's verdict and never instead of it (lead, 12-28). Section 3 of the
draft changes only the six paths named in ``JUDGED``; every other path keeps rule 5's verdict
untouched, and asking this module for one of them is an INCONCLUSIVE that says so.

Two conditions of section 6 are **not met by the draft as written**, and are reported, not fixed
(HELP 2026-12-27 22:40, answered 12-28 00:45):

* 6.4 -- a loss of +46 % confined to one kind of seven of 28 texts gives a path t of exactly 3.0, so
  the t of section 4 does not fire, and the kind's own 46 % is *inside* the 50 % cap of section 5, so
  the cap does not fire either. The arithmetic gives that arm a PASS. No threshold was moved to change
  it; the record says so (``measure(...)["not_met"]``).
* 6.7 -- exchanging base and candidate turns the sign of the statistic but not of the loss
  (``exp(-m) - 1 = 1 / (1 + loss) - 1``), so the verdict is one-sided on purpose and the two
  directions can differ. The exchanged record is judged here and the difference reported.

One condition of section 4 is **narrowed by the lead, 12-28 15:50** (SPEC-150 answer 1): clause 4 -- a
single text at least doubled -- is taken only where that text holds ``MIN_BLOCKS`` or more blocks. A
text of one block has one error term, so its t *is* that term, and on a short decode text the block
error is the floor and the t says nothing; the path and the kind clauses still hold there. No threshold
of the draft moved.

The top-1 statistic is in **points** of agreement (a fraction: 0.3 points is 0.003, the caps are 4.0
and 1.0 points, the PASS margins 2.0 and 1.0), and its error is floored at ``qstats.SE_FLOOR`` the
way rule 5 floors every error, so a degenerate comparison reports a finite t at the floor instead of
an infinity -- fail closed: a positive mean at the floor is a huge t, and the size clause of section 4
still has to agree before anything FAILs.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from . import qjudge, qlong, qrule, qstats

VERSION = "6"

# section 3: the paths this rule judges, and only those. Every other path keeps rule 5's verdict.
DECODE = ("decode", "apc_decode", "spec", "rows")
LONG = ("long_prefill", "apc_long_prefill")
JUDGED = DECODE + LONG

N_NATS = 0.0002  # section 2, the nats added to both arms before the log ratio
T_BY_N = {28: 2.05, 42: 2.02}  # section 4, T of the one-sided upper bound of a path
T_CRIT = 3.5  # section 4, the t of a FAIL, and of a kind beyond its cap on a long path
FLOOR = 0.003  # section 4, 0.3 % of a KLD, 0.3 points of a top-1
DOUBLED = math.log(2.0)  # section 4 condition 4, a single text at least doubled
MIN_BLOCKS = 2  # lead 12-28: clause 4 needs a spread of its own; one block has none to judge it by
CAP = {
    "decode": 0.50,
    "long": 0.10,
}  # section 5, the cap of a kind of text, as a KLD share
CAP_TOP1 = {"decode": 0.04, "long": 0.01}  # section 5, 4.0 and 1.0 points
LIMIT = {
    "decode": 5.4,
    "long": 3.5,
}  # section 5, the t that turns a kind beyond its cap into a FAIL
MARGIN = {"decode": 0.25, "long": 0.10}  # section 4, the upper bound that still PASSes
MARGIN_TOP1 = {"decode": 0.02, "long": 0.01}  # section 4, 2.0 and 1.0 points


def family(path: str) -> str | None:
    """``"decode"`` or ``"long"`` (section 3), or None when rule 6 does not judge ``path``."""
    if path in DECODE:
        return "decode"
    return "long" if path in LONG else None


def _ratio(text: dict) -> float:
    """One text's log ratio, with the N of section 2 on both arms."""
    return math.log((text["arm"] + N_NATS) / (text["base"] + N_NATS))


def _mean(xs: list[float], scale: float) -> dict:
    """mean, sd, se, t and loss of a per-text statistic (section 2). ``scale`` is rule 5's error
    factor for the path (``qrule.SE_SCALE``: 1.6 on ``rows``, because the rows of one run influence
    each other); it multiplies the error, so it divides the t and widens the upper bound."""
    x = np.asarray(xs, float)
    n = len(x)
    mean = float(x.mean()) if n else 0.0
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    se = max(sd / math.sqrt(n), qstats.SE_FLOOR) if n else qstats.SE_FLOOR
    se_path = se * scale
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "se_path": se_path,
        "t": 0.0 if mean == 0.0 and sd == 0.0 else mean / se_path,
        "loss": qrule.share_of(mean),
    }


def _upper(mean: float, se_path: float, T: float | None) -> float | None:
    """The one-sided upper bound of section 4, or None when this many texts has no T (fail closed)."""
    return None if T is None else qrule.share_of(mean + T * se_path)


def measure(cmp: dict, path: str) -> dict:
    """What rule 6 measures on one comparison record: the two path statistics, every part, every text."""
    fam = family(path)
    if fam is None:
        raise ValueError(f"rule 6 does not judge {path}: section 3 leaves it to rule 5")
    scale = qrule.SE_SCALE.get(path, 1.0)
    texts = cmp["texts"]
    T = T_BY_N.get(len(texts))
    kld = _mean([_ratio(t) for t in texts.values()], scale)
    top1 = _mean([t["top1_base"] - t["top1_arm"] for t in texts.values()], scale)
    for stat in (kld, top1):
        stat["T"] = T
        stat["upper"] = _upper(stat["mean"], stat["se_path"], T)
    kinds = {}
    for name, p in cmp.get("parts", {}).items():
        if (
            p["of"] == "text"
        ):  # one part per text: rule 6 reads the texts themselves, below
            continue
        limit = LIMIT[fam]
        loss = qrule.share_of(p["kld"])
        t, t1 = p["kld_t"] / scale, p["top1_t"] / scale
        kinds[name] = dict(
            of=p["of"],
            n=p["n"],
            kld=p["kld"],
            loss=loss,
            kld_t=t,
            top1=p["top1"],
            top1_t=t1,
            cap=CAP[fam],
            cap_top1=CAP_TOP1[fam],
            limit=limit,
            beyond=loss > CAP[fam] or p["top1"] > CAP_TOP1[fam],
            over=(loss > CAP[fam] and t > limit)
            or (p["top1"] > CAP_TOP1[fam] and t1 > limit),
        )
    per_text = {}
    for name, t in texts.items():
        r = _ratio(t)
        se = max(float(t.get("block_se", 0.0)), qstats.SE_FLOOR)
        ti = r / se
        # lead 12-28 (b): a text of one block has one error term, so its t is that term and nothing else;
        # on a short decode text the block error is the floor and the t is meaningless. Clause 4 is taken
        # only where the text holds a spread of its own. A record that does not say how many blocks it has
        # is not taken either: the clause fails closed, as every other number here does.
        blocks = int(t.get("blocks", 0))
        per_text[name] = dict(
            kind=t["kind"],
            r=r,
            t=ti,
            blocks=blocks,
            loss=qrule.share_of(r),
            doubled=r >= DOUBLED and ti > T_CRIT and blocks >= MIN_BLOCKS,
        )
    return {
        "path": path,
        "family": fam,
        "rule": VERSION,
        "n": kld["n"],
        "T": T,
        "scale": scale,
        "base": max(float(cmp["base"]["kld"]), 1e-12),
        "least": max(FLOOR, N_NATS / (max(float(cmp["base"]["kld"]), 1e-12) + N_NATS)),
        "kld": kld,
        "top1": top1,
        "kinds": kinds,
        "texts": per_text,
    }


def judge(cmp: dict, path: str, blocks: dict | None = None) -> qrule.Judged:
    """One path's comparison under rule 6. ``blocks`` is rule 5's verdict on the same comparison, as
    ``{"verdict": ..., "reason": ...}``; None asks for no cross-check. The result is a ``qrule.Judged``
    so that old verdicts stay readable beside it -- but see the module docstring: this is a report."""
    fam = family(path)
    if fam is None:
        return qrule.Judged(
            "INCONCLUSIVE",
            f"rule 6 does not judge {path}: section 3 leaves it unchanged, rule 5's verdict stands",
        )
    if cmp.get("identical"):
        return qrule.Judged(
            "PASS", "the two arms scored the same tokens", upper=(0.0, 0.0)
        )
    m = measure(cmp, path)
    k, t1 = m["kld"], m["top1"]
    fires: list[tuple[float, str, str]] = []
    if k["t"] > T_CRIT and k["loss"] >= m["least"]:
        fires.append(
            (
                k["t"],
                "kld",
                f"mean KLD of the {k['n']} texts worse by {100 * k['loss']:.1f} % (t {k['t']:.1f}; "
                f"{100 * m['least']:.1f} % is the smallest loss this comparison can see)",
            )
        )
    if t1["t"] > T_CRIT and t1["mean"] >= FLOOR:
        fires.append(
            (
                t1["t"],
                "top1",
                f"top-1 agreement worse by {100 * t1['mean']:.2f} points (t {t1['t']:.1f})",
            )
        )
    for name, p in m["kinds"].items():
        if p["over"]:
            fires.append(
                (
                    p["kld_t"],
                    name,
                    f"{name}: worse by {100 * p['loss']:.0f} % KLD / {100 * p['top1']:.1f} points "
                    f"over its {100 * p['cap']:.0f} % / {100 * p['cap_top1']:.1f} point cap at t {p['kld_t']:.1f} "
                    f"(limit {p['limit']:.1f})",
                )
            )
    for name, x in m["texts"].items():
        if x["doubled"]:
            fires.append(
                (
                    x["t"],
                    name,
                    f"{name}: its own KLD worse by {100 * x['loss']:.0f} % at t {x['t']:.1f}, "
                    f"one text of {m['n']} over {x['blocks']} blocks",
                )
            )
    worst_t, worst_cell, _worst_why = max(
        ((t, c, why) for t, c, why in fires), default=(0.0, "", "")
    )
    out = qrule.Judged("PASS", "", worst_t, worst_cell)
    if fires:
        out.verdict, out.reason = "FAIL", "; ".join(why for _, _, why in fires)
        return _cross(out, blocks)
    over = [
        f"{name}: worse by {100 * p['loss']:.0f} % over its {100 * p['cap']:.0f} % cap at t {p['kld_t']:.1f} below {p['limit']:.1f}"
        for name, p in m["kinds"].items()
        if p["beyond"]
    ]
    if over:  # section 5: a kind beyond its cap below that t is INCONCLUSIVE, as now
        out.verdict, out.reason = "INCONCLUSIVE", "; ".join(over)
    elif m["T"] is None:
        out.verdict = "INCONCLUSIVE"
        out.reason = f"{m['n']} texts: section 4 names no T for this many, the upper bound is not known"
    elif (
        k["upper"] is None
        or k["upper"] > MARGIN[fam]
        or (t1["upper"] or 0.0) > MARGIN_TOP1[fam]
    ):
        out.verdict = "INCONCLUSIVE"
        out.reason = (
            f"a loss of up to {100 * (k['upper'] or 0.0):.0f} % KLD / "
            f"{100 * (t1['upper'] or 0.0):.1f} points top-1 is not excluded "
            f"(margin {100 * MARGIN[fam]:.0f} % / {100 * MARGIN_TOP1[fam]:.1f})"
        )
    return _cross(out, blocks)


def _cross(out: qrule.Judged, blocks: dict | None) -> qrule.Judged:
    """The second condition of section 4: rule 5 by blocks stays beside this rule. A FAIL there takes a
    PASS away and gives no FAIL here; a PASS by text with the blocks INCONCLUSIVE is INCONCLUSIVE too,
    because the two rules then disagree and only a hand can read it (HELP (f), 12-28)."""
    if out.verdict != "PASS" or blocks is None:
        return out
    other = str(blocks.get("verdict", ""))
    if other != "PASS":
        out.verdict = "INCONCLUSIVE"
        out.reason = (
            f"the rule by blocks says {other or 'nothing'}: {blocks.get('reason', '')} "
            f"-- read it by hand (PASS by text, t {out.t:.1f})"
        )
    return out


def not_met(m: dict, verdict: str = "") -> list[str]:
    """The conditions of section 6 the arithmetic does not deliver, for the record to say out loud.

    6.4 asks for no PASS on a loss in one kind of text. A kind worse than the margin this rule uses
    for a PASS, yet inside its cap of section 5, is such a loss and no FAIL clause of section 4 fires
    on it: the cap is the only clause that sees a kind, and it sits above the margin. No threshold was
    moved to change that; the record says it and rule 5 stays. Empty when ``verdict`` is a FAIL or an
    INCONCLUSIVE, which already reports the arm.
    """
    if verdict in ("FAIL", "INCONCLUSIVE"):
        return []
    margin, margin1 = MARGIN[m["family"]], MARGIN_TOP1[m["family"]]
    return [
        f"6.4 {name}: worse by {100 * p['loss']:.0f} % KLD / {100 * p['top1']:.1f} points at t "
        f"{p['kld_t']:.1f}, above the {100 * margin:.0f} % this rule calls a PASS margin and inside "
        f"its {100 * p['cap']:.0f} % cap -- rule 5 stays"
        for name, p in m["kinds"].items()
        if (p["loss"] > margin or p["top1"] > margin1)
        and not (p["over"] or p["beyond"])
    ]


def report(cmp: dict, path: str, blocks: dict | None = None) -> dict:
    """Rule 6 beside rule 5: what it measured and what it would say. Never the verdict (lead, 12-28)."""
    judged = judge(cmp, path, blocks=blocks)
    out = judged.doc()
    out["rule"] = VERSION
    out["in_force"] = False
    out["path"] = path
    try:
        m = measure(cmp, path)
    except ValueError:
        return out
    out["measure"] = {
        "n": m["n"],
        "T": m["T"],
        "base": m["base"],
        "least": m["least"],
        "kld": m["kld"],
        "top1": m["top1"],
        "kinds": m["kinds"],
        "not_met": not_met(m, judged.verdict),
    }
    return out


def lines(cmp: dict, path: str) -> list[str]:
    """The report as lines: the two path statistics, then every part and every doubled text."""
    m = measure(cmp, path)
    k, t1 = m["kld"], m["top1"]
    up = "none" if k["upper"] is None else f"{100 * k['upper']:.1f} %"
    up1 = "none" if t1["upper"] is None else f"{100 * t1['upper']:.2f} points"
    out = [
        f"  {path:16} {m['n']} texts  KLD {100 * k['loss']:+6.2f} % (t {k['t']:+5.2f}, upper {up})  "
        f"top-1 {100 * t1['mean']:+5.2f} points (t {t1['t']:+5.2f}, upper {up1})  "
        f"smallest loss seen {100 * m['least']:.1f} %"
    ]
    for name, p in m["kinds"].items():
        out.append(
            f"    {name:16} {p['of']:4} over {p['n']:2}  KLD {100 * p['loss']:+6.2f} % (t {p['kld_t']:+7.1f})  "
            f"top-1 {100 * p['top1']:+5.2f} points (t {p['top1_t']:+7.1f})  cap {100 * p['cap']:.0f} % / {100 * p['cap_top1']:.1f}"
        )
    for name, x in m["texts"].items():
        if x["doubled"]:
            out.append(
                f"    {name:16} text  KLD {100 * x['loss']:+6.2f} % (t {x['t']:+7.1f}, "
                f"{x['blocks']} blocks) doubled"
            )
    for why in not_met(m):
        out.append(f"    not met: {why}")
    return out


def _cut(s: qstats.ArmScores, keep: np.ndarray) -> qstats.ArmScores:
    """One text's tokens out of an arm's scores."""
    return qstats.ArmScores(
        s.kld[keep],
        s.reg[keep],
        s.top1[keep],
        s.block[keep],
        s.stratum[keep],
        keys=None if s.keys is None else s.keys[keep],
        text=None if s.text is None else s.text[keep],
        mark=None if s.mark is None else s.mark[keep],
    )


def compare(
    ref: dict, base: list, cand: list, path: str = "decode", shared: bool = False
) -> dict:
    """Rule 6's own comparison of a decode path: the corpus by text (section 3, "by text, new").

    ``base`` and ``cand`` are the arm record lists of one path as ``qrun`` loads them and ``ref`` the
    reference's -- the same tokens rule 5 scores by blocks, one number per text instead of one per
    block. The kind of a text is its window's stratum (``qjudge.stratum_of``), so the parts are the
    four kinds of the corpus and there are no position bands: section 5 names none for these paths.
    """
    same = qjudge.common if shared else qjudge.align
    b, a = same(*(qjudge.scores(ref, m) for m in (base, cand)))
    if not len(b):
        raise qjudge.RecordError(f"nothing scored on {path}")
    assert b.text is not None and a.text is not None, (
        "qjudge.scores must carry the text of every token"
    )
    names = sorted(ref)
    stride = qjudge.TEXT_STRIDE
    texts: dict[str, dict] = {}
    grouped: dict[str, list] = defaultdict(list)
    for i in sorted(set((b.text // stride).tolist())):
        name = names[i]
        bb, aa = _cut(b, (b.text // stride) == i), _cut(a, (a.text // stride) == i)
        if not len(bb) or not len(aa):
            continue
        tp = qlong._part(bb, aa)
        kind = qjudge.stratum_of(name)
        texts[name] = dict(
            kind=kind,
            base=qlong._kld(bb),
            arm=qlong._kld(aa),
            top1_base=qlong._top1(bb),
            top1_arm=qlong._top1(aa),
            block_se=max(tp[1], qstats.SE_FLOOR),
            top1_se=max(tp[3], qstats.SE_FLOOR),
            blocks=qlong.blocks_of(bb),
            tokens=len(bb),
        )
        grouped[kind].append(tp)

    def side(kld_key: str, top1_key: str) -> dict:
        k = np.maximum([t[kld_key] for t in texts.values()], 1e-300)
        return dict(
            kld=float(np.exp(np.log(np.asarray(k, float)).mean())),
            top1=float(np.mean([t[top1_key] for t in texts.values()])),
        )

    parts = {
        kind: qlong._joined(of="kind", texts=group) for kind, group in grouped.items()
    }
    return dict(
        path=path,
        identical=bool(b.identical(a)),
        tokens=sum(t["tokens"] for t in texts.values()),
        moved=float(np.mean(b.kld != a.kld)),
        base=side("base", "top1_base"),
        cand=side("arm", "top1_arm"),
        texts=texts,
        parts=parts,
    )
