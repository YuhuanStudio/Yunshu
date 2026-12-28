"""Kill tests for the survivors of H144's mutation round, on rule 6 (SPEC-150 item 3).

H144 (lead/undone/REVIEWS.md, L3) left 8 of 16 mutants green, and the ones that stayed green were the
new rule's *wiring*: which paths a rule judges, which parts it reads as kinds, which error a statistic
uses. The arithmetic of the rule is pinned by the seven conditions of section 6
(``test_quality_rule6.py``); what is pinned here is that a one-line change to the wiring changes what
the rule reports.

Each entry of ``MUTANTS`` is one textual edit of ``scripts/kldcap/qrule6.py``. The tests

* check the edit's ``old`` text occurs exactly once in the source (a mutant that no longer matches the
  source is not a mutant, it is a stale note -- the drift guard of ``test_mutate_pairedspeed_long.py``),
* check the rule as it stands reports, on each invented record, exactly what the record is there for,
* exec the edited source as its own module beside the real one and assert the records named in ``on``
  report something **different**, of the kind ``kind`` names (a verdict, the report's own claim, or a
  measured figure).

Every record is invented and its statistics are exact: ``r_i`` is planted, the candidate's KLD is
``(b + N) * exp(r_i) - N`` so that ``log((a+N)/(b+N)) == r_i``, the kind parts use the error of rule
5's join (``block_se / sqrt(texts in the part)``), and a pattern's ratios have mean exactly ``m`` and
path t exactly ``t``. Nothing here reads a capture.

Every text also says how many of rule 5's blocks it holds, because section 4's clause 4 -- one text at
least doubled -- is taken by the lead's answer of 12-28 only where that text has two or more blocks:
one block has one error term, whose t *is* the term, so it has no spread to judge a doubling by. The
record that holds one block is there for that narrowing, and two mutants below move it.

Not covered, and why: the mutants H144 lists on the *capture* side (``shared`` swapped in
``qrule6.compare``, the candidate's ``apc_long_prefill`` judged by the two windows only, a text that
ends early, ``spec`` with three texts, n-qsa-dense left out of the long servers) need real arm records
-- ``compare`` scores tokens out of ``.npz`` files through ``qjudge.scores``. Those stay open until the
new captures of section 6 exist; this file pins the rule's own arithmetic and wiring.
"""

from __future__ import annotations

import math
import statistics
import sys
import types
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from kldcap import qrule6  # noqa: E402

N = qrule6.N_NATS
TOP1_BASE = 0.95
KINDS = ("code", "math", "zh", "prose")
ROWS_SCALE = 1.6  # qrule.SE_SCALE["rows"], written out so the record's t is exact without importing it
BLOCKS_EACH = 8  # 2000 tokens at qstats.BLOCK of 256 is 8 whole blocks -- the count every text holds


def _rec(
    ratios,
    *,
    block_se: float = 0.0025,
    top1: float = 0.0,
    base: float = 0.005,
    path: str = "decode",
    blocks: int = BLOCKS_EACH,
) -> dict:
    """One invented comparison record. ``ratios`` is every text's planted log ratio; the kinds are
    contiguous blocks of seven texts, so "one kind worse" means one part of the record. ``blocks`` is how
    many of rule 5's bootstrap blocks each text carries -- the count clause 4 needs."""
    size = max(1, len(ratios) // len(KINDS))
    texts: dict[str, dict] = {}
    per_kind: dict[str, list[float]] = defaultdict(list)
    for i, r in enumerate(ratios):
        kind = KINDS[min(i // size, len(KINDS) - 1)]
        texts[f"t{i:02d}"] = dict(
            kind=kind,
            base=base,
            arm=(base + N) * math.exp(r) - N,
            top1_base=TOP1_BASE,
            top1_arm=TOP1_BASE - top1,
            block_se=block_se,
            tokens=2000,
            blocks=blocks,
        )
        per_kind[kind].append(r)
    parts = {}
    for kind, rs in per_kind.items():
        mean = statistics.fmean(rs)
        parts[kind] = dict(
            of="kind",
            n=len(rs),
            kld=mean,
            kld_t=mean / (block_se / math.sqrt(len(rs))),
            top1=top1,
            top1_t=0.0,
        )
    return dict(
        path=path,
        identical=False,
        tokens=2000 * len(texts),
        moved=0.0,
        base={"kld": base, "top1": TOP1_BASE},
        cand={"kld": base, "top1": TOP1_BASE},
        texts=texts,
        parts=parts,
    )


def _pattern(m: float, t: float, n: int = 28) -> list[float]:
    """``n`` ratios of mean exactly ``m`` whose path t is exactly ``t``: a mean-zero, unit-sd pattern
    scaled so that ``m / (s / sqrt(n)) == t``. Every kind of seven texts then has the same mean, ``m``."""
    raw = [1.6, -1.2, 0.7, -0.4, 1.1, -1.5, 0.3] * (n // 7)
    mu, sd = statistics.fmean(raw), statistics.stdev(raw)
    unit = [(u - mu) / sd for u in raw]
    s = m * math.sqrt(n) / t
    return [m + s * u for u in unit]


def _records() -> dict[str, dict]:
    """The invented records. Every figure in the comments is exact; the tests below check them."""
    zero28 = [0.0] * 28
    return {
        # 28 texts that moved by nothing: a PASS whose upper bound is the error floor.
        "neutral": _rec(zero28),
        # one kind of 28 texts worse by 82 %, at its own t of 635: the kind clause is the only one that
        # fires, and the path's t is 3.0, under 3.5.
        "kind_over": _rec([0.6 if i < 7 else 0.0 for i in range(28)]),
        # the same kind worse by 57 % but at t 1.19, below the 5.4 that turns a kind beyond its cap into
        # a FAIL: INCONCLUSIVE, and the cap and the limit are the only things that say so.
        "kind_below": _rec([0.45 if i < 7 else 0.0 for i in range(28)], block_se=1.0),
        # one text at +123 %, at t 320: doubled, and nothing else fires.
        "doubled": _rec([0.8 if i == 3 else 0.0 for i in range(28)]),
        # the very same record, but each text holds one block: clause 4 is not taken there (lead 12-28),
        # so the doubling of t03 -- still t 320 -- reports nothing and the comparison PASSes. The kind
        # clause stays quiet too (its 10.8 % is under the 50 % cap), and the path's t is 1.0.
        "doubled_one_block": _rec(
            [0.8 if i == 3 else 0.0 for i in range(28)], blocks=1
        ),
        # the same text at +123 % but at t 2.67, under 3.5: section 4 asks for both, so this PASSes.
        "doubled_low_t": _rec(
            [0.8 if i == 3 else 0.0 for i in range(28)], block_se=0.3
        ),
        # every text's agreement 0.1 points worse: over its t, under the 0.3 points the rule floors at.
        "top1_floor": _rec(zero28, top1=0.001),
        # a 0.2 % loss on a base of 0.5 nats. The N of section 2 alone would only see 0.04 %; the 0.3 %
        # floor is what keeps this out of the FAIL.
        "tiny_big_base": _rec([0.002] * 28, base=0.5),
        # a 4.1 % loss at t 3.48: just under 3.5, so the sample sd (ddof=1) is the whole reason it passes.
        "ddof": _rec(_pattern(0.04, 3.48)),
        # concurrent rows: this loss is t 3.52 before the 1.6 factor on the error of a row, 2.20 after.
        "rows": _rec(_pattern(0.05, 2.2 * ROWS_SCALE), path="rows"),
        # 42 texts that moved by nothing, on the APC long path: section 3's second family.
        "long42": _rec([0.0] * 42, path="apc_long_prefill"),
        # every text at +5.1 % with no spread at all: the t is the error floor, 5e13.
        "sd_zero": _rec([0.05] * 28),
    }


RECORDS = _records()

# name, the old text, the new text, what it moves, the records that show it, the path, and the part of
# the report it moves: "verdict", "report" (the rule's own claim about itself) or "figure".
MUTANTS = [
    (
        "rows_left_the_scope",
        'DECODE = ("decode", "apc_decode", "spec", "rows")',
        'DECODE = ("decode", "apc_decode", "spec")',
        "the verdict of every concurrent-rows path becomes an INCONCLUSIVE saying rule 5 stands",
        ("rows",),
        "rows",
        "verdict",
    ),
    (
        "apc_long_left_the_scope",
        'LONG = ("long_prefill", "apc_long_prefill")',
        'LONG = ("long_prefill",)',
        "the verdict of the APC long path becomes an INCONCLUSIVE",
        ("long42",),
        "apc_long_prefill",
        "verdict",
    ),
    (
        "the_T_is_looked_up_for_the_wrong_count",
        "T = T_BY_N.get(len(texts))",
        "T = T_BY_N.get(len(texts) + 1)",
        "a comparison whose text count section 4 does not name loses its upper bound and turns "
        "INCONCLUSIVE instead of PASS",
        ("neutral",),
        "decode",
        "verdict",
    ),
    (
        "text_parts_read_as_kinds",
        'p["of"] == "text"',
        'p["of"] == "kind"',
        "the kind parts are skipped instead of the per-text ones, so a kind's clause stops firing: a "
        "kind worse by 82 % stops FAILing, and a kind beyond its cap but under its limit turns from "
        "INCONCLUSIVE to PASS",
        ("kind_over", "kind_below"),
        "decode",
        "verdict",
    ),
    (
        "the_kind_limit_becomes_the_cap",
        "limit = LIMIT[fam]",
        "limit = CAP[fam]",
        "a kind beyond its cap FAILs at any t above the cap itself instead of above 5.4 / 3.5, and the "
        "limit a FAIL or an INCONCLUSIVE quotes becomes 0.5 -- so the kind under the limit turns from "
        "INCONCLUSIVE to FAIL, and the kind far above it says the wrong limit out loud",
        ("kind_below", "kind_over"),
        "decode",
        "verdict",
    ),
    (
        "beyond_needs_both_caps",
        'beyond=loss > CAP[fam] or p["top1"] > CAP_TOP1[fam],',
        'beyond=loss > CAP[fam] and p["top1"] > CAP_TOP1[fam],',
        "a kind past its KLD cap but inside its top-1 cap stops being reported at all",
        ("kind_below",),
        "decode",
        "verdict",
    ),
    (
        "doubled_without_its_t",
        "doubled=r >= DOUBLED and ti > T_CRIT and blocks >= MIN_BLOCKS,",
        "doubled=r >= DOUBLED,",
        "a text that doubled by chance, at a t below 3.5, FAILs the comparison -- and with it the "
        "one-block record, whose clause is not taken by its t but by the count of its blocks",
        ("doubled_low_t", "doubled_one_block"),
        "decode",
        "verdict",
    ),
    (
        "the_blocks_condition_is_dropped",
        "doubled=r >= DOUBLED and ti > T_CRIT and blocks >= MIN_BLOCKS,",
        "doubled=r >= DOUBLED and ti > T_CRIT,",
        "a text of a single block FAILs on its own doubling: one block has one error term, so its t is "
        "that term and the floor, not a spread -- exactly what the lead's answer of 12-28 ruled out",
        ("doubled_one_block",),
        "decode",
        "verdict",
    ),
    (
        "one_block_is_enough_for_clause_four",
        "blocks >= MIN_BLOCKS,",
        "blocks >= 1,",
        "the narrowing is undone by a number instead of by a name: the constant that says two blocks "
        "becomes one, and the one-block record FAILs again",
        ("doubled_one_block",),
        "decode",
        "verdict",
    ),
    (
        "the_texts_error_is_the_paths",
        'se = max(float(t.get("block_se", 0.0)), qstats.SE_FLOOR)',
        'se = kld["se_path"]',
        "every text is judged at the path's error instead of its own: on a decode path, where one text "
        "is one block, this is the degeneracy the 12-27 captures showed (a t of 1e15), and a text that "
        "really did double stops reporting its own t (320 becomes 28)",
        ("doubled_low_t", "doubled"),
        "decode",
        "verdict",
    ),
    (
        "the_smallest_loss_is_not_floored",
        '"least": max(FLOOR, N_NATS / (max(float(cmp["base"]["kld"]), 1e-12) + N_NATS)),',
        '"least": N_NATS / (max(float(cmp["base"]["kld"]), 1e-12) + N_NATS),',
        "a loss the comparison cannot see (0.2 % on a 0.5-nat base) FAILs, because only the N of "
        "section 2 is left to say what is visible",
        ("tiny_big_base",),
        "decode",
        "verdict",
    ),
    (
        "the_top1_floor_is_dropped",
        'if t1["t"] > T_CRIT and t1["mean"] >= FLOOR:',
        'if t1["t"] > T_CRIT:',
        "a top-1 loss under the 0.3 points the rule floors at FAILs on the strength of a t at the "
        "error floor",
        ("top1_floor",),
        "decode",
        "verdict",
    ),
    (
        "the_population_sd",
        "sd = float(x.std(ddof=1)) if n > 1 else 0.0",
        "sd = float(x.std(ddof=0)) if n > 1 else 0.0",
        "every path's t grows by sqrt(n / (n-1)) and a comparison at t 3.48 FAILs",
        ("ddof",),
        "decode",
        "verdict",
    ),
    (
        "the_rows_error_factor_is_ignored",
        "scale = qrule.SE_SCALE.get(path, 1.0)",
        "scale = 1.0",
        "concurrent rows are judged as if the rows of one run did not influence each other: t 3.52 "
        "instead of 2.20, so a PASS FAILs",
        ("rows",),
        "rows",
        "verdict",
    ),
    (
        "the_cross_check_only_looks_one_way",
        'if other != "PASS":',
        'if other != "PASS" and other != "INCONCLUSIVE":',
        "a PASS by text beside an INCONCLUSIVE by blocks is reported as a PASS instead of being sent "
        "to a hand (the second condition of section 4)",
        ("neutral",),
        "decode",
        "verdict",
    ),
    (
        "rule6_claims_to_be_in_force",
        'out["in_force"] = False',
        'out["in_force"] = True',
        "the report claims to be the verdict, which is what the lead forbade on 12-28",
        ("neutral",),
        "decode",
        "report",
    ),
    (
        "the_paths_error_loses_its_floor",
        "se = max(sd / math.sqrt(n), qstats.SE_FLOOR) if n else qstats.SE_FLOOR",
        "se = max(sd / math.sqrt(n), FLOOR) if n else FLOOR",
        "the reported t of a comparison with no spread becomes finite, 16.7 instead of 5e13. The "
        "verdict does not move on this record: section 4's size clause still blocks a loss under the "
        "smallest one the comparison can see, which is the fail-closed half of the same floor",
        ("sd_zero",),
        "decode",
        "figure",
    ),
]

BLOCKS = {"verdict": "INCONCLUSIVE", "reason": "the blocks say nothing about this kind"}


def _source() -> str:
    return Path(qrule6.__file__).read_text()


def _mutant(old: str, new: str) -> types.ModuleType:
    """The edited rule as its own module beside the real one: the same siblings, the same numpy."""
    src = _source()
    assert src.count(old) == 1, (
        f"{old!r} occurs {src.count(old)} times in {qrule6.__file__}"
    )
    mod = types.ModuleType("qrule6_mutant")
    mod.__file__ = qrule6.__file__
    mod.__package__ = "kldcap"
    exec(compile(src.replace(old, new), qrule6.__file__, "exec"), mod.__dict__)
    return mod


def _verdict(mod, cmp: dict, path: str, blocks: dict | None) -> tuple:
    """What the rule answers on one record."""
    try:
        j = mod.judge(cmp, path, blocks=blocks)
        return (j.verdict, j.reason, round(j.t, 9), j.cell)
    except Exception as exc:  # a mutant that crashes has moved, loudly
        return ("raised", type(exc).__name__, 0.0, "")


def _figures(mod, cmp: dict, path: str, blocks: dict | None) -> tuple:
    """What the rule measured, and what it claims about itself. ``report`` carries the claim, ``measure``
    the figures; a rule that raises on either has moved."""
    try:
        rep = mod.report(cmp, path, blocks=blocks)
        head = (rep["in_force"], rep["rule"])
        m = mod.measure(cmp, path)
    except Exception as exc:
        return (("raised", type(exc).__name__), ())
    return (
        head,
        (
            m["n"],
            m["T"],
            round(m["least"], 12),
            round(m["kld"]["loss"], 12),
            round(m["kld"]["t"], 6),
            round(m["kld"]["upper"] or -1.0, 12),
            round(m["top1"]["mean"], 12),
            sorted((k, v["over"], v["beyond"]) for k, v in m["kinds"].items()),
            sorted(n for n, x in m["texts"].items() if x["doubled"]),
        ),
    )


def test_every_mutant_matches_the_source_exactly_once():
    """The drift guard: a mutant whose text no longer occurs is not a mutant. H144's mutants died that
    way when the rule moved under them."""
    src = _source()
    for name, old, new, _moves, _on, _path, _kind in MUTANTS:
        assert old != new, name
        assert src.count(old) == 1, f"{name}: {old!r} occurs {src.count(old)} times"


def test_the_rule_as_it_stands_reports_what_each_record_is_for():
    """The figures the mutants are measured against. A mutant that changed nothing would also pass a
    test that never said what "nothing" is, so every record's own verdict and t is pinned here first."""
    r, j, m = RECORDS, qrule6.judge, qrule6.measure
    assert j(r["neutral"], "decode").verdict == "PASS"
    assert j(r["kind_over"], "decode").verdict == "FAIL"
    assert "code: worse by 82 %" in j(r["kind_over"], "decode").reason
    assert round(m(r["kind_over"], "decode")["kinds"]["code"]["kld_t"], 1) == 635.0
    assert round(m(r["kind_over"], "decode")["kld"]["t"], 2) == 3.00
    assert j(r["kind_below"], "decode").verdict == "INCONCLUSIVE"
    assert "below 5.4" in j(r["kind_below"], "decode").reason
    assert round(m(r["kind_below"], "decode")["kinds"]["code"]["kld_t"], 2) == 1.19
    assert j(r["doubled"], "decode").verdict == "FAIL"
    assert "t 320.0" in j(r["doubled"], "decode").reason
    assert "over 8 blocks" in j(r["doubled"], "decode").reason
    # the same record at one block: the doubling is still measured (t 320) and still published, and the
    # clause that would FAIL on it is not taken, so the comparison PASSes
    assert round(m(r["doubled_one_block"], "decode")["texts"]["t03"]["t"], 6) == 320.0
    assert not m(r["doubled_one_block"], "decode")["texts"]["t03"]["doubled"]
    assert j(r["doubled_one_block"], "decode").verdict == "PASS"
    assert j(r["doubled_low_t"], "decode").verdict == "PASS"
    assert round(m(r["doubled_low_t"], "decode")["texts"]["t03"]["t"], 2) == 2.67
    assert j(r["top1_floor"], "decode").verdict == "PASS"
    assert j(r["tiny_big_base"], "decode").verdict == "PASS"
    assert round(m(r["tiny_big_base"], "decode")["least"], 6) == 0.003
    assert j(r["ddof"], "decode").verdict == "PASS"
    assert round(m(r["ddof"], "decode")["kld"]["t"], 2) == 3.48
    assert j(r["rows"], "rows").verdict == "PASS"
    assert round(m(r["rows"], "rows")["kld"]["t"], 2) == 2.20
    assert j(r["long42"], "apc_long_prefill").verdict == "PASS"
    assert m(r["long42"], "apc_long_prefill")["T"] == 2.02
    assert j(r["sd_zero"], "decode").verdict == "FAIL"
    assert j(r["neutral"], "decode", blocks=BLOCKS).verdict == "INCONCLUSIVE"
    # every kind of a pattern has the pattern's mean, which is what makes the kind clauses quiet
    for name in ("ddof", "rows"):
        kinds = m(r[name], r[name]["path"])["kinds"]
        assert len({round(p["kld"], 12) for p in kinds.values()}) == 1, name


def test_every_mutant_moves_what_its_own_line_promises():
    """Each mutant is killed on the record it names, in the part of the report its line names."""
    for name, old, new, _moves, on, path, kind in MUTANTS:
        mod = _mutant(old, new)
        blocks = BLOCKS if name == "the_cross_check_only_looks_one_way" else None
        moved = False
        for key in on:
            cmp = RECORDS[key]
            if kind == "verdict":
                real, mutant = (
                    _verdict(qrule6, cmp, path, blocks),
                    _verdict(mod, cmp, path, blocks),
                )
            elif kind == "report":
                real, mutant = (
                    _figures(qrule6, cmp, path, blocks)[0],
                    _figures(mod, cmp, path, blocks)[0],
                )
            else:
                real, mutant = (
                    _figures(qrule6, cmp, path, blocks),
                    _figures(mod, cmp, path, blocks),
                )
            assert real != mutant, f"{name}: nothing moved on {key}"
            moved = True
        assert moved, f"{name}: no record named"


def test_no_mutant_breaks_the_rule_outside_its_own_subject():
    """The other half of H144's lesson: a mutant that only moves records nobody looked at is not
    killed, it is hidden. Every mutant is run over every record, and the records it moves must be the
    ones it names. One mutant has no local subject -- the T lookup -- and is held to a stronger claim
    instead: it moves every record that a PASS depends on the upper bound for, and only those."""
    for name, old, new, _moves, on, _path, _kind in MUTANTS:
        mod = _mutant(old, new)
        for key, cmp in RECORDS.items():
            real = _verdict(qrule6, cmp, cmp["path"], None)
            mutant = _verdict(mod, cmp, cmp["path"], None)
            if real == mutant:
                continue
            if name == "the_T_is_looked_up_for_the_wrong_count":
                assert real[0] == "PASS" and mutant[0] == "INCONCLUSIVE", (
                    f"{name}: {key} {real[0]}"
                )
                continue
            assert key in on, (
                f"{name} also moves {key} ({real[0]} -> {mutant[0]}): name it, or drop it"
            )
