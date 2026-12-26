"""The short conversations of the quality gate: does a restored prompt answer like the same prompt computed in one span?

The other cache paths restore 832 tokens or more of plain text and then compute about 1,000 more. An everyday turn is the opposite: a system prompt or a
tool list, one more message, and 1 to 300 tokens computed behind the cut. B-522 lived there: a prompt computed in two spans gave another first token than in one
span, in every version, and every verdict was a PASS, because a verdict compares two versions and both had it.

So these paths are judged twice:

* candidate against base, like every path (``short_cold``, ``short_restore``, ``short_turn``, ``short_decode``);
* the same on the first token of each answer alone (``<path>:answer``): damage there hardly shows in a mean over the tokens behind the cut (H75 G1);
* each arm against ITSELF: what the server computed behind a cut against what it computed in one span, both against the fp32 reference
  (``consistency``). A standing defect shows here, whatever the base does.

What is asked, and of which servers: ``qask``. Its source is the fingerprint of the captures; this file only judges them and can change freely.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import metrics, qbusy, qjudge, qplan, qrule, qstats
from .qask import CONVERSATIONS, RECORDED

PATHS = (
    "short_cold",
    "short_restore",
    "short_turn",
    "short_decode",
    "short_reject",
    "short_busy",
)
WARM = ("short_restore", "short_turn")
# what the 95 % limit of a restore's own loss must stay under: over the tokens behind the cut, and on the first token of the answer
MARGIN_SPAN = (0.25, 0.020)
# From the calibration of 2026-12-24: an arm whose every prompt moved by rounding alone excludes a loss above 13 to 21 % and 4.4 to 6.8 points. First and second choice swapped in 5 %
# of the answers pass 1 of 120 simulated draws at these limits, and 8 of 120 at the former 50 % / 5 points
MARGIN_ANSWER = (0.25, 0.070)
UNSTABLE = 0.02  # nats: about the distance of the served engine from the teacher on the other paths
MIN_ANSWERS = 60
# the spread between two captures of one commit over the bootstrap error, as ``qrule.SE_SCALE`` has it for ``rows``: which step the concurrent rows join varies.
# Taken over from ``rows`` until ``--paths short --calibrate`` (the base twice) says more
SE_SCALE = {"short_reject": 1.6, "short_busy": 1.6}


# ---- judging -----------------------------------------------------------------------------------------------------------------------


def records(arm: Path, path: str) -> dict[str, dict]:
    if path == "short_reject":
        return qjudge.load_path(arm, "id", "short_reject_decode")
    if path == "short_busy":
        return {
            f"{wid}{group}": rec
            for group in qbusy.GROUPS
            for wid, rec in qjudge.load_path(
                qbusy.beside(arm), "id", qbusy.RECORDED[group][0]
            ).items()
        }
    if path != "short_decode":
        return qjudge.load_path(arm, "id", path)
    out = {}
    for _, decode in (r for r in RECORDED.values() if len(r) == 2):
        for wid, rec in qjudge.load_path(arm, "id", decode).items():
            # one conversation decoded cold, continued and repeated: three records of the same positions
            out[f"{wid}{decode}"] = rec
    return out


def pair(ref, a: dict[str, dict], b: dict[str, dict]):
    """The scores of two arms' records over the positions both hold."""
    shared = set(a) & set(b)
    if not shared:
        return None
    x, y = (qjudge.scores(ref, {w: r[w] for w in shared}) for r in (a, b))
    x, y = qjudge.common(x, y)
    for s in (
        x,
        y,
    ):  # the bootstrap resamples conversations: their turns and paths share text
        assert s.text is not None
        s.block = s.text // qjudge.TEXT_STRIDE
    return x, y


def answers(
    ref,
    cold: dict[str, dict],
    warm: dict[str, dict],
    boot: int,
    skip: frozenset | set = frozenset(),
) -> dict:
    """The first token of every answer: the distribution at the prompt's last position, warm against cold. Clusters are conversations. Also the plain
    distance between the two (``between``), which needs no reference."""
    rows, left_out = [], 0
    for wid in sorted(set(cold) & set(warm)):
        r = ref[qplan.ref_wid(wid)]
        a, b = (_last(x[wid]) for x in (cold, warm))
        if a[0] != b[0]:
            raise qjudge.RecordError(f"{wid}: the two runs end at different positions")
        if f"{qplan.ref_wid(wid)}:{a[0]}" in skip:
            left_out += 1
            continue
        at = np.array([a[0]])
        truth = metrics.Window(r.ids[at], r.lp[at], r.next_lp[at], r.tokens[at])
        rows.append(
            (
                qplan.ref_wid(wid),
                metrics.kld_per_position(truth, a[1])[0],
                metrics.kld_per_position(truth, b[1])[0],
                metrics.kld_per_position(a[1], b[1])[0],
                r.ids[at[0], 0] == a[1].ids[0, 0],
                r.ids[at[0], 0] == b[1].ids[0, 0],
            )
        )
    if not rows:
        if not left_out:
            raise qjudge.RecordError("no prompt was computed both ways")
        return dict(
            identical=False, cells={}, tmax=float("nan"), tokens=0, left_out=left_out
        )
    names, inverse = np.unique([r[0] for r in rows], return_inverse=True)
    v = np.array([r[1:] for r in rows], dtype=np.float64)
    diff = np.stack([v[:, 1] - v[:, 0], v[:, 3] - v[:, 4]], axis=1)
    sums = np.stack([np.bincount(inverse, diff[:, j]) for j in range(2)])
    count = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(20261223)
    pick = rng.integers(0, len(names), size=(max(boot, 200), len(names)))
    reps = sums[:, pick].sum(axis=2) / count[pick].sum(axis=1)
    cells = {}
    for j, name in enumerate(("kld", "top1")):
        d, se = (
            float(diff[:, j].mean()),
            max(float(reps[j].std(ddof=1)), qstats.SE_FLOOR),
        )
        cells[name] = dict(diff=d, se=se, t=d / se, n=len(rows))
    return few_texts(
        dict(
            identical=bool((v[:, 2] == 0).all()),
            cells=cells,
            tmax=0.0,
            tokens=len(rows),
            left_out=left_out,
            base=dict(kld=float(v[:, 0].mean()), top1=float(v[:, 3].mean())),
            cand=dict(kld=float(v[:, 1].mean()), top1=float(v[:, 4].mean())),
            between=dict(
                median=float(np.median(v[:, 2])),
                mean=float(v[:, 2].mean()),
                max=float(v[:, 2].max()),
            ),
        )
    )


def _last(rec: dict):
    i = int(np.argmax(rec["pos"]))
    at = slice(i, i + 1)
    return int(rec["pos"][i]), metrics.Window(
        rec["ids"][at], rec["lp"][at], rec["next_lp"][at], rec["tokens"][at]
    )


def few_texts(cmp: dict, path: str = "") -> dict:
    """The rule's threshold is a normal one; an error estimated from 96 conversations (48 of one kind) has Student's tails. Widening the error by the ratio of
    the two quantiles keeps the false-FAIL rate of the other paths, and it makes the margin harder to meet, not easier.
    ``SE_SCALE`` widens it further where concurrent rows join at another step in every run."""
    for name, x in cmp["cells"].items():
        x["se"] *= SE_SCALE.get(path, 1.0)
        x["se"] *= widen(CONVERSATIONS // (2 if "[" in name else 1) - 1)
        # no change in a cell is an error of 0 (``qstats.compare`` has the same floor)
        x["se"] = max(x["se"], qstats.SE_FLOOR)
        x["t"] = x["diff"] / x["se"]
    if cmp["cells"]:
        cmp["tmax"] = max(x["t"] for x in cmp["cells"].values())
    return cmp


def widen(df: int, z: float = qrule.C) -> float:
    """Student's quantile over the normal one at the tail probability of ``z`` (Cornish-Fisher, two terms)."""
    return 1 + (z**2 + 1) / (4 * df) + (5 * z**4 + 16 * z**2 + 3) / (96 * df**2)


def first_token(cmp: dict) -> qrule.Judged:
    """The rule for the first token of the answers: enough prompts must be left whose answer the model itself fixes."""
    if cmp["tokens"] < MIN_ANSWERS and not cmp["identical"]:
        return qrule.Judged(
            "INCONCLUSIVE",
            f"only {cmp['tokens']} prompts whose first answer token exact float32 fixes ({cmp['left_out']} left out)",
        )
    return within(cmp, MARGIN_ANSWER)


def within(cmp: dict, margin: tuple[float, float]) -> qrule.Judged:
    """The gate's rule with this suite's own margins."""
    return qrule.judge(cmp, "short", margin=margin)


def consistency(
    ref, arm: Path, boot: int = qstats.BOOT, skip: frozenset | set = frozenset()
) -> dict[str, tuple[dict, qrule.Judged]]:
    """One arm against itself: ``<path>:span`` over all tokens computed behind the cut, ``<path>:answer`` on the first token of the answer."""
    cold = records(arm, "short_cold")
    out = {}
    for path in WARM:
        warm = records(arm, path)
        both = pair(ref, cold, warm)
        if both is None:
            raise qjudge.RecordError(f"{path}: no prompt was computed both ways")
        cmp = few_texts(qjudge.compare_scores(*both, boot=boot), path)
        out[f"{path}:span"] = (cmp, within(cmp, MARGIN_SPAN))
        first = answers(ref, cold, warm, boot, skip)
        out[f"{path}:answer"] = (first, first_token(first))
    # the same tokens decoded alone and one by one, against: behind windows that lost a part of their draft; on the busy server
    alone = qjudge.load_path(arm, "id", "short_cold_decode")
    for path, plain in (
        ("short_reject", alone),
        ("short_busy", {f"{w}{g}": r for w, r in alone.items() for g in qbusy.GROUPS}),
    ):
        both = pair(ref, plain, records(arm, path))
        if both is None:
            raise qjudge.RecordError(f"{path}: no reply was decoded both ways")
        cmp = few_texts(qjudge.compare_scores(*both, boot=boot), path)
        out[f"{path}:decode"] = (cmp, within(cmp, MARGIN_SPAN))
    return out


def against(
    ref,
    base: Path,
    cand: Path,
    boot: int = qstats.BOOT,
    skip: frozenset | set = frozenset(),
) -> dict[str, tuple[dict, qrule.Judged]]:
    """The candidate against the base on every short path."""
    out = {}
    for path in PATHS:
        b, c = records(base, path), records(cand, path)
        both = pair(ref, b, c)
        if both is None:
            raise qjudge.RecordError(f"{path}: no records of both arms")
        if set(b) != set(c):
            raise qjudge.RecordError(
                f"{path}: {len(set(b) ^ set(c))} prompts have a record of one arm only"
            )
        cmp = few_texts(qjudge.compare_scores(*both, boot=boot), path)
        out[path] = (cmp, within(cmp, MARGIN_SPAN))
    # the first token of the answer on its own: a restore that ruins it in 5 % of the prompts hardly shows among the tokens behind the cut
    for path in ("short_cold", *WARM):
        first = answers(ref, records(base, path), records(cand, path), boot, skip)
        out[f"{path}:answer"] = (first, first_token(first))
    return out


def last_tokens(ref, teacher: Path, path: str) -> dict[str, float]:
    """KL between the teacher's window and another run of it by the teacher (``nudge``: every input embedding moved by one float32 unit; ``split``: in two
    spans), at the last position of each prompt."""
    out = {}
    for wid, rec in qjudge.load_path(teacher, "id", path).items():
        r = ref[qplan.ref_wid(wid)]
        for i, at in enumerate(rec["pos"]):
            p, q = np.array([at]), slice(i, i + 1)
            other = metrics.Window(rec["ids"][q], rec["lp"][q], rec["next_lp"][q], rec["tokens"][q])  # fmt: skip
            truth = metrics.Window(r.ids[p], r.lp[p], r.next_lp[p], r.tokens[p])
            out[f"{qplan.ref_wid(wid)}:{int(at)}"] = float(
                metrics.kld_per_position(truth, other)[0]
            )
    return out


def unstable(ref, teacher: Path) -> set[str]:
    """The prompts whose answer the model itself does not fix: one unit in the last place of the input moves exact float32 by more than ``UNSTABLE``. No arithmetic is
    right there, so nobody is judged by them. They are few (16 of 288 on Qwen4-35B-A3B oQ4e)."""
    return {k for k, kl in last_tokens(ref, teacher, "nudge").items() if kl > UNSTABLE}
