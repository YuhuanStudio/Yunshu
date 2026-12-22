"""The verdict rule of the quality gate (CPU, numpy): when a comparison FAILs, when it PASSes, and when it says nothing.

A comparison (``qstats.compare``) gives every cell a difference, a bootstrap SE and ``t = difference / SE``.

FAIL         some cell got worse by ``t > C`` AND by at least ``FLOOR``. The floor is needed because ``t`` has no size: an arm that moves 0.5 % of
             the tokens by 1e-8 nats still has cells at t = 4.
PASS         no cell fails, and the data exclude a loss worth caring about: the upper 95 % limit of the loss in mean KLD and in top-1 agreement is
             under the path's margin (``MARGIN``), and, over all decode paths that differ taken together, under the pooled margin.
INCONCLUSIVE anything else: "no significant loss seen" from too few tokens is not a PASS.

Where the numbers come from (Qwen4-35B-A3B, stored captures, ``docs/guides/VERIFICATION.md``):

* ``C`` = 3.5. A family of about 110 cells at a 5 % false-FAIL rate needs 3.3 for normal cells. Measured on 420 ordered pairs of 21 neutral arms per
  path, with the floor, the share of pairs above 3.5 is at most about 2 % on any path. The former critical value was ``c0 x loo_inflation``, the largest t of the
  neutral pairs times a factor computed from that same largest pair: one ``rows`` capture counted twice, 4.81 x 1.79 = 8.63, for every path.
* ``SE_SCALE``: which decode step the concurrent rows join varies from run to run. 101 captures that agree bit for bit on every other path hold 50
  different ``rows`` records, two source trees captured twice among them. The spread of their differences is up to 1.6 times the bootstrap SE.
* ``MARGIN`` is a decision, not a measurement: what a PASS promises. The engine control ``c-layer`` (one layer's scales rounded to 3 mantissa bits), a
  loss nobody would ship, costs 22 to 43 % KLD and 0.3 to 1.4 top-1 points.

Every verdict carries its own positive control (``positive_controls``): the base's records with their logits scaled by 0.985 and 0.97, computed from the
stored top-K. If the rule does not FAIL them, the verdict is INCONCLUSIVE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import qjudge, qstats

VERSION = "2"
C = 3.5
FLOOR = 0.003  # of the path's mean KLD (nats); see ``size`` for the other cells
Z_UPPER = 1.645  # one-sided 95 %
Z_POWER = 0.84  # 80 % power
SE_SCALE = {"rows": 1.6, "apc_shared_decode": 1.6}
MARGIN = {  # kind of path -> (share of the path's KLD, top-1 agreement) a PASS excludes losing
    "prefill": (0.10, 0.010),
    "decode": (0.25, 0.020),
    "rows": (0.15, 0.015),
    "pooled": (0.10, 0.010),
}
POOLED = "decode_pooled"
CONTROLS = {
    "logits x 0.985": (0.985, 1),
    "logits x 0.97": (0.97, 3),
}  # scale, paths that must FAIL


def kind(path: str) -> str:
    if path == POOLED:
        return "pooled"
    if path in SE_SCALE:
        return "rows"
    return "prefill" if path == "chunk" or path.endswith("prefill") else "decode"


def size(cell: str, diff: float, kld: float) -> float:
    """A cell's difference as a share: of the path's mean KLD (KLD and regret, both nats), of 5 points of top-1 agreement (about the
    disagreement the served checkpoint has anyway), of the nominal rate of an exceedance cell."""
    if cell.startswith("top1"):
        return diff / 0.05
    if cell.endswith("_p99"):
        return diff / 0.01
    if cell.endswith("_p999"):
        return diff / 0.001
    return diff / max(kld, 1e-12)


@dataclass
class Judged:
    verdict: str
    reason: str = ""
    t: float = 0.0  # the largest t of a cell above the floor, SE scaled
    cell: str = ""
    upper: tuple[float, float] | None = (
        None  # 95 % upper limit of the loss: share of KLD, top-1
    )
    detects: tuple[float, float] | None = (
        None  # smallest loss this comparison FAILs 4 times in 5
    )

    def doc(self) -> dict:
        return dict(self.__dict__)


def judge(cmp: dict, path: str) -> Judged:
    """One path's comparison under the rule."""
    if cmp["identical"]:
        return Judged("PASS", upper=(0.0, 0.0), detects=(0.0, 0.0))
    if not cmp["cells"] or cmp["tmax"] != cmp["tmax"]:
        return Judged("INCONCLUSIVE", "too few tokens for any cell")
    scale, kld = SE_SCALE.get(path, 1.0), max(cmp["base"]["kld"], 1e-12)
    worst, cell = 0.0, ""
    for name, x in cmp["cells"].items():
        t = x["t"] / scale
        if t > worst and size(name, x["diff"], kld) >= FLOOR:
            worst, cell = t, name
    k, t1 = cmp["cells"].get("kld"), cmp["cells"].get("top1")
    if k is None or t1 is None:
        return Judged(
            "FAIL" if worst > C else "INCONCLUSIVE",
            "too few tokens for the mean KLD and top-1 cells",
            worst,
            cell,
        )
    se = (k["se"] * scale / kld, t1["se"] * scale)
    upper = (k["diff"] / kld + Z_UPPER * se[0], t1["diff"] + Z_UPPER * se[1])
    out = Judged("PASS", "", worst, cell, upper, tuple((C + Z_POWER) * s for s in se))
    margin = MARGIN[kind(path)]
    if worst > C:
        x = cmp["cells"][cell]
        out.verdict = "FAIL"
        out.reason = f"{cell} worse by {100 * size(cell, x['diff'], kld):.1f} %"
    elif upper[0] > margin[0] or upper[1] > margin[1]:
        out.verdict = "INCONCLUSIVE"
        out.reason = (
            f"a loss of up to {100 * upper[0]:.0f} % KLD / {100 * upper[1]:.1f} points top-1 is not excluded"
            f" (margin {100 * margin[0]:.0f} % / {100 * margin[1]:.1f})"
        )
    return out


def pooled(
    pairs: dict[str, tuple[qstats.ArmScores, qstats.ArmScores]],
    boot: int = qstats.BOOT,
) -> dict | None:
    """One comparison over every single-row decode path that differs (``pairs``: path -> base, candidate). The paths score the same texts, often the
    same positions, so a bootstrap block is a stretch of TEXT with all its paths, not a stretch of one path. None when nothing differs."""
    parts = []
    for path, (b, c) in pairs.items():
        if kind(path) == "decode":
            b, c = qjudge.align(b, c)
            if not b.identical(c):
                parts.append((b, c))
    if not parts:
        return None

    def join(i: int) -> qstats.ArmScores:
        s = [p[i] for p in parts]
        return qstats.ArmScores(
            np.concatenate([x.kld for x in s]),
            np.concatenate([x.reg for x in s]),
            np.concatenate([x.top1 for x in s]),
            np.concatenate([x.text for x in s]),
            np.concatenate([x.stratum for x in s]),
        )

    b, c = join(0), join(1)
    out = qstats.compare(b, c, qjudge.STRATA, boot=boot)
    for name, x in (("base", b), ("cand", c)):
        out[name] = dict(
            kld=float(x.kld.mean()), top1=float(x.top1.mean()), nll=float(x.reg.mean())
        )
    return out


# ---- the positive control of every verdict ------------------------------------------------------------------------------------------


def scale_record(rec: dict, s: float) -> dict:
    """The record the same forward would have left with its logits multiplied by ``s``. The K listed log-probabilities scale exactly; the rest of the
    vocabulary enters only through its mass (under 3 % on these texts), taken at a little below the K-th probability. Against captured controls the
    result is slightly weaker (t 4.4 for 5.6 on long_prefill), so a rule that fails it fails the real one."""
    lp = rec["lp"].astype(np.float64)
    rest = np.clip(1.0 - np.exp(lp).sum(axis=1), 0.0, None)
    norm = np.log(
        np.exp(s * lp).sum(axis=1) + rest * np.exp((s - 1.0) * (lp[:, -1] - 2.0))
    )
    return {
        **rec,
        "lp": (s * lp - norm[:, None]).astype(np.float32),
        "next_lp": (s * rec["next_lp"] - norm).astype(np.float32),
    }


def positive_controls(ref, base_dir: Path, boot: int = qstats.BOOT) -> dict[str, dict]:
    """{control: which prefill-type paths FAIL, and whether that is enough}, on the base's own records."""
    paths = {}
    for p in ("long_prefill", "prefill", "chunk"):
        recs = qjudge.load_path(base_dir, "id", p)
        if recs:
            paths[p] = (recs, qjudge.scores(ref, recs))
    out = {}
    for name, (s, need) in CONTROLS.items():
        failed = [
            p
            for p, (recs, base) in paths.items()
            if judge(
                qjudge.compare_scores(
                    base,
                    qjudge.scores(
                        ref, {w: scale_record(r, s) for w, r in recs.items()}
                    ),
                    boot=boot,
                ),
                p,
            ).verdict
            == "FAIL"
        ]
        out[name] = dict(failed=failed, need=need, ok=len(failed) >= need)
    return out


# ---- does the rule hold on a model --------------------------------------------------------------------------------------------------


def noise_check(comparisons: dict[str, dict[str, dict]]) -> dict:
    """Whether arithmetic-only variants of the base behave as the rule assumes on this model. ``comparisons``: neutral arm -> path -> comparison with
    the base. No arm may FAIL, and at least one must really perturb the model (move half the tokens of most paths): variants that move a handful of
    tokens by 1e-8 nats prove nothing about noise."""
    arms, failed, moving = {}, [], []
    for arm, per in comparisons.items():
        verdicts = {p: judge(c, p) for p, c in per.items()}
        failed += [
            f"{arm}/{p}: t {j.t:.1f} {j.reason}"
            for p, j in verdicts.items()
            if j.verdict == "FAIL"
        ]
        moved = [c["moved"] for c in per.values()]
        if moved and np.median(moved) >= 0.5:
            moving.append(arm)
        arms[arm] = dict(
            moved=float(np.median(moved)) if moved else 0.0,
            paths={p: j.doc() for p, j in verdicts.items()},
        )
    return dict(
        rule=VERSION,
        ok=not failed and bool(moving),
        failed=failed,
        perturbing=moving,
        arms=arms,
    )


def main(argv=None) -> int:
    """Check the rule on captures that are already stored (no GPU), and write the file the gate asks for."""
    import argparse
    import json
    import time

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--model", required=True, help="the name the file is for")
    p.add_argument("--corpus", required=True)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument(
        "--arm", action="append", required=True, help="NAME=DIR of a neutral arm"
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    ref = qjudge.load_ref(a.ref)
    base = {q: qjudge.arm_scores(ref, a.base, "id", q) for q in qjudge.PATHS}
    per: dict[str, dict[str, dict]] = {}
    for item in a.arm:
        name, _, d = item.partition("=")
        for q, b in base.items():
            c = qjudge.arm_scores(ref, Path(d), "id", q)
            if b is not None and c is not None:
                per.setdefault(name, {})[q] = qjudge.compare_scores(b, c)
    doc = dict(
        model=a.model,
        corpus=a.corpus,
        base=a.base.name,
        stored={k: v for k, v in (x.split("=", 1) for x in a.arm)},
        at=time.strftime("%Y-%m-%d %H:%M:%S"),
        **noise_check(per),
    )
    a.out.write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in ("ok", "failed", "perturbing")}))
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
