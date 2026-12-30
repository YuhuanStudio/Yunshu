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
* ``long_prefill`` is judged by text (``qlong.compare``, 2026-12-25; forty texts and the two windows since the night of that day): every long text gives one value, log(KLD arm / KLD base) and the change of top-1 agreement, and the
  error is the spread between texts (Student, ``T_TEXTS``). ``C``, ``FLOOR`` and ``MARGIN`` are the same. Two texts and an error taken inside them could not tell a loss of the
  arithmetic from what one text happens to do: ``n-hc-stock`` failed on them (+4.4 %, t 3.7) and is 1.3 % better over the 14.
* ``NATS`` (2026-12-25, before the fresh neutral arms were captured): a share of a KLD of 0.001 is nothing, so a loss of KLD or regret also needs a size. By Pinsker's inequality a
  KLD of d at a token changes the chance of whatever is decided there by at most sqrt(d / 2), and a loss of d on top of any KLD adds at most that. The gate already lets a
  PASS lose 1.0 point of top-1 agreement on a prefill path; the KLD that can cost no more than this 1 point is 2 x 0.01^2 = 0.0002 nats. The same for every model.
* ``CAP`` (2026-12-25, review H124): a mean over 14 texts hides a loss that sits in one kind of text or behind token 16,000, where only one text reaches. So no
  part may be measured worse by more than its cap. The caps are the margins that were there: a kind of text and a position band have the margin of the path, a
  single text that of a decode path, because one text moves more. Beyond the cap and above ``C`` by blocks inside the texts it is a FAIL, else INCONCLUSIVE.
* ``MARGIN`` is a decision, not a measurement: what a PASS promises. The engine control ``c-layer`` (one layer's scales rounded to 3 mantissa bits), a
  loss nobody would ship, costs 22 to 43 % KLD and 0.3 to 1.4 top-1 points.

Every verdict carries its own positive controls (``CONTROLS``), computed from the base's stored records: logits scaled down, and another first choice on 2 %
of the tokens, on the prefill paths and on the decode paths together. If the rule does not FAIL them, the verdict is INCONCLUSIVE.

The scale of the down-scaling control is not a constant. A fixed 0.985 costs 0.4 % KLD on Qwen4-35B-A3B while the floor of its paths is 1.4 to 2.5 %
(``lead/q149full.out``, 12-28; READY-S148), so that control could never FAIL and every verdict on this checkpoint was INCONCLUSIVE for a reason that says
nothing about the change. Each path now takes the first scale of ``CONTROL_SCALES`` whose own KLD cost is at least ``CONTROL_OVER_FLOOR`` times that path's
floor, and that one must FAIL; a path where even the last scale stays under the floor says so and is not a PASS. The control keeps what it was for -- it
shows the comparison could have seen a loss of this size -- and no margin, floor or ``C`` moves."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import qjudge, qlong, qstats

VERSION = "6"
MIN_NEUTRALS = 3  # the existing standalone-calibration requirement (lead, 12-24)
C = 3.5
FLOOR = 0.003  # of the path's mean KLD (nats); see ``size`` for the other cells
NATS = 2 * 0.01**2  # a loss of KLD or regret below it does not count (see above)
Z_UPPER = 1.645  # one-sided 95 %
Z_POWER = 0.84  # 80 % power
T_TEXTS = 2.02  # two-sided 95 % of Student with 41 degrees of freedom: 42 long texts
SE_SCALE = {"rows": 1.6}
MARGIN = {  # kind of path -> (share of the path's KLD, top-1 agreement) a PASS excludes losing
    "prefill": (0.10, 0.010),
    "decode": (0.25, 0.020),
    "rows": (0.15, 0.015),
    "pooled": (0.10, 0.010),
}
CAP = {  # part of ``long_prefill`` -> (KLD, top-1) it may be measured worse by
    "kind": MARGIN["prefill"],
    "band": MARGIN["prefill"],
    "text": MARGIN["decode"],
}
# the release level scores enough tokens to hold every single decode path to the pooled margin (``qlevel``)
RELEASE_MARGIN = {**MARGIN, "decode": MARGIN["pooled"]}
POOLED = "decode_pooled"
PREFILL_CONTROL = ("long_prefill", "prefill", "chunk")
DECODE_CONTROL = (
    "decode",
    "long_decode",
    "spec",
    "long_spec",
    "apc_decode",
    "apc_long_decode",
    "apc_ssd_decode",
)
TOP1_FLIPS = 0.02
# the down-scaling control walks this grid per path and takes the first scale that costs at least
# CONTROL_OVER_FLOOR times the path's floor (see the module docstring). Smallest first: the control asks
# for the loss the comparison is expected to see, not for the largest one.
CONTROL_SCALES = (0.99, 0.985, 0.98, 0.975, 0.97, 0.965, 0.96)
CONTROL_OVER_FLOOR = 1.5
# control -> (kind of path it is judged on, what is done to the base's records, how many paths must FAIL)
CONTROLS: dict[str, tuple] = {
    "logits x 0.97": ("prefill", 0.97, 3),
    "logits x 0.95 on decode": (
        "decode",
        0.95,
        1,
    ),  # about the pooled margin: +10 % KLD
    "top-1 changed on 2 % of prefill": ("prefill", "flip", 3),
    "top-1 changed on 2 % of decode": ("decode", "flip", 1),
}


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

    absolute: dict | None = None  # nats beside percentages, especially near a zero base

    def doc(self) -> dict:
        return dict(self.__dict__)


def judge(
    cmp: dict,
    path: str,
    level: str = "change",
    margin: tuple[float, float] | None = None,
) -> Judged:
    """One path's comparison under the rule, at the margins of a capture level (or at ``margin``)."""
    if cmp["identical"]:
        return Judged("PASS", upper=(0.0, 0.0), detects=(0.0, 0.0))
    if not cmp["cells"] or not np.isfinite(cmp["tmax"]):
        return Judged("INCONCLUSIVE", "too few tokens for any cell")
    by_text = "texts" in cmp  # its KLD cell is a log ratio already
    scale = SE_SCALE.get(path, 1.0)
    kld = 1.0 if by_text else max(cmp["base"]["kld"], 1e-12)
    z = T_TEXTS if by_text else Z_UPPER
    least = NATS / max(cmp["base"]["kld"], 1e-12)  # as a share of the path's KLD
    worst, cell = 0.0, ""
    for name, x in cmp["cells"].items():
        t, loss = x["t"] / scale, size(name, x["diff"], kld)
        if name.split("[")[0] in ("kld", "nll"):  # in nats
            loss = share_of(loss) if by_text and name == "kld" else loss
            floor = max(FLOOR, least)
        else:
            floor = FLOOR
        if t > worst and loss >= floor:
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
    upper = (k["diff"] / kld + z * se[0], t1["diff"] + z * se[1])
    detects = tuple((C + Z_POWER) * s for s in se)
    if by_text:
        upper, detects = ((share_of(x[0]), x[1]) for x in (upper, detects))
    out = Judged("PASS", "", worst, cell, upper, detects)
    out.absolute = dict(
        base_kld=cmp["base"]["kld"],
        kld_change=(share_of(k["diff"]) * cmp["base"]["kld"] if by_text else k["diff"]),
        kld_upper=(
            upper[0] * cmp["base"]["kld"]
            if by_text
            else k["diff"] + z * k["se"] * scale
        ),
        floor=NATS,
    )
    margin = margin or (RELEASE_MARGIN if level == "release" else MARGIN)[kind(path)]
    margin = (max(margin[0], least), margin[1])
    if worst > C:
        x = cmp["cells"][cell]
        out.verdict = "FAIL"
        loss = size(cell, x["diff"], kld)
        if by_text and cell == "kld":
            loss = share_of(loss)
        out.reason = f"{cell} worse by {100 * loss:.1f} %"
        if cell.split("[")[0] in ("kld", "nll"):
            delta = (
                loss * cmp["base"]["kld"] if by_text and cell == "kld" else x["diff"]
            )
            out.reason += f" (change {delta:+.6g} nats; base KLD {cmp['base']['kld']:.6g}; absolute floor {NATS:.6g})"
    elif upper[0] > margin[0] or upper[1] > margin[1]:
        out.verdict = "INCONCLUSIVE"
        out.reason = (
            f"a loss of up to {100 * upper[0]:.0f} % KLD / {100 * upper[1]:.1f} points top-1 is not excluded"
            f" (margin {100 * margin[0]:.0f} % / {100 * margin[1]:.1f})"
        )
    if by_text and out.verdict != "FAIL":
        over = beyond_cap(cmp["parts"])
        if over:
            sure = [why for why, t in over if t > C]
            out.verdict = "FAIL" if sure else "INCONCLUSIVE"
            out.reason = "; ".join(sure or [why for why, _ in over])
    if by_text and out.verdict == "PASS" and cmp.get("windows"):
        # the second condition: the two long windows by blocks. A sound arm can miss it (``n-hc-stock``), so it takes a PASS away and gives no FAIL
        w = judge(cmp["windows"], path, level, margin)
        if w.verdict != "PASS":
            out.verdict = "INCONCLUSIVE"
            out.reason = f"the two rules disagree, read it by hand: PASS by text, {w.verdict} on the 17K and 65K window alone (t {w.t:.1f}, {w.reason})"
    return out


def share_of(log_ratio: float) -> float:
    return float(np.expm1(min(log_ratio, 50.0)))


def beyond_cap(parts: dict[str, dict]) -> list[tuple[str, float]]:
    """(what, t) of every part of ``long_prefill`` measured worse than its cap."""
    out = []
    for name, x in parts.items():
        kld, top1 = CAP[x["of"]]
        kld = max(kld, NATS / x["base"])
        loss = share_of(x["kld"])
        if loss > kld:
            out.append((f"{name}: KLD worse by {100 * loss:.0f} % (cap {100 * kld:.0f})", x["kld_t"]))  # fmt: skip
        if x["top1"] > top1:
            out.append((f"{name}: top-1 worse by {100 * x['top1']:.1f} points (cap {100 * top1:.1f})", x["top1_t"]))  # fmt: skip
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
    out["moved"] = float(np.mean(b.kld != c.kld))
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


def flip_top1(rec: dict, wid: str, share: float = TOP1_FLIPS, behind=0) -> dict:
    """The record with the two most likely tokens exchanged at a random ``share`` of the positions: another first choice, almost the same distribution."""
    rng = np.random.default_rng(int.from_bytes(wid.encode()[-8:], "big"))
    hit = (rng.random(len(rec["pos"])) < share) & (rec["pos"] >= behind)
    ids, lp = rec["ids"].copy(), rec["lp"].copy()
    ids[hit, 0], ids[hit, 1] = rec["ids"][hit, 1], rec["ids"][hit, 0]
    return {**rec, "ids": ids, "lp": lp}


def kld_floor(base) -> float:
    """The floor the rule holds a path's KLD cell to, as the rule holds it: the larger of ``FLOOR`` and the share of the path's KLD that ``NATS`` is."""
    return max(FLOOR, NATS / max(float(base.kld.mean()), 1e-12))


def kld_cost(base, cand) -> float:
    """What one arm costs the path's KLD, in the same share the floor is in: the mean paired difference over the base's own KLD. The ratio of block sums
    ``qstats`` reports for the ``kld`` cell is this mean, so the two agree without a bootstrap."""
    return float((cand.kld - base.kld).mean()) / max(float(base.kld.mean()), 1e-12)


def scaled_control(ref, recs: dict, base, path: str, boot: int) -> dict:
    """The down-scaling control of one path: the first scale of ``CONTROL_SCALES`` that costs at least ``CONTROL_OVER_FLOOR`` times the path's floor, judged.

    The cost of every scale is measured before the one to judge is chosen, and the choice does not depend on the verdict, so a path whose floor no scale
    reaches says so instead of failing quietly (``lead/q149full.out``: a fixed 0.985 cost 0.4 % against a 1.4 % floor). The cost of a scale is the ratio
    of block sums ``qstats`` reports for its ``kld`` cell, so it is measured without a bootstrap; the one scale taken is judged in full."""
    floor = kld_floor(base)
    tried = []
    for s in CONTROL_SCALES:
        hurt = qjudge.scores(ref, {w: scale_record(r, s) for w, r in recs.items()})
        cost = kld_cost(base, hurt)
        tried.append(
            dict(
                scale=s,
                cost=round(cost, 5),
                enough=bool(cost >= CONTROL_OVER_FLOOR * floor),
            )
        )
        if cost >= CONTROL_OVER_FLOOR * floor:
            j = judge(qjudge.compare_scores(base, hurt, boot=boot), path)
            return dict(
                scale=s,
                cost=round(cost, 5),
                floor=round(floor, 5),
                need_over_floor=CONTROL_OVER_FLOOR,
                verdict=j.verdict,
                t=round(j.t, 2),
                reason=j.reason,
                tried=tried,
            )
    return dict(
        scale=None,
        cost=round(tried[-1]["cost"], 5) if tried else None,
        floor=round(floor, 5),
        need_over_floor=CONTROL_OVER_FLOOR,
        verdict="NO SCALE",
        reason=(
            f"even x {CONTROL_SCALES[-1]} costs {100 * tried[-1]['cost']:.2f} % of the KLD, under the "
            f"{CONTROL_OVER_FLOOR} x {100 * floor:.2f} % the control needs on this path"
        ),
        tried=tried,
    )


def positive_controls(ref, base_dir: Path, boot: int = qstats.BOOT) -> dict[str, dict]:
    """{control: which paths FAIL, and whether that is enough}, on the base's own records. The decode controls are judged on the decode paths together,
    where the rule's power for decode lies."""
    held = {}
    for p in (*PREFILL_CONTROL, *DECODE_CONTROL):
        recs = qjudge.load_path(base_dir, "id", p)
        if recs:
            held[p] = (recs, qjudge.scores(ref, recs))
    out = {}
    for name, (where, how, need) in CONTROLS.items():
        pairs = {}
        for p in PREFILL_CONTROL if where == "prefill" else DECODE_CONTROL:
            if p in held:
                recs, base = held[p]
                hurt = {
                    w: flip_top1(r, w) if how == "flip" else scale_record(r, how)
                    for w, r in recs.items()
                }
                pairs[p] = (base, qjudge.scores(ref, hurt))
        if where == "decode":
            cmp = pooled(pairs, boot=boot)
            verdicts = {} if cmp is None else {POOLED: judge(cmp, POOLED)}
        else:
            verdicts = {
                p: judge(qjudge.compare_scores(*x, boot=boot), p)
                for p, x in pairs.items()
            }
        failed = [p for p, j in verdicts.items() if j.verdict == "FAIL"]
        out[name] = dict(failed=failed, need=need, ok=len(failed) >= need)
    paths = {
        p: scaled_control(ref, recs, base, p, boot)
        for p, (recs, base) in held.items()
        if p in PREFILL_CONTROL
    }
    if paths:
        failed = [p for p, x in paths.items() if x["verdict"] == "FAIL"]
        out["logits scaled per path"] = dict(
            paths=paths,
            failed=failed,
            need=len(paths),
            ok=len(failed) == len(paths),
            scales=list(CONTROL_SCALES),
        )
    return out


def control_lines(controls: dict[str, dict]) -> list[str]:
    """Why a positive control did not carry its weight, with the numbers a reader needs. The scaling control names the scale it took, what that cost and
    the floor it had to beat, on every path: without them the line reads as a fault of the change when it is a fault of the checkpoint."""
    out = []
    for name, x in controls.items():
        if x["ok"]:
            continue
        paths = {
            p: one for p, one in (x.get("paths") or {}).items() if p not in x["failed"]
        }
        detail = "".join(
            f"; {p} x {one['scale']} costs {100 * one['cost']:.2f} % against a floor of "
            f"{100 * one['floor']:.2f} %"
            if one.get("scale")
            else f"; {p} {one['reason']}"
            for p, one in sorted(paths.items())
        )
        out.append(
            f"the positive control {name} did not FAIL (on {len(x['failed'])} of the {x['need']} paths "
            f"it must{detail}): this comparison could not see a loss"
        )
    return out


def control_costs(controls: dict[str, dict]) -> list[str]:
    """What each per-path scaling control took and what it cost, one line per path: the scale a reader can reproduce by hand, the KLD it cost, and the
    floor it had to beat. This is the line that says whether the control could have seen anything on this checkpoint (SPEC-165)."""
    out = []
    for name, x in controls.items():
        for p, one in sorted((x.get("paths") or {}).items()):
            need = one["need_over_floor"]
            out.append(
                f"control {name} on {p}: x {one['scale'] if one.get('scale') else 'none of ' + str(list(CONTROL_SCALES))} "
                f"costs {100 * one['cost']:.2f} % of the KLD against a floor of {100 * one['floor']:.2f} % "
                f"(needs {need} x); {one['verdict']}"
                + (f" at t {one['t']}" if one.get("t") is not None else "")
            )
    return out


# ---- the fixed long-term reference ----------------------------------------------------------------------------------------------------


def digest(directory: Path) -> str:
    """The records of an arm directory, as one hash: an anchor that changed is no anchor."""
    h = hashlib.sha256()
    for f in sorted(directory.glob("*/id/*/*.npz")):
        h.update(str(f.relative_to(directory)).encode())
        with np.load(f) as z:
            for k in sorted(z.files):
                h.update(z[k].tobytes())
    return h.hexdigest()[:16]


def since(
    ref, anchor: Path, cand: Path, boot: int = qstats.BOOT
) -> dict[str, tuple[dict, Judged]]:
    """The candidate against a fixed old arm: path -> comparison and verdict, over the positions both scored (another capture level scores more), the
    decode paths together included. Each merge is compared with the one before it, so losses under the detection limit could add up; against an arm that
    does not move they cannot. The paths of ``qlong.JUDGED`` are judged by text, kind and band where both have the long texts."""
    pairs = {}
    for path in qjudge.PATHS:
        a, c = (qjudge.windows_of(d, "id", path) for d in (anchor, cand))
        shared = set(a) & set(c)
        if not a or not c:
            continue  # not captured
        if not shared:
            raise qjudge.RecordError(f"{path}: the anchor scored other windows")
        x, y = (
            qjudge.scores(ref, {w: r for w, r in recs.items() if w in shared})
            for recs in (a, c)
        )
        pairs[path] = qjudge.common(x, y)
    out = {}
    for path, (x, y) in pairs.items():
        cmp = qjudge.compare_scores(x, y, boot=boot)
        if path in qlong.JUDGED:
            a, c = (qlong.records(d, path) for d in (anchor, cand))
            if set(qlong.kinds()) <= set(a) and set(qlong.kinds()) <= set(c):
                try:
                    cmp = qlong.compare(ref, a, c, True, path) | {"windows": cmp}
                except qjudge.RecordError as exc:
                    # one text that was restored too late takes the verdict of this path, not of all
                    out[path] = (cmp, Judged("INCONCLUSIVE", str(exc)))
                    continue
        out[path] = (cmp, judge(cmp, path))
    together = pooled(pairs, boot=boot)
    if together is not None:
        out[POOLED] = (together, judge(together, POOLED))
    return out


# ---- does the rule hold on a model --------------------------------------------------------------------------------------------------


def noise_check(comparisons: dict[str, dict[str, dict]]) -> dict:
    """Whether arithmetic-only variants of the base behave as the rule assumes on this model. ``comparisons``: neutral arm -> path -> comparison with
    the base. No arm may FAIL, and three must really perturb the model (move half the tokens of most paths): variants that move a handful of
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
            undecided=[p for p, j in verdicts.items() if j.verdict == "INCONCLUSIVE"],
            paths={
                p: j.doc() | {"moved": per[p]["moved"]} for p, j in verdicts.items()
            },
        )
    if len(moving) < MIN_NEUTRALS:
        failed.append(
            f"{len(moving)} neutrals move this model; {MIN_NEUTRALS} are needed"
        )
    return dict(
        rule=VERSION,
        ok=not failed,
        failed=failed,
        perturbing=moving,
        arms=arms,
    )


def unreliable(checked: dict, moved: set[str]) -> list[str]:
    """Why verdicts on the paths a candidate moves cannot be relied on (lead, 2026-12-26: a noise check counts for the paths that move, and only for them).
    ``moved``: every path of which a recorded field differs or which was not captured; ``rows`` counts like any other, however far the base lies from itself."""
    if not moved:
        return []
    arms = {n: a for n, a in checked.get("arms", {}).items() if n in checked.get("perturbing", [])}  # fmt: skip
    if not arms:
        return checked.get("failed") or ["no neutral arm perturbs it"]
    out = []
    for path in sorted(moved):
        seen = {n: a["paths"][path] for n, a in checked["arms"].items() if path in a["paths"]}  # fmt: skip
        bad = [f"{n} t {j['t']:.1f} {j['reason']}" for n, j in seen.items() if j["verdict"] == "FAIL"]  # fmt: skip
        if bad:
            out.append(f"{path}: a neutral arm FAILs it ({'; '.join(bad)})")
        elif not set(seen) & set(arms):
            out.append(f"{path}: no neutral arm was judged on it")
        else:
            witnesses = [
                n for n, j in seen.items() if n in arms and j.get("moved", 0.0) >= 0.5
            ]
            if len(witnesses) < MIN_NEUTRALS:
                out.append(
                    f"{path}: {len(witnesses)} neutrals move this path; {MIN_NEUTRALS} are needed (legacy files without per-path movement cannot certify it)"
                )
    return out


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
