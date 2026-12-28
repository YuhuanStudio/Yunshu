"""How the handover cell (``qhand.py``) is judged: like every path, and request by request.

A state another owner changed is not arithmetic noise. It ruins the requests that got it and leaves the others alone: with the SPEC-67 defect two of eight replies lay 3 and 4 nats
from the exact result instead of 0.006 and 0.016, and the mean over all eight had an error as large as itself, so the rule of the other paths could only say INCONCLUSIVE.
So every request is also held against the same tokens of the arm's own cold run (``broken``)."""

from __future__ import annotations

from pathlib import Path

from . import qhand, qjudge, qplan, qrule, qstats

SE_SCALE = {
    "hand_serve": 1.6
}  # concurrent rows, as ``qrule.SE_SCALE`` has it for ``rows``
MARGIN = {"prefill": (0.10, 0.010), "decode": (0.25, 0.020)}
# a request is broken when its mean KLD is this much above its cold run, and this many times it. Sound requests of Qwen4-35B-A3B (12-24, 20 of them) were at most
# 0.005 nats and 1.3 times above; the two broken ones 3 and 4 nats
BROKEN_NATS, BROKEN_TIMES = 0.05, 3.0


def _within(cmp: dict, path: str) -> qrule.Judged:
    scale = SE_SCALE.get(path, 1.0)
    for x in cmp["cells"].values():
        x["se"] = max(x["se"] * scale, qstats.SE_FLOOR)
        x["t"] = x["diff"] / x["se"]
    if cmp["cells"]:
        cmp["tmax"] = max(x["t"] for x in cmp["cells"].values())
    return qrule.judge(
        cmp,
        "handover",
        margin=MARGIN["prefill" if path.endswith("prefill") else "decode"],
    )


def _cold(arm: Path, recs: dict[str, dict]) -> dict[str, dict]:
    """The same positions of the arm's own cold run, under the requests' names."""
    whole = qjudge.load_path(arm, "id", "hand_cold")
    out = {}
    for wid, rec in recs.items():
        w = whole[qplan.ref_wid(wid)]
        at = rec["pos"] - w["pos"][0]
        out[wid] = {k: v[at] for k, v in w.items()}
    return out


def broken(ref, arm: Path, path: str) -> dict[str, tuple[float, float]]:
    """The requests of ``path`` whose state was not theirs: name -> (mean KLD, mean KLD of the same tokens cold)."""
    recs = qjudge.load_path(arm, "id", path)
    cold = _cold(arm, recs)
    out = {}
    for wid in recs:
        got, own = (
            float(qjudge.scores(ref, {wid: r[wid]}).kld.mean()) for r in (recs, cold)
        )
        if got - own > BROKEN_NATS and got > BROKEN_TIMES * own:
            out[wid] = (got, own)
    return out


def _named(found: dict[str, tuple[float, float]]) -> str:
    return ", ".join(
        f"{w} {got:.2f} nats (cold {own:.4f})" for w, (got, own) in found.items()
    )


def against(
    ref, base: Path, cand: Path, boot: int = qstats.BOOT
) -> dict[str, tuple[dict, qrule.Judged]]:
    """The candidate against the base; both arguments are ``qhand.beside`` directories."""
    out = {}
    for path in qhand.PATHS:
        x, y = (
            qjudge.scores(ref, qjudge.load_path(d, "id", path)) for d in (base, cand)
        )
        # qjudge.common is the one rule: at least SHARED of the *smaller* arm. Each arm scores
        # [where its own checkpoint was restored, the end of the same prompt], so the spans differ by
        # how much was restored and the ratio against the larger one says nothing (q149full: 1324 of
        # 5420, all of the base's, refused a path whose text was the same). The spans are named so a
        # reader sees the asymmetry instead of a fraction of it.
        spans = (len(x), len(y))
        try:
            x, y = qjudge.common(x, y)
        except qjudge.RecordError as why:
            raise qjudge.RecordError(
                f"{path}: {why} (base scored {spans[0]}, candidate {spans[1]})"
            ) from None
        cmp = qjudge.compare_scores(x, y, boot=boot)
        judged = _within(cmp, path)
        new = {
            w: v
            for w, v in broken(ref, cand, path).items()
            if w not in broken(ref, base, path)
        }
        if new:
            judged.verdict, judged.reason = (
                "FAIL",
                f"state of another request: {_named(new)}",
            )
        out[path] = (cmp, judged)
    return out


def alone(
    ref, arm: Path, boot: int = qstats.BOOT
) -> dict[str, tuple[dict, qrule.Judged]]:
    """One arm against itself: the tokens behind a handover against the same tokens in one cold prefill."""
    out = {}
    for path in qhand.PATHS:
        recs = qjudge.load_path(arm, "id", path)
        x, y = qjudge.scores(ref, _cold(arm, recs)), qjudge.scores(ref, recs)
        cmp = qjudge.compare_scores(*qjudge.common(x, y), boot=boot)
        judged = _within(cmp, path)
        found = broken(ref, arm, path)
        if found:
            judged.verdict, judged.reason = (
                "FAIL",
                f"state of another request: {_named(found)}",
            )
        out[f"{path}:cold"] = (cmp, judged)
    return out
