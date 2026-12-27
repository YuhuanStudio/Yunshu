"""The long texts of ``yunshu-verify quality`` (``scripts/kldcap/qlong.py``): their captures, and ``long_prefill`` judged by text over them and the two long windows."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from . import quality_teacher

if TYPE_CHECKING:
    from .quality import ArmSpec, Ctx

JUDGED = "long_prefill"


def wanted(ctx: Ctx, only: tuple) -> bool:
    return not ctx.older_ref and (not only or "long" in only)


def ensure(ctx: Ctx, arms: list[ArmSpec]) -> Path:
    """Submit what is missing; the teacher's records of the texts."""
    from kldcap import qlong

    from . import quality

    for spec in arms:
        out = qlong.beside(spec.dir(ctx)) / qlong.SERVER
        if quality._done(out, qlong.SERVER, "0of1", ("id",), qlong.GROUPS):
            continue
        label = f"{ctx.label}-{spec.name}-{qlong.SERVER}-{out.parent.name[:6]}-{ctx.model.name}"
        quality.submit_once(
            ctx,
            label[:60],
            f"{spec.name}/{qlong.SERVER}",
            quality._argv(ctx, spec, qlong.SERVER, out, []),
            ctx.timeout,
        )
    return quality_teacher.ensure(ctx, "texts")


def reference(ctx: Ctx, only: tuple, texts: Path | None) -> Path | None:
    """The teacher's records of the texts. The long cache server captures them too, so ``--paths apclong`` alone needs them."""
    if texts or ctx.older_ref or "apclong" not in only:
        return texts
    return quality_teacher.ensure(ctx, "texts")


def beside(arm: Path) -> Path:
    from kldcap import qlong

    return Path(qlong.beside(arm))


def judged(dirs: dict[str, Path], arm: str) -> list[str]:
    """The paths judged by text. The long cache server captures the texts with the windows, so a capture without them has no verdict there; an arm that does not
    capture that server at all is the base there."""
    from kldcap import qjudge, qlong

    return [p for p in qlong.JUDGED if p == JUDGED or qjudge.load_path(dirs[arm], "id", p)]  # fmt: skip


def compare(
    ref,
    dirs: dict[str, Path],
    arm: str,
    windows: dict | None,
    path: str = JUDGED,
    shared: bool = False,
) -> dict:
    """``path`` of ``arm`` against the base, by text. ``windows``: the comparison of the two long windows alone, kept beside it."""
    from kldcap import qlong

    mine, base = (qlong.records(dirs[n], path) for n in (arm, "base"))
    out: dict = qlong.compare(ref, base, mine, shared, path)
    return out | {"windows": windows}


def control(ref, base: Path) -> dict[str, dict]:
    """The rule by text must FAIL another first choice on 2 % of the tokens, and must not PASS one that sits only where a single text reaches. (Logits scaled down are no loss on every text: they stay with the block rule.)"""
    from kldcap import qlong, qrule

    recs = qlong.records(base)
    hurt = {w: qrule.flip_top1(r, w) for w, r in recs.items()}
    bad = qrule.judge(qlong.compare(ref, recs, hurt), JUDGED).verdict == "FAIL"
    deep = {
        w: qrule.flip_top1(r, w, behind=qlong.BANDS["above 16K"][0])
        for w, r in recs.items()
    }
    seen = qrule.judge(qlong.compare(ref, recs, deep), JUDGED).verdict != "PASS"
    return {
        name: dict(failed=[JUDGED] if ok else [], need=1, ok=ok)
        for name, ok in ((qlong.FLIPPED, bad), (qlong.DEEP, seen))
    }


def lines(cmp: dict, qrule, path: str = JUDGED) -> list[str]:
    from kldcap import qlong

    j = qrule.judge(cmp, path)
    k = cmp["cells"]["kld"]
    out = [
        f"{path} is judged by text: {len(cmp['texts'])} texts of equal weight, KLD {100 * math.expm1(k['diff']):+.1f} % (t {k['t']:+.2f}), {j.verdict}."
        " Per text: change of the KLD in % / loss of top-1 in points",
        *qlong.lines(cmp),
    ]
    if cmp.get("windows"):
        w = qrule.judge(cmp["windows"], path)
        out.append(
            f"  second condition, the 17K and 65K window alone by blocks: {w.verdict} t {w.t:.2f} {w.reason}"
        )
    return out
