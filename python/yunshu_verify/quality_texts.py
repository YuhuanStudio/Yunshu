"""The twelve long texts of ``yunshu-verify quality`` (``scripts/kldcap/qlong.py``): ``--paths texts --calibrate`` captures the base and the named neutral arms on them."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING

from . import quality_teacher

if TYPE_CHECKING:
    from .quality import ArmSpec, Ctx


def calibrate(a, ctx: Ctx, base: ArmSpec, arms: list[ArmSpec]) -> int:
    from kldcap import qjudge, qlong

    from . import quality

    root = quality_teacher.ensure(ctx, "texts")
    for spec in (base, *arms):
        out = qlong.beside(spec.dir(ctx)) / qlong.SERVER
        if not quality._done(out, qlong.SERVER, "0of1", ("id",), qlong.GROUPS):
            quality.submit_once(
                ctx,
                f"{ctx.label}-{spec.name}-{qlong.SERVER}-{out.parent.name[:6]}-{ctx.model.name}"[
                    :60
                ],
                f"{spec.name}/{qlong.SERVER}",
                quality._argv(ctx, spec, qlong.SERVER, out, []),
                ctx.timeout,
            )
    if ctx.jobs and a.no_wait:
        print(f"PENDING: {len(ctx.jobs)} jobs queued: " + " ".join(ctx.jobs))
        return quality.EXIT["PENDING"]
    where = {s.name: qlong.beside(s.dir(ctx)) for s in (base, *arms)}
    bad = (
        quality.collect(ctx)
        or quality.capture_health(ctx.gq, [root, *where.values()])[0]
    )
    if bad:
        print("INCONCLUSIVE: " + "; ".join(bad))
        return quality.EXIT["INCONCLUSIVE"]
    ref = qjudge.load_ref(root)
    doc = {s.name: qlong.by_text(ref, where["base"], where[s.name]) for s in arms}
    print(
        f"twelve long texts, one value per text  model={ctx.model.name}  base={a.base}"
    )
    print(
        f"REAL LOSS: mean at least {100 * qlong.LOSS:.1f} % and t at least {qlong.T_LOSS}; NO LOSS: the 95 % range lies below {100 * qlong.LOSS:.1f} %"
    )
    for name, x in doc.items():
        print(
            f"  {name:14} mean {100 * x['mean']:+5.2f} %  spread {100 * x['spread']:4.1f} %  t {x['t']:+5.2f}  95 % range {100 * x['low']:+5.2f} .. {100 * x['high']:+5.2f} %  {x['finding']}"
        )
        print(
            "     "
            + "  ".join(f"{t[-2:]} {100 * v:+.1f}" for t, v in x["texts"].items())
        )
    out_file = quality.ROOT / "results" / f"texts-{base.key(ctx)}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps(
            dict(
                model=ctx.model.name,
                base=a.base,
                at=time.strftime("%Y-%m-%d %H:%M:%S"),
                arms=doc,
            ),
            indent=1,
        )
    )
    return 0
