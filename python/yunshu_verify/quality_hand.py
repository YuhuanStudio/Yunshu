"""The handover cell of ``yunshu-verify quality`` (``scripts/kldcap/qhand.py``): its capture job and its part of the verdict."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from . import diffrun, quality_teacher

if TYPE_CHECKING:
    from .quality import ArmSpec, Ctx


def beside(arm: Path) -> Path:
    from kldcap import qhand

    where: Path = qhand.beside(arm)
    return where


def ensure(ctx: Ctx, specs: list[ArmSpec]) -> None:
    from kldcap import qhand

    from . import quality

    for spec in specs:
        root = beside(spec.dir(ctx))
        out = root / qhand.SERVER
        if quality._done(out, qhand.SERVER, "0of1", ("id",), qhand.GROUPS):
            continue
        quality.submit_once(
            ctx,
            f"{ctx.label}-{spec.name}-{qhand.SERVER}-{root.name[:6]}-{ctx.model.name}"[
                :60
            ],
            f"{spec.name}/{qhand.SERVER}",
            quality._argv(ctx, spec, qhand.SERVER, out, []),
            ctx.timeout,
        )


def judge(ref: dict, dirs: dict[str, Path], boot: int) -> dict:
    """``dirs``: the arms' main directories. ``paths``: candidate against base; ``self``: each arm against its own cold run."""
    from kldcap import qhand, qhandover, ran

    where = {n: beside(d) for n, d in dirs.items()}

    def rows(got) -> dict:
        return {
            p: dict(verdict=j.verdict, cmp=cmp, reason=j.reason, judged=j.doc())
            for p, (cmp, j) in got.items()
        }

    return dict(
        paths=rows(qhandover.against(ref, where["base"], where["cand"], boot)),
        self={n: rows(qhandover.alone(ref, d, boot)) for n, d in where.items()},
        adopted={
            n: qhand.adopted(ran.load(d / qhand.SERVER / ran.FILE))
            for n, d in where.items()
        },
    )


def false_alarms(ref: dict, arms: list[Path]) -> tuple[int, list[str]]:
    """How many replies of sound arms were held against their cold run, and which of them the rule called broken."""
    from kldcap import qhand, qhandover, qjudge

    n, bad = 0, []
    for arm in arms:
        where = beside(arm)
        for path in qhand.PATHS:
            n += len(qjudge.load_path(where, "id", path))
            bad += [
                f"{arm.name[:6]} {path} {w}" for w in qhandover.broken(ref, where, path)
            ]
    return n, bad


def reasons(doc: dict, level: str) -> list[str]:
    out = []
    took = doc["adopted"]
    if took["base"] and not took["cand"]:
        out.append(
            f"the base took a checkpoint over in place ({took['base']} requests of the handover cell), the candidate never: its next turns copy it"
        )
    for p, c in doc["self"]["cand"].items():
        bad = c["verdict"] == "FAIL"
        if bad and doc["self"]["base"][p]["verdict"] != "FAIL":
            out.append(
                f"what was computed behind a handover is worse than the same tokens computed cold ({p}: {c['reason']}), and the base's is not"
            )
        elif c["verdict"] != "PASS" and level == "release":
            out.append(f"{p}, against the arm's cold run: {c['verdict']} {c['reason']}")
    return out


def lines(doc: dict) -> list[str]:
    out = []
    for arm, d in doc["self"].items():
        out.append(f"handover, {arm} against its own cold run:")
        out += [
            f"  {p:24} n {x['cmp']['tokens']:5d}  KLD cold {x['cmp']['base']['kld']:.4f}  behind the handover {x['cmp']['cand']['kld']:.4f}"
            f"  top-1 {x['cmp']['base']['top1']:.3f} / {x['cmp']['cand']['top1']:.3f}  t {x['judged']['t']:.1f}  {x['verdict']} {x['reason']}"
            for p, x in d.items()
        ]
    if not any(doc["adopted"].values()):
        out.append(
            "  the takeover of a checkpoint in place was NOT REACHED by either arm: no stored checkpoint had room for the next prompt"
        )
    out.append(
        "  proven here: a prefix served from an unfinished disk write (the SPEC-67 defect FAILs). NOT proven: the takeover of a checkpoint in place; its requests"
        " run, but the defective commit gave the same tokens as the repaired one, so a change there needs its own tests"
    )
    return out


def alone(a, ctx: Ctx, specs: list[ArmSpec]) -> int:
    """``--paths hand``: only this cell. Never a PASS: the other paths were not asked."""
    from kldcap import qjudge

    from . import quality

    ref_root = quality_teacher.ensure(ctx, "main")
    ensure(ctx, specs)
    if ctx.jobs and a.no_wait:
        print(f"PENDING: {len(ctx.jobs)} jobs queued: " + " ".join(ctx.jobs))
        return quality.EXIT["PENDING"]
    dirs = {s.name: s.dir(ctx) for s in specs}
    bad = quality.collect(ctx)
    if not bad:
        bad, _ = quality.capture_health(
            ctx.gq, [ref_root, *(beside(d) for d in dirs.values())]
        )
    if not bad:
        bad = quality.other_conditions(specs[0], specs[1], ctx, suites=True)
    if bad:
        print("INCONCLUSIVE: " + "; ".join(bad))
        return quality.EXIT["INCONCLUSIVE"]
    doc = judge(qjudge.load_ref(ref_root), dirs, a.boot)
    print(f"handover only  model={ctx.model.name}  base={a.base} cand={a.cand}")
    for p, x in doc["paths"].items():
        j, m = x["judged"], x["cmp"]
        print(
            f"  {p:20} n {m['tokens']:5d}  KLD {m['base']['kld']:.4f} -> {m['cand']['kld']:.4f}  t {j['t']:5.2f}"
            f"  loss below {quality._loss(j['upper'])}  {x['verdict']} {x['reason']}"
        )
    print("\n".join(lines(doc)))
    for s in specs:
        print(f"{s.name}:")
        print("\n".join(diffrun.ways([beside(dirs[s.name])], s.arm.path)))
    print("\n".join(reasons(doc, ctx.level)))
    failed = any(x["verdict"] == "FAIL" for x in doc["paths"].values())
    return quality.EXIT["FAIL" if failed else "INCONCLUSIVE"]
