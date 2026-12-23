"""The short conversations of ``yunshu-verify quality`` (``scripts/kldcap/qshort.py``): their capture jobs and their part of the verdict.

Their captures lie beside the main ones, in ``<arm>.short-<suite>`` and ``<reference>.short-<suite>``: a change of the suite repeats only itself, and a
directory of the main plan is never written to."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from .gpuq import InfraError

if TYPE_CHECKING:
    from .quality import ArmSpec, Ctx


def modules():
    from kldcap import qrule, qshort  # quality._modules put scripts/ on the path

    return qrule, qshort


def beside(directory: Path) -> Path:
    """The suite's directory of an arm. One per arm, whether or not its main captures had to be taken again with a trace (``<arm>.ran``)."""
    _, qshort = modules()
    return directory.with_name(
        f"{directory.name.removesuffix('.ran')}.short-{qshort.sha()}"
    )


def ensure(ctx: Ctx, ref_root: Path, specs: list[ArmSpec]) -> None:
    """Submit what is missing: the reference of the conversations (once per base) and three servers per arm."""
    from . import quality

    _, qshort = modules()
    base = specs[0]
    for k in range(qshort.REF_SHARDS):
        out = beside(ref_root) / f"ref{k}"
        shard = f"{k}of{qshort.REF_SHARDS}"
        if quality._done(out, "shortref", shard, ("id",)):
            continue
        spec = quality.ArmSpec("ref", base.arm, env=base.env)
        quality.submit_once(
            ctx,
            f"{ctx.label}-sref{k}-{ref_root.name[:6]}-{ctx.model.name}"[:60],
            f"short ref/{shard}",
            quality._argv(
                ctx, spec, "shortref", out, ["--shard", f"{k}/{qshort.REF_SHARDS}"]
            ),
            ctx.timeout,
        )
    for spec in specs:
        root = beside(spec.dir(ctx))
        for server, kinds in qshort.GROUPS.items():
            if quality._done(root / server, server, "0of1", ("id",), kinds):
                continue
            quality.submit_once(
                ctx,
                f"{ctx.label}-{spec.name}-{server}-{root.name[:6]}-{ctx.model.name}"[
                    :60
                ],
                f"{spec.name}/{server}",
                quality._argv(ctx, spec, server, root / server, []),
                ctx.timeout,
            )


def judge(ref_root: Path, dirs: dict[str, Path], boot: int) -> dict:
    """``paths``: candidate against base, in the shape of the main verdict's rows. ``self``: each arm against itself (``qshort.consistency``)."""
    from kldcap import qjudge

    _, qshort = modules()
    ref = qjudge.load_ref(ref_root)
    paths = {
        p: dict(verdict=j.verdict, cmp=cmp, reason=j.reason, judged=j.doc())
        for p, (cmp, j) in qshort.against(ref, dirs["base"], dirs["cand"], boot).items()
    }
    return dict(
        paths=paths,
        self={
            arm: {
                p: dict(verdict=j.verdict, cmp=cmp, reason=j.reason, judged=j.doc())
                for p, (cmp, j) in qshort.consistency(ref, d, boot).items()
            }
            for arm, d in dirs.items()
        },
        restored={arm: restored(d) for arm, d in dirs.items()},
    )


def restored(directory: Path) -> dict:
    """How many tokens the warm requests restored."""
    f = directory / "H" / "_cells.json"
    if not f.is_file():
        raise InfraError(f"no record of what the warm requests restored: {f}")
    got = sorted(
        c["cached"]
        for c in json.loads(f.read_text()).values()
        if isinstance(c, dict) and "cached" in c
    )
    return dict(
        requests=len(got), none=got.count(0), least=got[0], median=got[len(got) // 2]
    )


def reasons(doc: dict, level: str) -> list[str]:
    """Why the restore itself keeps this from being a PASS. A defect the base has too is not this candidate's fault: it is printed, and it stops a release."""
    what = {
        "short_reject": "a reply decoded behind rejected drafts is worse than the same reply decoded token by token",
        "short_busy": "a reply on the busy server (shared prefixes, cancels, evictions) is worse than the same reply alone",
    }
    restore = "a restored short prompt answers worse than the same prompt in one span"
    out = []
    for p, c in doc["self"]["cand"].items():
        b = doc["self"]["base"][p]
        if c["verdict"] == "FAIL" and b["verdict"] != "FAIL":
            out.append(
                f"{what.get(p.split(':')[0], restore)} ({p}: {c['reason']}), and the base does not"
            )
        elif c["verdict"] != "PASS" and level == "release":
            out.append(
                f"{p} against the same arm's plain run: {c['verdict']} {c['reason']}"
            )
    return out


def lines(doc: dict) -> list[str]:
    out = []
    for arm, d in doc["self"].items():
        r = doc["restored"][arm]
        out.append(
            f"short prompts, {arm} against itself: behind a cut against one span, both against fp32 ({r['requests']} requests restored {r['least']}.. median {r['median']} tokens, {r['none']} nothing)"
        )
        for p, x in d.items():
            m = x["cmp"]
            far = m.get("between")
            plain, other = (
                ("token by token", "after rejected drafts")
                if p.startswith("short_reject")
                else ("alone", "busy server")
                if p.startswith("short_busy")
                else ("one span", "restored")
            )
            out.append(
                f"  {p:22} n {m['tokens']:5d}  KLD {plain} {m['base']['kld']:.4f}  {other} {m['cand']['kld']:.4f}  top-1 {m['base']['top1']:.3f} / {m['cand']['top1']:.3f}"
                f"  t {x['judged']['t']:.1f}  {x['verdict']} {x['reason']}"
                + (
                    f"  | one span against restored: KL median {far['median']:.3f} max {far['max']:.2f}"
                    if far
                    else ""
                )
            )
    if any(
        x["verdict"] == "FAIL" and doc["self"]["base"][p]["verdict"] == "FAIL"
        for p, x in doc["self"]["cand"].items()
    ):
        out.append(
            "  STANDING DEFECT: the base fails this too, so it does not fail the candidate; it stops a release"
        )
    return out


def alone(a, ctx: Ctx, ref_root: Path, specs: list[ArmSpec]) -> int:
    """``--paths short``: only this suite, without the main reference. Never a PASS: the other paths were not asked."""
    from . import quality

    ensure(ctx, ref_root, specs)
    if ctx.jobs and a.no_wait:
        print(f"PENDING: {len(ctx.jobs)} jobs queued: " + " ".join(ctx.jobs))
        return quality.EXIT["PENDING"]
    dirs = {s.name: beside(s.dir(ctx)) for s in specs}
    bad = quality.collect(ctx)
    if not bad:
        bad, _ = quality.capture_health(ctx.gq, [beside(ref_root), *dirs.values()])
    if bad:
        print("INCONCLUSIVE: " + "; ".join(bad))
        return quality.EXIT["INCONCLUSIVE"]
    doc = judge(beside(ref_root), dirs, a.boot)
    print(f"short prompts only  model={ctx.model.name}  base={a.base} cand={a.cand}")
    for p, x in doc["paths"].items():
        j = x["judged"]
        print(
            f"  {p:14} n {x['cmp']['tokens']:6d}  t {j['t']:5.2f}  loss below {quality._loss(j['upper'])}  {x['verdict']} {x['reason']}"
        )
    print("\n".join(lines(doc)))
    why = reasons(doc, ctx.level)
    print(
        "\n".join(why) or "the other paths were not asked: no verdict on the candidate"
    )
    failed = any(x["verdict"] == "FAIL" for x in doc["paths"].values())
    return quality.EXIT["FAIL" if failed else "INCONCLUSIVE"]
