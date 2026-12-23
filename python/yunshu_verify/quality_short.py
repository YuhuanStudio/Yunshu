"""The short conversations of ``yunshu-verify quality`` (``scripts/kldcap/qshort.py``): their capture jobs and their part of the verdict.

Their captures lie beside the main ones, in ``<arm>.short-<suite>`` and ``<reference>.short-<suite>``: a change of the suite repeats only itself, and a
directory of the main plan is never written to."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .gpuq import InfraError

if TYPE_CHECKING:
    from .quality import ArmSpec, Ctx


def modules():
    from kldcap import qask, qshort  # quality._modules put scripts/ on the path

    return qask, qshort


def beside(directory: Path) -> Path:
    """The suite's directory of an arm. One per arm, whether or not its main captures had to be taken again with a trace (``<arm>.ran``)."""
    qask, _ = modules()
    return directory.with_name(
        f"{directory.name.removesuffix('.ran')}.short-{qask.sha()}"
    )


def teacher_root(ctx: Ctx) -> Path:
    """The teacher's records (``kldcap/teacher.py``): one set per checkpoint, texts, mlx and teacher source, whatever is compared."""
    from kldcap import teacher

    from . import refcache

    qask, _ = modules()
    source = Path(teacher.__file__)
    h = hashlib.sha256(
        json.dumps([ctx.ident, refcache.runtime_id(None), qask.sha()]).encode()
    )
    for f in (source, source.with_name("capture.py"), source.with_name("exactgdn.py")):
        h.update(f.read_bytes())
    return ctx_root() / f"teacher-short-{h.hexdigest()[:16]}"


def ctx_root() -> Path:
    from . import quality

    return quality.ROOT


def places(directory: Path) -> list[Path]:
    """Every directory of the suite's captures of an arm."""
    from kldcap import qbusy

    short = beside(directory)
    return [short, qbusy.beside(short)]


def ensure(ctx: Ctx, specs: list[ArmSpec]) -> None:
    """Submit what is missing: the teacher of the conversations (once per checkpoint) and three servers per arm."""
    from . import quality

    qask, _ = modules()
    for k in range(qask.TEACHERS):
        out = teacher_root(ctx) / f"t{k}"
        if (out / f"_done.teacher.{k}of{qask.TEACHERS}.json").is_file():
            continue
        out.mkdir(parents=True, exist_ok=True)
        quality.submit_once(
            ctx,
            f"{ctx.label}-teacher{k}-{ctx.model.name}"[:60],
            f"teacher/{k}of{qask.TEACHERS}",
            [
                "env",
                f"PYTHONPATH={quality.REPO_ROOT / 'python'}:{quality.REPO_ROOT / 'scripts'}",
                "MLX_ENABLE_TF32=0",
                sys.executable,
                "-m",
                "kldcap.teacher",
                "--model",
                str(ctx.model),
                "--suite",
                "short",
                "--out",
                str(out),
                "--shard",
                f"{k}/{qask.TEACHERS}",
            ],
            ctx.timeout,
        )
    from kldcap import qbusy

    asked = [(s, beside(s.dir(ctx)), qask.GROUPS) for s in specs]
    asked += [
        (s, qbusy.beside(beside(s.dir(ctx))), {qbusy.SERVER: qbusy.GROUPS})
        for s in specs
    ]
    for spec, root, servers in asked:
        for server in servers:
            if quality._done(root / server, server, "0of1", ("id",), servers[server]):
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

    qask, qshort = modules()
    ref = qjudge.load_ref(ref_root)
    skip = qshort.unstable(ref, ref_root)
    alone = {p: qshort.last_tokens(ref, ref_root, p) for p in ("nudge", "split")}
    paths = {
        p: dict(verdict=j.verdict, cmp=cmp, reason=j.reason, judged=j.doc())
        for p, (cmp, j) in qshort.against(
            ref, dirs["base"], dirs["cand"], boot, skip
        ).items()
    }
    return dict(
        paths=paths,
        self={
            arm: {
                p: dict(verdict=j.verdict, cmp=cmp, reason=j.reason, judged=j.doc())
                for p, (cmp, j) in qshort.consistency(ref, d, boot, skip).items()
            }
            for arm, d in dirs.items()
        },
        restored={arm: restored(d) for arm, d in dirs.items()},
        busy={arm: busy(d) for arm, d in dirs.items()},
        teacher=dict(
            prompts=len(alone["nudge"]),
            unstable=len(skip),
            nudge=_spread(alone["nudge"]),
            split=_spread(alone["split"]),
        ),
    )


def busy(directory: Path) -> dict:
    """What the busy server went through. ``shared``: restores that
    read a cache entry's own buffers instead of a copy; ``pending_write``: prompts served
    from a checkpoint whose disk write had not finished. A tree without such a counter reads 0."""
    from kldcap import qbusy

    f = qbusy.beside(directory) / qbusy.SERVER / "_engage.json"
    if not f.is_file():
        raise InfraError(f"no record of what the busy server did: {f}")
    d = json.loads(f.read_text())
    counts = {
        k: n for k, n in (d.get("yunshu_counters") or {}).items() if isinstance(n, int)
    }
    return dict(
        cancelled=d.get("removed_in_reply", 0) + d.get("removed_in_prompt", 0),
        evicted=d.get("ram_evictions", 0),
        shared=counts.get("apc_shared_restore", 0),
        pending_write=counts.get("apc_lookup_served_inflight", 0),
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
        b = doc["busy"][arm]
        out.append(
            f"  busy server: {b['cancelled']} rows dropped in the middle, {b['evicted']} checkpoints evicted, {b['shared']} restores on a cache entry's own buffers, {b['pending_write']} served from a write still queued"
        )
    t = doc["teacher"]
    out.append(
        f"  exact float32 against itself on the first answer token, KL median (largest): one unit of the input {_kl(t['nudge'])}, in two spans {_kl(t['split'])}; "
        f"{t['unstable']} of {t['prompts']} prompts are not fixed by the model and judge nobody"
    )
    out.append(
        "  not seen here: the replay of a repeated prompt's last tokens, which production uses, is switched off in this suite"
    )
    if any(
        x["verdict"] == "FAIL" and doc["self"]["base"][p]["verdict"] == "FAIL"
        for p, x in doc["self"]["cand"].items()
    ):
        out.append(
            "  STANDING DEFECT: the base fails this too, so it does not fail the candidate; it stops a release"
        )
    return out


def _spread(kl: dict[str, float]) -> dict:
    v = sorted(kl.values()) or [0.0]
    return dict(median=v[len(v) // 2], max=v[-1])


def _kl(x: dict) -> str:
    return f"{x['median']:.4f} ({x['max']:.2f})"


def calibrate(a, ctx: Ctx, base: ArmSpec) -> int:
    """``--paths short --calibrate``: the base captured twice and one neutral arm, each against the base. It shows whether a sound
    candidate passes and how far two runs of one commit lie apart (``qshort.SE_SCALE``)."""
    from . import quality

    _, qshort = modules()
    arms = [
        base,
        quality.ArmSpec("again", base.arm, env=base.env, suffix=".again"),
        quality.ArmSpec("n-ulp1", base.arm, "n-ulp=1", base.env),
    ]
    ensure(ctx, arms)
    if ctx.jobs and a.no_wait:
        print(f"PENDING: {len(ctx.jobs)} jobs queued: " + " ".join(ctx.jobs))
        return quality.EXIT["PENDING"]
    bad = quality.collect(ctx)
    dirs = {s.name: beside(s.dir(ctx)) for s in arms}
    if not bad:
        bad, _ = quality.capture_health(
            ctx.gq, [teacher_root(ctx), *(p for s in arms for p in places(s.dir(ctx)))]
        )
    if bad:
        print("INCONCLUSIVE: " + "; ".join(bad))
        return quality.EXIT["INCONCLUSIVE"]
    refused = 0
    for name in ("again", "n-ulp1"):
        doc = judge(
            teacher_root(ctx), {"base": dirs["base"], "cand": dirs[name]}, a.boot
        )
        print(f"{name} against the base ({ctx.model.name}, {a.base})")
        for p, x in doc["paths"].items():
            refused += x["verdict"] != "PASS"
            k, t1 = (x["cmp"]["cells"].get(c) for c in ("kld", "top1"))
            kld = max(x["cmp"]["base"]["kld"], 1e-12)
            widest = max((abs(c["t"]) for c in x["cmp"]["cells"].values()), default=0.0)
            scale = qshort.SE_SCALE.get(p, 1.0)
            print(
                f"  {p:22} n {x['cmp']['tokens']:6d}  largest |t| {widest:4.2f} (without the scale {widest * scale:4.2f})"
                + (
                    f"  error: KLD {100 * k['se'] / kld:5.1f} %, top-1 {100 * t1['se']:4.2f} points"
                    if k and t1
                    else ""
                )
                + f"  {'identical' if x['cmp']['identical'] else ''} {x['verdict']} {x['reason']}"
            )
        print("\n".join(lines(doc)))
    print(f"{refused} comparisons of sound arms did not PASS")
    return quality.EXIT["PASS" if not refused else "INCONCLUSIVE"]


def alone(a, ctx: Ctx, specs: list[ArmSpec]) -> int:
    """``--paths short``: only this suite, without the main paths. Never a PASS: the other paths were not asked."""
    from . import quality

    ensure(ctx, specs)
    if ctx.jobs and a.no_wait:
        print(f"PENDING: {len(ctx.jobs)} jobs queued: " + " ".join(ctx.jobs))
        return quality.EXIT["PENDING"]
    dirs = {s.name: beside(s.dir(ctx)) for s in specs}
    bad = quality.collect(ctx)
    if not bad:
        bad, _ = quality.capture_health(
            ctx.gq, [teacher_root(ctx), *(p for s in specs for p in places(s.dir(ctx)))]
        )
    if bad:
        print("INCONCLUSIVE: " + "; ".join(bad))
        return quality.EXIT["INCONCLUSIVE"]
    doc = judge(teacher_root(ctx), dirs, a.boot)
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
