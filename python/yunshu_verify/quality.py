"""``yunshu-verify quality <model> --base REF --cand REF``: the quality gate (user decision 2026-12-05; bit identity is no longer a gate).

A fixed small corpus (``scripts/data/quality_corpus.jsonl``: 50 windows x 512 tokens of English prose, code, math, Chinese) is teacher-forced
through the served engine of each arm; the last ``--steps`` tokens of every window go through the DECODE path one token at a time (the
decode kernels), the rest is prefill. Base and candidate are both scored against a reference arm and compared with a paired test
(``scripts/kldcap/quality.py``): mean KLD(ref||arm), top-1 agreement with the reference, perplexity. Verdict PASS / FAIL / INCONCLUSIVE,
fail closed (a missing window, a reference that did not engage, a contended or failed job is INCONCLUSIVE, never PASS).

Reference: the BASE tree's own engine on the same checkpoint with dense fp32 attention and an exact fp32 per-token GatedDeltaNet recurrence
(``--ref bf16-dir`` is not wired: the high-precision checkpoint of a model is not available for most families). The base is cached per
(source key, checkpoint, corpus), so a repeat run pays only the candidate.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from . import REPO_ROOT, abkld, refcache
from .abrun import resolve_arm
from .gpuq import InfraError

STEPS = 128
TIMEOUT_MIN = 15
EXIT = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}


def model_dir(spec: str) -> Path:
    p = Path(spec)
    if p.is_dir():
        return p
    from . import paths

    for root in paths.MODEL_ROOTS:
        for q in (Path(root) / spec, *Path(root).glob(f"*/{spec}")):
            if q.is_dir():
                return q
    raise InfraError(f"no such model directory: {spec}")


def cache_dirs(
    model: Path, base, cand, steps: int, ref_env: str = "ref-fp32-exact-gdn-1"
) -> dict:
    """arm -> (tree arm, cache dir): the same keys as the ab kld stages, with the quality corpus's sha."""
    os.environ["KLD_CORPUS"] = "quality"
    _, corpus, kstage = abkld._kld_modules()
    sha = corpus.load_manifest()["corpus_sha"]
    ident = abkld.checkpoint_identity(model)
    mode = f"decode{steps}"
    out = {}
    for name, arm, env in (
        ("base", base, {}),
        ("cand", cand, {}),
        ("ref", base, {"KLD_MODE": ref_env}),
    ):
        key = kstage.cache_key(
            name, arm.key, ident, env, sha, mode, refcache.runtime_id(arm.python)
        )
        out[name] = (arm, kstage.cache_dir(key))
    return out


def run(a) -> int:
    from .gpuq import Gpuq

    model = model_dir(a.model)
    base = resolve_arm("base", a.base)
    cand = resolve_arm("cand", a.cand, pin=False)
    why = abkld.applicable(str(model), True)
    if why:
        print(f"INCONCLUSIVE: no capture hooks for this model: {why}")
        return EXIT["INCONCLUSIVE"]
    arms = cache_dirs(model, base, cand, a.steps)
    _, corpus, kstage = abkld._kld_modules()
    manifest = corpus.load_manifest()
    gq = Gpuq()
    mem = a.mem_gb or _mem(model)
    tree = REPO_ROOT
    jobs = {}
    for name, (arm, directory) in arms.items():
        if not kstage.missing_windows(directory, manifest):
            print(f"{name}: cache complete ({directory.name})")
            continue
        env = {"KLD_MODE": "ref-fp32-exact-gdn-1"} if name == "ref" else {}
        argv = _argv(tree, model, name, arm, directory, a.steps, env)
        jid = gq.submit(
            f"quality-{name}-{directory.name[:6]}-{model.name}"[:60],
            argv,
            timeout_min=a.timeout,
            mem_gb=mem,
            stall_min=10,
            priority=a.priority,
            cwd=tree,
        )
        jobs[name] = jid
        print(f"{name}: submitted {jid}")
    bad = []
    for name, jid in jobs.items():
        j = gq.wait(jid)
        if j.state != "done" or j.rc != 0:
            bad.append(
                f"{name}: job {jid} {j.state} rc={j.rc}: {gq.log_tail(jid, 4)[-300:]}"
            )
        elif j.contended:
            bad.append(f"{name}: job {jid} was contended")
    if bad:
        print("INCONCLUSIVE: " + "; ".join(bad))
        return EXIT["INCONCLUSIVE"]
    import subprocess

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "kldcap.quality",
            *[x for n in ("ref", "base", "cand") for x in (f"--{n}", str(arms[n][1]))],
            "--decode-steps",
            str(a.steps),
        ],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "scripts")},
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(
            "INCONCLUSIVE: analysis failed: "
            + (proc.stderr.strip().splitlines() or ["?"])[-1]
        )
        return EXIT["INCONCLUSIVE"]
    r = json.loads(proc.stdout.strip().splitlines()[-1])
    report(a, base, cand, r)
    return EXIT[r["verdict"]]


def _mem(model: Path) -> float:
    gib = sum(f.stat().st_size for f in model.glob("*.safetensors")) / 2**30
    return float(int(gib * 1.2 + 8) + 1)


def _argv(
    tree: Path, model: Path, name: str, arm, directory: Path, steps: int, env: dict
) -> list[str]:
    class R:
        model_dir = model

        @staticmethod
        def queue_tree():
            return tree

    argv = abkld.capture_argv(
        R,
        name,
        arm,
        {k: v for k, v in env.items() if k != "KLD_MODE"},
        directory,
        "0/1",
        steps,
    )
    i = argv.index("--out")
    return [*argv[:i], "--corpus", "quality", *argv[i:]]


def report(a, base, cand, r: dict) -> None:
    print(f"quality {r['verdict']}  model={a.model}  base={base.key} cand={cand.key}")
    print(
        f"reference: base engine, fp32 attention + exact fp32 GatedDeltaNet recurrence ({r.get('ref_attention_calls', '?')} reference attention calls)"
    )
    if "base" in r:
        print(
            f"corpus: {r['windows']} windows, {r['positions']} teacher-forced decode positions (last {a.steps} tokens of each window)"
        )
        print(
            f"{'':6}{'KLD(ref||arm)':>15}{'top-1 vs ref':>14}{'PPL':>9}   (reference PPL {r['ref_ppl']:.3f})"
        )
        for n in ("base", "cand"):
            print(f"{n:6}{r[n]['kld']:15.5f}{r[n]['top1']:14.4f}{r[n]['ppl']:9.3f}")
        for k, d in r["paired"].items():
            print(
                f"paired {k}: cand-base {d['mean']:+.5f}  95% [{d['lo']:+.5f}, {d['hi']:+.5f}]  n={d['n']}"
            )
    if "worst_window_kld" in r:
        w = r["worst_window_kld"]
        print(
            f"worst window KLD: base {w['base']:.5f}  cand {w['cand']:.5f}   windows whose KLD differs from base: {r['differing_windows']}/{r['windows']}"
        )
    for g, c in r.get("categories", {}).items():
        print(
            f"category {g:6} {c['verdict']:13} dKLD {c['paired']['kld']['mean']:+.5f} [{c['paired']['kld']['lo']:+.5f}, {c['paired']['kld']['hi']:+.5f}]"
            if "paired" in c
            else f"category {g}: {c['verdict']} {c.get('reasons')}"
        )
    for reason in r.get("reasons", []):
        print("  - " + reason)
