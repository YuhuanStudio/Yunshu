"""KL divergence of the lossy cold-expert pruning option against the lossless model, on fixed corpus windows.

  bigmoe_kld.py MODEL OUT_DIR --profile PROFILE.npz [--profile-for pd=PD.npz] [--arms base p99 m9650@pd a9650@pd] [--windows prose-8k-0 ...]

Arm ``base``: the lossless model (YUNSHU_ESTREAM_RESIDENT=0.90, seeded from the profile; every residency is bit
identical, 0.90 is what fits). Arm ``pNN``: YUNSHU_ESTREAM_PRUNE_COVERAGE=0.NN with the kept experts fully resident
(YUNSHU_ESTREAM_RESIDENT=1.0). Each arm is a real server on its own HOME (the held-out profile installed as its learned
one) started by the kldcap capture hooks (teacher-forced top-32 logprobs at every prompt position of every window); the
metrics are scripts/kldcap/metrics.summarize of each pruned arm against ``base``: KLD mean / p99, top-1 agreement,
perplexity delta. Windows that are inside the profile (every group but agent-8k-0 / agent-32k-0, the sources the held-out
profile leaves out) are optimistic for pruning, so per-window KLD is reported and ``agent-8k-0`` is the held-out one.
Fails closed: an arm without every window, or a missing base, is an error and the exit code is 1.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PY = host.PYTHON
DEFAULT_WINDOWS = [
    "prose-8k-0",
    "code-8k-0",
    "agent-8k-0",
    "agent-8k-1",
    "code-8k-1",
    "prose-8k-1",
]


def heartbeat() -> None:
    def beat():
        while True:
            time.sleep(120)
            print("heartbeat", time.strftime("%H:%M:%S"), flush=True)

    threading.Thread(target=beat, daemon=True).start()


def split_arm(arm: str) -> tuple[str, str | None]:
    """``m9650@pd`` -> (``m9650``, ``pd``): the part after ``@`` names the profile of ``--profile-for NAME=PATH``."""
    name, _, prof = arm.partition("@")
    return name, prof or None


def arm_env(arm: str) -> list[str]:
    """``base`` -> lossless 0.90 resident; ``p97`` -> prune coverage 0.97 (mode mask), kept experts fully resident;
    ``m9650`` / ``a9650`` / ``s9650`` -> coverage 0.9650 with mode mask / alias / skip (the digits are the four decimals)."""
    arm, _, crit = split_arm(arm)[0].partition(
        "+"
    )  # ``m9139+reap``: the kept experts are picked by REAP saliency
    resident = "YUNSHU_ESTREAM_RESIDENT=1.0"
    extra = []
    if crit:
        extra = [
            "YUNSHU_ESTREAM_PRUNE_CRITERION="
            + {"reap": "reap", "contrib": "contribution"}[crit]
        ]
    if arm == "base":
        return ["YUNSHU_ESTREAM_RESIDENT=0.90"]
    if arm.startswith("p") and arm[1:].isdigit():
        return [
            resident,
            f"YUNSHU_ESTREAM_PRUNE_COVERAGE={int(arm[1:]) / 100:.2f}",
            *extra,
        ]
    if arm[:1] in "mas" and len(arm) == 5 and arm[1:].isdigit():
        mode = {"a": "alias", "s": "skip"}.get(arm[0], "mask")
        return [
            resident,
            f"YUNSHU_ESTREAM_PRUNE_COVERAGE={int(arm[1:]) / 10000:.4f}",
            f"YUNSHU_ESTREAM_PRUNE_MODE={mode}",
            *extra,
        ]
    raise SystemExit(f"unknown arm {arm!r}")


def install_profile(model: str, home: Path, profile_npz: str) -> str:
    spec = importlib.util.spec_from_file_location(
        "expert_policy", REPO / "python/yunshu_engine/expert_policy.py"
    )
    ep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ep)
    with np.load(profile_npz) as z:
        counts = {
            int(k[2:]): z[k].astype(np.float64) for k in z.files if k.startswith("c/")
        }
        sal = {
            int(k[2:]): z[k].astype(np.float64) for k in z.files if k.startswith("r/")
        } or None
    return str(ep.save_learned_profile(model, counts, str(home / ".yunshu"), sal))


def load_windows(directory: Path, ids: list[str]) -> dict:
    from kldcap import metrics

    out = {}
    for wid in ids:
        with np.load(directory / f"{wid}.npz") as z:
            w = metrics.Window(z["ids"], z["lp"], z["next_lp"], z["tokens"], None)
        w.check()  # raises when the recorded positions and prompt tokens disagree
        out[wid] = w
    return out


def capture_arm(model: str, out: Path, arm: str, ids: list[str], profile: str) -> dict:
    arm_name = arm
    from kldcap import capture, corpus

    from yunshu_verify import target

    work = out / arm.replace("@", "_")
    home = work / "home"
    home.mkdir(parents=True, exist_ok=True)
    installed = install_profile(model, home, profile)
    cache = work / "windows"
    texts = [w for w in corpus.load_texts() if w["id"] in ids]
    if sorted(w["id"] for w in texts) != sorted(ids):
        raise RuntimeError(
            f"corpus lacks windows {sorted(set(ids) - {w['id'] for w in texts})}"
        )
    corpus_load, server = corpus.load_texts, target.Server
    corpus.load_texts = lambda *a, **k: texts
    target.Server = functools.partial(server, home=str(home))
    args = SimpleNamespace(
        arm="base",
        model=model,
        cache_dir=str(cache),
        shard="0/1",
        env=arm_env(arm),
        decode_steps=0,
        tree=str(REPO),
        python=PY,
        out=str(work / "capture.jsonl"),
    )
    try:
        capture.run(args)
    finally:
        corpus.load_texts, target.Server = corpus_load, server
    return dict(arm=arm_name, profile=installed, cache=str(cache), env=args.env)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--profile", required=True)
    ap.add_argument(
        "--profile-for",
        nargs="*",
        default=[],
        help="NAME=PATH profiles an arm selects with ARM@NAME",
    )
    ap.add_argument("--arms", nargs="+", default=["base", "p99", "p97", "p95", "p90"])
    ap.add_argument(
        "--noise-ref",
        help="OUT_DIR of an earlier run: its base windows must equal this run's base (KLD exactly 0)",
    )
    ap.add_argument("--windows", nargs="+", default=DEFAULT_WINDOWS)
    a = ap.parse_args()
    if a.arms[0] != "base":
        raise SystemExit("the first arm must be base (the lossless reference)")
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "python")]
    heartbeat()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    profiles = dict(item.split("=", 1) for item in a.profile_for)
    res: dict = dict(model=a.model, windows=a.windows, arms={})
    errors = 0
    ref = None
    for arm in a.arms:
        r = res["arms"][arm] = {}
        try:
            r.update(
                capture_arm(
                    a.model,
                    out,
                    arm,
                    a.windows,
                    profiles.get(split_arm(arm)[1] or "", a.profile),
                )
            )
            from kldcap import metrics

            wins = load_windows(Path(r["cache"]), a.windows)
            if arm == "base":
                ref = wins
                if a.noise_ref:
                    nf = metrics.summarize(
                        load_windows(Path(a.noise_ref) / "base" / "windows", a.windows),
                        wins,
                    )
                    res["noise_floor"] = {
                        k: nf[k] for k in ("kld_mean", "kld_p99", "top1", "delta_ppl")
                    }
                    print(
                        "noise floor (base vs earlier base)",
                        json.dumps(res["noise_floor"]),
                        flush=True,
                    )
            else:
                s = metrics.summarize(ref, wins)
                r["summary"] = s
                r["per_window"] = dict(
                    zip(sorted(ref), s["window_kld_mean"], strict=True)
                )
                print(
                    arm,
                    json.dumps(
                        {
                            k: s[k]
                            for k in (
                                "kld_mean",
                                "kld_p99",
                                "top1",
                                "top5",
                                "delta_ppl",
                            )
                        }
                    ),
                    flush=True,
                )
        except Exception as e:  # noqa: BLE001 - recorded, the run goes on to the next arm
            r["error"] = f"{type(e).__name__}: {e}"
            errors += 1
            print(arm, "ERROR", r["error"], flush=True)
            if arm == "base":
                break
        (out / "kld.json").write_text(json.dumps(res, indent=1))
    (out / "kld.json").write_text(json.dumps(res, indent=1))
    print("complete" if not errors else f"FAILED with {errors} errors", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
