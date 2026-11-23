"""The fp32-reference KLD stage of ``yunshu-verify ab`` (``kld_ref``, ``kld_ref_decode``).

Teacher-forced KL divergence of the base and the candidate against a reference arm: the base source tree with dense fp32 attention
(``scripts/kldcap``, hooks installed in the served engine of whatever tree its PYTHONPATH names). Capture is one gpuq job per arm
(the reference in shards), cached under ``/Volumes/Micron/yunshu-kld-cache`` by the engine's source key, the model identity, the arm's
environment and the corpus, so the base and the reference run once per main commit. The verdict (``kldcap.stage.evaluate``) needs both
arms inside the measured noise of the reference and fails closed on an incomplete window or a reference that never engaged.

``kld_ref`` scores the prefill path; ``kld_ref_decode`` the decode path (T=1 steps through the served decode kernels), which is what a
decode-kernel change needs. Families without capture hooks are reported as not applicable: INCONCLUSIVE when asked for explicitly, FAIL when
``--arith-change-ok`` needs the reference check to excuse a changed digest.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

from . import REPO_ROOT, refcache

SCRIPTS = REPO_ROOT / "scripts"
STEPS = 128  # teacher-forced decode steps per window of kld_ref_decode
REF_SHARDS = 2
TIMEOUT_MIN = 25


def checkpoint_identity(model: str | Path) -> str:
    """Cheap identity of a checkpoint directory: config.json bytes plus name, size and mtime of its weight and tokenizer files."""
    p = Path(str(model))
    if not p.is_dir():
        return "absent:" + str(model)
    h = hashlib.sha256()
    for f in sorted(p.iterdir()):
        n = f.name
        if n == "config.json":
            h.update(n.encode())
            h.update(f.read_bytes())
        elif n.endswith((".safetensors", ".safetensors.index.json")) or n.startswith(
            "tokenizer"
        ):
            st = f.stat()
            h.update(f"{n}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def _kld_modules():
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    if str(REPO_ROOT / "python") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "python"))
    from kldcap import capture, corpus
    from kldcap import stage as kstage

    return capture, corpus, kstage


def applicable(model: str, decode: bool) -> str | None:
    """None when the family has capture hooks, else the reason it has none."""
    capture, _, _ = _kld_modules()
    try:
        capture.detect_arch(model, decode=decode)
    except RuntimeError as exc:
        return str(exc)
    return None


def arms_of(runner, decode: bool) -> tuple[dict, dict, str, int]:
    """(arm -> (tree, env, cache dir), manifest, model identity, steps) for the three capture arms."""
    _, corpus, kstage = _kld_modules()
    steps = STEPS if decode else 0
    manifest = corpus.load_manifest()
    corpus.load_texts()  # fails closed when the text under /Volumes/P5Plus is missing or altered
    ident = checkpoint_identity(runner.model_dir)
    base_env = dict(runner.env, **runner.base_env)
    cand_env = dict(runner.env, **runner.cand_env)
    spec = {
        "base": (runner.base, base_env, base_env),
        "cand": (runner.cand, cand_env, cand_env),
        # the reference runs the base tree's model code with fp32 attention and an independent exact fp32 per-token GDN (scripts/kldcap/exactgdn.py)
        "ref": (
            runner.base,
            base_env,
            {**base_env, "KLD_MODE": "ref-fp32-exact-gdn-1"},
        ),
    }
    out = {}
    for name, (arm, env, keyed) in spec.items():
        key = kstage.cache_key(
            name,
            arm.key,
            ident,
            keyed,
            manifest["corpus_sha"],
            f"decode{steps}" if steps else "prefill",
            refcache.runtime_id(arm.python),
        )
        out[name] = (arm, env, kstage.cache_dir(key))
    return out, manifest, ident, steps


def capture_argv(
    runner, name: str, arm, env: dict, directory: Path, shard: str, steps: int
) -> list[str]:
    """One capture job: the harness's own interpreter and tree run the driver; it serves the arm's tree (and its interpreter)."""
    tree = runner.queue_tree()
    argv = [
        "env",
        f"PYTHONPATH={tree / 'python'}:{tree / 'scripts'}",
        sys.executable,
        "-m",
        "kldcap.capture",
        "run",
        "--arm",
        name,
        "--model",
        str(runner.model_dir),
        "--cache-dir",
        str(directory),
        "--shard",
        shard,
        "--tree",
        str(arm.path),
    ]
    if arm.python:
        argv += ["--python", arm.python]
    for k, v in sorted(env.items()):
        argv += ["--env", f"{k}={v}"]
    if steps:
        argv += ["--decode-steps", str(steps)]
    return [*argv, "--out", "{out}"]


def other_tokenizer(model: Path | str) -> bool:
    """True for a model the capture serves through the generic layer (not the Qwen3.5 / Qwen4 families the corpus manifest was sized with): its
    tokenizer cuts the same text into a different number of positions."""
    capture, _, _ = _kld_modules()
    try:
        return capture.detect_arch(str(model)) == "generic"
    except RuntimeError:
        return False


def analyze(
    dirs: dict[str, Path],
    steps: int,
    eps: float | None = None,
    top1_noise: float | None = None,
    any_tokenizer: bool = False,
) -> dict:
    """The verdict of the three arms' caches, computed under the engine interpreter (numpy): the parsed JSON of kldcap.analyze."""
    argv = [sys.executable, "-m", "kldcap.analyze"] + [
        x for n in ("ref", "base", "cand") for x in (f"--{n}", str(dirs[n]))
    ]
    if steps:
        argv += ["--decode-steps", str(steps)]
    if any_tokenizer:
        argv += ["--any-tokenizer"]
    if eps is not None:
        argv += ["--eps", str(eps)]
    if top1_noise is not None:
        argv += ["--top1-noise", str(top1_noise)]
    proc = subprocess.run(
        argv,
        cwd=str(REPO_ROOT),
        env={**__import__("os").environ, "PYTHONPATH": str(SCRIPTS)},
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:  # incomplete or malformed windows fail closed
        raise RuntimeError(
            "kld analysis failed: " + (proc.stderr.strip().splitlines() or ["?"])[-1]
        )
    return cast("dict[str, Any]", json.loads(proc.stdout.strip().splitlines()[-1]))


def numbers_of(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in ("passed", "reasons")}
