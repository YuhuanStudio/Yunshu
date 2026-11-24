"""Localize the first diverging decoder layer between two trees (METHOD_CHANGES M33; llama.cpp eval-callback idea). Run on failure only.

``LayerRecorder`` wraps ``__call__`` of every ``mlx.nn.Module`` subclass named ``*DecoderLayer`` and, while ``on``, records per call (in call
order) the layer's class, a sha1 of the float32 output bytes, its mean |x| and its max |x|. ``first_divergence`` compares two recordings:
the first layer whose digests differ is where the trees part, reported with the relative change of the norms (a digest difference with a
norm change under ``rtol`` is arithmetic-order noise to read, not proof of a bug). ``python -m yunshu_verify.layerdiff BASE.json CAND.json``.
Capture: ``python -m yunshu_verify.refequiv.worker --model M --mode plain --layers-out FILE`` on each tree (through gpuq).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import cast


def first_divergence(base: list[dict], cand: list[dict], rtol: float = 1e-3) -> dict:
    """``{ok, n, first, ...}``; unequal lengths or classes diverge at the first mismatch (fail closed)."""
    if not base or not cand:
        raise ValueError("an empty recording cannot be compared")
    for i in range(min(len(base), len(cand))):
        b, c = base[i], cand[i]
        if b["cls"] != c["cls"]:
            return {
                "ok": False,
                "n": len(base),
                "first": i,
                "reason": f"layer class {b['cls']} vs {c['cls']}",
            }
        if b["sha"] != c["sha"]:
            rel = abs(c["mean_abs"] - b["mean_abs"]) / max(abs(b["mean_abs"]), 1e-12)
            relmax = abs(c["max_abs"] - b["max_abs"]) / max(abs(b["max_abs"]), 1e-12)
            return {
                "ok": False,
                "n": len(base),
                "first": i,
                "cls": b["cls"],
                "rel_mean": rel,
                "rel_max": relmax,
                "noise_level": max(rel, relmax) < rtol,
            }
    if len(base) != len(cand):
        return {
            "ok": False,
            "n": len(base),
            "first": min(len(base), len(cand)),
            "reason": f"{len(base)} vs {len(cand)} layer calls",
        }
    return {"ok": True, "n": len(base), "first": None}


def layer_classes(root, depth: int = 4) -> set:
    """The classes of the decoder layers of the model reachable from ``root``: the layer list (``layers`` of a module or of its ``model``)
    of the first module that has one, found by walking object attributes a few levels."""
    import mlx.nn as nn

    seen, todo = set(), [(root, 0)]
    while todo:
        obj, d = todo.pop(0)
        if id(obj) in seen or d > depth:
            continue
        seen.add(id(obj))
        for holder in (obj, getattr(obj, "model", None)):
            layers = getattr(holder, "layers", None) if holder is not None else None
            if (
                isinstance(layers, list)
                and layers
                and all(isinstance(x, nn.Module) for x in layers)
            ):
                return {type(x) for x in layers}
        try:
            children = list(vars(obj).values()) + (
                list(obj.values()) if isinstance(obj, dict) else []
            )
        except TypeError:
            continue
        skip = (str, int, float, bool, bytes, type(None), dict, list, tuple, set)
        todo += [
            (c, d + 1)
            for c in children
            if isinstance(c, nn.Module) or not isinstance(c, skip)
        ]  # an nn.Module is a dict too
    return set()


class LayerRecorder:
    def __init__(self, mx):
        self.mx, self.on, self.rows = mx, False, []

    def install(self, root=None) -> int:
        """Wrap the ``__call__`` of the decoder layer classes. With ``root`` (the engine or the model it holds) the classes are the ones of
        the loaded model's own layer list, whatever they are called (mlx-lm's Qwen2 layer is ``TransformerBlock``, not ``*DecoderLayer``);
        without it, or when none is found there, every ``*DecoderLayer`` subclass."""
        import mlx.nn as nn

        classes = layer_classes(root) if root is not None else set()
        n = 0
        for cls in classes:
            if "__call__" in cls.__dict__ and not getattr(
                cls.__call__, "_yv_wrapped", False
            ):
                self._wrap(cls)
                n += 1
        if classes:  # the model's own layer classes decide; the name-based sweep is only for a root without a layer list
            return n
        seen, stack = set(), [nn.Module]
        while stack:
            cls = stack.pop()
            for sub in cls.__subclasses__():
                if sub in seen:
                    continue
                seen.add(sub)
                stack.append(sub)
                if sub.__name__.endswith("DecoderLayer") and "__call__" in sub.__dict__:
                    self._wrap(sub)
                    n += 1
        return n

    def _wrap(self, cls) -> None:
        orig, rec = cls.__call__, self

        def call(layer, *a, **k):
            out = orig(layer, *a, **k)
            if rec.on:
                import numpy as np

                x = out[0] if isinstance(out, tuple) else out
                x = x.astype(rec.mx.float32)
                rec.mx.eval(x)
                arr = np.asarray(x)
                rec.rows.append(
                    {
                        "cls": cls.__name__,
                        "sha": hashlib.sha1(arr.tobytes()).hexdigest(),
                        "mean_abs": float(np.abs(arr).mean()),
                        "max_abs": float(np.abs(arr).max()),
                    }
                )
            return out

        call._yv_wrapped = True  # type: ignore[attr-defined]
        cls.__call__ = call


def wants_layerdiff(
    stages: list[dict],
    base_commit: str,
    cand_commit: str,
    base_env: dict,
    cand_env: dict,
) -> str | None:
    """None, or why: an identity stage FAILED between two arms that differ in code or environment. An A/A pair (same tree, same env) failing
    is nondeterminism, which a layer diff cannot localize (it would report digests of two runs of one tree)."""
    failed = [
        s["name"]
        for s in stages
        if s.get("name") in ("identity", "gspec_identity") and s.get("status") == "FAIL"
    ]
    if not failed:
        return None
    if base_commit == cand_commit and base_env == cand_env:
        return None
    return f"{','.join(failed)} FAILED"


def capture(tree: str, model: str, env: dict, out: Path, spawn=None) -> list[dict]:
    """The recording of one tree: the refequiv worker (interposer-free hermetic env) with ``--layers-out``; exits nonzero -> RuntimeError."""
    import subprocess

    from . import hermetic
    from .refequiv import runner

    scrubbed, home = hermetic.scrub(
        {
            "PYTHONPATH": f"{tree}/python",
            "DYLD_INSERT_LIBRARIES": runner.DYLIB,
            **hermetic.APC_DISK_OFF,
            "YUNSHU_MODELS_DIR": str(runner._library_root(model)),
            **env,
        }
    )
    argv = [
        sys.executable,
        str(runner.WORKER),
        "--model",
        model,
        "--mode",
        "plain",
        "--layers-out",
        str(out),
    ]
    try:
        r = (spawn or subprocess.run)(
            argv, env=scrubbed, capture_output=True, text=True
        )
    finally:
        import shutil

        shutil.rmtree(home, ignore_errors=True)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(
            f"layer capture of {tree} failed rc={r.returncode}: {(r.stderr or '')[-400:]}"
        )
    return cast("list[dict]", json.loads(out.read_text()))


def pair(
    base_tree, cand_tree, model, base_env, cand_env, workdir: Path, cap=capture
) -> dict:
    """Capture both trees and report the first diverging layer (prefill path: the layer modules the worker's one-token request runs)."""
    workdir.mkdir(parents=True, exist_ok=True)
    b = cap(base_tree, model, base_env, workdir / "base.layers.json")
    c = cap(cand_tree, model, cand_env, workdir / "cand.layers.json")
    return {**first_divergence(b, c), "scope": "prefill path, one request, plain rows"}


def main(argv: list[str] | None = None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if (
        a and a[0] == "pair"
    ):  # the queue job of an identity failure: appends the result and a complete row to --out
        import argparse

        ap = argparse.ArgumentParser(prog="layerdiff pair")
        ap.add_argument("--base-tree", required=True)
        ap.add_argument("--cand-tree", required=True)
        ap.add_argument("--model", required=True)
        ap.add_argument("--base-env", action="append", default=[])
        ap.add_argument("--cand-env", action="append", default=[])
        ap.add_argument("--out", type=Path, required=True)
        n = ap.parse_args(a[1:])
        env = lambda kvs: dict(kv.split("=", 1) for kv in kvs)  # noqa: E731
        res = pair(
            n.base_tree,
            n.cand_tree,
            n.model,
            env(n.base_env),
            env(n.cand_env),
            n.out.parent / (n.out.stem + "-layers"),
        )
        with n.out.open("a") as f:
            f.write(json.dumps({"t": "layerdiff", **res}) + "\n")
            f.write(json.dumps({"complete": True}) + "\n")
        print(json.dumps(res))
        return 0
    r = first_divergence(
        json.loads(Path(a[0]).read_text()), json.loads(Path(a[1]).read_text())
    )
    print(json.dumps(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
