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


class LayerRecorder:
    def __init__(self, mx):
        self.mx, self.on, self.rows = mx, False, []

    def install(self) -> int:
        import mlx.nn as nn

        seen, stack, n = set(), [nn.Module], 0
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

        cls.__call__ = call


def main(argv: list[str] | None = None) -> int:
    a = sys.argv[1:] if argv is None else argv
    r = first_divergence(
        json.loads(Path(a[0]).read_text()), json.loads(Path(a[1]).read_text())
    )
    print(json.dumps(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
