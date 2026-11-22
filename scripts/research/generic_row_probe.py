"""R-1.0: which leaf modules of a family compute a row differently when k rows share the call?

Loads a tiny checkpoint (``--model``), runs one solo prefill + decode step recording the input of every leaf module at the
decode step, then calls each recorded module on ``--rows`` copies of that input (a batch of identical rows, the shape a
batched decode forward gives it) and compares every row with the solo call bit for bit. Rows are identical on purpose:
any difference is the kernel choice depending on M, not data mixing. Prints per module class: calls, bit-equal, differing
(with the first differing module name). Modules whose call takes more than one array (expert gathers, attention) are
listed as skipped with their class.

usage: generic_row_probe.py --model DIR [--rows 4] [--prompt 24]
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict


def row_diffs(call, x, rows: int) -> int:
    """How many of the ``rows`` copies of ``x`` (batch axis 0) differ bit-for-bit from the solo call's output."""
    import mlx.core as mx

    solo = call(x)
    many = call(mx.concatenate([x] * rows, axis=0))
    solos = list(solo) if isinstance(solo, (tuple, list)) else [solo]
    manys = list(many) if isinstance(many, (tuple, list)) else [many]
    mx.eval(solos, manys)
    pairs = [
        (a, b)
        for a, b in zip(solos, manys, strict=True)
        if isinstance(a, mx.array) and a.ndim and a.shape[0] == 1
    ]
    return sum(
        any(not bool(mx.array_equal(b[i : i + 1], a)) for a, b in pairs)
        for i in range(rows)
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--prompt", type=int, default=24)
    a = ap.parse_args()
    import mlx.core as mx
    from mlx_vlm.models.cache import make_prompt_cache

    from yunshu_engine.engine import Engine as VLMEngine

    engine = VLMEngine(a.model)
    engine.load()  # the engine's own loader (family hooks, weight remap): glm5 / dsv4 do not load through mlx_vlm.utils.load
    model = engine._model
    lm = model.language_model
    seen: list[tuple[str, object, tuple, dict]] = []
    recording = {"on": False}
    names = {id(m): n for n, m in lm.named_modules()}
    swapped = []
    for _, m in lm.named_modules():
        if m.children() and any(True for _ in m.children()):
            continue
        base = type(m)

        def make(base):
            def __call__(self, x, *args, **kw):
                if recording["on"] and isinstance(x, mx.array) and not args and not kw:
                    seen.append((names.get(id(self), "?"), self, (x,), {}))
                elif recording["on"]:
                    seen.append((names.get(id(self), "?"), self, None, {}))
                return base.__call__(self, x, *args, **kw)

            return __call__

        m.__class__ = type("Probe" + base.__name__, (base,), {"__call__": make(base)})
        swapped.append((m, base))
    cache = make_prompt_cache(lm)
    ids = mx.arange(1, a.prompt + 1, dtype=mx.int32)[None] % 50 + 3
    out = lm(ids, cache=cache)
    mx.eval(out.logits if hasattr(out, "logits") else out)
    recording["on"] = True
    out = lm(ids[:, -1:], cache=cache)
    mx.eval(out.logits if hasattr(out, "logits") else out)
    recording["on"] = False
    table: dict[str, list] = defaultdict(lambda: [0, 0, 0, None, 0])
    for name, mod, args, _ in seen:
        base = type(mod).__mro__[1]
        row = table[base.__name__]
        row[0] += 1
        if args is None or args[0].shape[0] != 1:
            row[4] += 1
            continue
        d = row_diffs(
            lambda t, mod=mod, base=base: base.__call__(mod, t), args[0], a.rows
        )
        row[1 if d == 0 else 2] += 1
        if d and row[3] is None:
            row[3] = name
    print(f"{'class':36s} calls  equal  differ  skipped  first differing")
    bad = 0
    for cls, (calls, eq, diff, first, skip) in sorted(table.items()):
        bad += diff
        print(f"{cls:36s} {calls:5d} {eq:6d} {diff:7d} {skip:8d}  {first or ''}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
