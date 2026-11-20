"""Count kernels/scope.py reads per decode forward (N-6 decode signal, 11-20).

``python scope_call_count.py FAMILY`` engages the tiny checkpoint of FAMILY the way the engine loads it (as in
family_isolation_matrix.py), wraps scope.flag / lookup / current with counters, runs one prompt forward and then one-token
decode forwards through the language model, and prints the calls per decode forward by function and key, the layer
count and the calls per layer. Run through gpuq (it loads a model). ``Counter`` is the CPU-testable part.
"""

from __future__ import annotations

import collections
import json
import sys


class Counter:
    """Wraps functions of a module so every call is counted by (function, first argument)."""

    def __init__(self) -> None:
        self.calls: collections.Counter = collections.Counter()
        self._saved: list[tuple[object, str, object]] = []

    def wrap(self, module: object, names: tuple[str, ...]) -> None:
        for name in names:
            original = getattr(module, name)
            self._saved.append((module, name, original))

            def counted(*args, _name=name, _original=original, **kwargs):
                key = args[0] if args and isinstance(args[0], str) else ""
                self.calls[(_name, key)] += 1
                return _original(*args, **kwargs)

            setattr(module, name, counted)

    def restore(self) -> None:
        for module, name, original in reversed(self._saved):
            setattr(module, name, original)
        self._saved.clear()

    def total(self) -> int:
        return sum(self.calls.values())


def main(family: str, steps: int = 6) -> int:
    import mlx.core as mx

    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    import family_isolation_matrix as fim

    from yunshu_engine.arch import registry
    from yunshu_engine.kernels import scope

    model = fim._engage(family)
    config = json.loads((fim.TINY / family / "config.json").read_text())
    lm = model.language_model
    layers = len(getattr(getattr(lm, "model", lm), "layers", ()))
    with scope.family_scope(registry.load_hooks(config).family):
        mx.random.seed(3)
        prompt = mx.random.randint(0, 200, (1, 24))
        if hasattr(lm, "make_cache"):
            cache = lm.make_cache()
        else:
            from mlx_lm.models.cache import make_prompt_cache

            cache = make_prompt_cache(lm)
        out = fim._logits(lm(prompt, cache=cache))
        mx.eval(out)
        tok = mx.argmax(out[:, -1], axis=-1, keepdims=True)
        counter = Counter()
        counter.wrap(scope, ("flag", "lookup", "current"))
        try:
            for _ in range(steps):
                out = fim._logits(lm(tok, cache=cache))
                mx.eval(out)
                tok = mx.argmax(out[:, -1], axis=-1, keepdims=True)
        finally:
            counter.restore()
    per_step = counter.total() / steps
    print(
        f"family {family}: layers {layers}, scope reads per decode forward {per_step:.1f}"
    )
    for (name, key), n in sorted(counter.calls.items(), key=lambda kv: -kv[1]):
        print(f"  {name:8s} {key:24s} {n / steps:8.1f} per forward")
    if layers:
        print(
            f"calls per layer {per_step / layers:.2f}; scaled to 64 layers: {per_step / layers * 64:.0f} per decode forward"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "qwen35"))
