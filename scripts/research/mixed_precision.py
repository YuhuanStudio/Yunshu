"""One model whose classes of operation compute in exact float32 or in bf16 with the stock mlx-vlm kernels, chosen class by class and layer by layer.

The model is the stock mlx-vlm one, every float parameter widened (``kldcap.teacher``). A class that is ``low`` is the original bf16 module: its
inputs are rounded to bf16, the stock kernels run, its output is widened. ``residual`` rounds what every decoder layer returns. The decode forward
of one token goes through the same modules: upstream's own single-token path (``_batch_invariant_decode``) is switched off."""

from __future__ import annotations

import copy
import os

os.environ["MLX_ENABLE_TF32"] = "0"  # read when mlx is loaded
# MLX's int8 activations (its default for 4 / 6 / 8 bit from 32 rows) are off in the engine (YUNSHU_MLX_INT8_QMM): off here too
os.environ.setdefault("MLX_ENABLE_INT8_QMM", "0")

CLASSES = {  # class of operation -> where a decoder layer (or, for ``head``, the model) has it
    "gdn": ("linear_attn",),
    "attention": ("self_attn",),
    "hyper": ("attn_hyper_connection", "mlp_hyper_connection"),
    "ple": ("ple",),
    "router": ("mlp.gate",),
    "experts": ("mlp.switch_mlp",),
    "residual": (),
    "head": (),
}
ALL = frozenset(CLASSES)


class Mixed:
    def __init__(self, model: str, tf32: bool = False):
        import mlx.core as mx
        import mlx.nn as nn
        from kldcap import capture, exactgdn, teacher
        from mlx_vlm import load
        from transformers import AutoTokenizer

        os.environ["MLX_ENABLE_TF32"] = str(
            int(tf32)
        )  # the teacher module sets 0; MLX reads it at the first matmul
        self.mx = mx
        mx.set_cache_limit(4 << 30)  # as the teacher: without it one run grew to 107 GB
        mx.set_memory_limit(80 << 30)
        self.tok = AutoTokenizer.from_pretrained(capture.tokenizer_dir(model))
        net, _ = load(model)
        self.net = net
        self.lm = lm = net.language_model
        object.__setattr__(lm, "_batch_invariant_decode", None)
        self.layers = list(lm.model.layers)

        def clone(m):
            """The module with containers of its own over the same arrays."""
            new = copy.copy(m)
            for k, v in m.items():
                if isinstance(v, nn.Module):
                    new[k] = clone(v)
                elif isinstance(v, list) and v and isinstance(v[0], nn.Module):
                    new[k] = [clone(x) for x in v]
            return new

        low = [clone(layer) for layer in self.layers]
        low_model = {
            k: clone(getattr(h, k))
            for h, k in ((lm, "lm_head"), (lm.model, "hyper_connection_mixer"))
        }
        # the exact attention and recurrence are patches of shared functions: off while a bf16 module is called
        stock_sdpa = mx.fast.scaled_dot_product_attention
        capture.upcast_attention([0])
        exact_sdpa = mx.fast.scaled_dot_product_attention
        gdn = list(exactgdn.find_modules())
        before = [dict(vars(m)) for m in gdn]
        fast_before = getattr(mx.fast, "gated_delta_update", None)
        capture.exact_gdn(capture.detect_arch(model, decode=True))
        after = [dict(vars(m)) for m in gdn]
        fast_after = getattr(mx.fast, "gated_delta_update", None)
        teacher.widen(lm)

        def arithmetic(kind: str) -> None:
            mx.fast.scaled_dot_product_attention = (
                exact_sdpa if kind == "exact" else stock_sdpa
            )
            if fast_before is not None:
                mx.fast.gated_delta_update = (
                    fast_after if kind == "exact" else fast_before
                )
            for m, state in zip(gdn, after if kind == "exact" else before, strict=True):
                for k, v in state.items():
                    if vars(m).get(k) is not v:
                        setattr(m, k, v)

        self.to = to = self._to
        bf, fp = mx.bfloat16, mx.float32

        class Low(nn.Module):
            """A bf16 module in an exact model: inputs rounded, stock kernels, outputs widened."""

            def __init__(self, inner):
                super().__init__()
                object.__setattr__(self, "inner", inner)

            def __call__(self, *args, **kw):
                arithmetic("stock")
                try:
                    got = self.inner(
                        *to(args, bf),
                        **{k: v if k == "cache" else to(v, bf) for k, v in kw.items()},
                    )
                finally:
                    arithmetic("exact")
                return to(got, fp)

            def __getattr__(self, name):
                return getattr(object.__getattribute__(self, "inner"), name)

        class Plain(nn.Module):
            """A float32 module with MLX's own kernels in place of the exact patches."""

            def __init__(self, inner):
                super().__init__()
                object.__setattr__(self, "inner", inner)

            def __call__(self, *args, **kw):
                arithmetic("stock")
                try:
                    return self.inner(*args, **kw)
                finally:
                    arithmetic("exact")

            def __getattr__(self, name):
                return getattr(object.__getattribute__(self, "inner"), name)

        class Rounded(nn.Module):
            """A layer whose output is rounded to bf16 (the residual stream as it is served)."""

            def __init__(self, inner):
                super().__init__()
                object.__setattr__(self, "inner", inner)

            def __call__(self, *args, **kw):
                return to(to(self.inner(*args, **kw), bf), fp)

            def __contains__(self, name):
                return name in object.__getattribute__(self, "inner")

            def __getattr__(self, name):
                return getattr(object.__getattribute__(self, "inner"), name)

        # (class, layer) -> [(holder, name, exact module, bf16 module, fp32 module with MLX's kernels)]
        self.places: dict = {}
        for i, (layer, source) in enumerate(zip(self.layers, low, strict=True)):
            for cls, paths in CLASSES.items():
                for path in paths:
                    holder, other = layer, source
                    *up, name = path.split(".")
                    for u in up:
                        holder, other = (
                            getattr(holder, u, None),
                            getattr(other, u, None),
                        )
                    if holder is not None and name in holder:
                        self.places.setdefault((cls, i), []).append(
                            (
                                holder,
                                name,
                                holder[name],
                                Low(other[name]),
                                Plain(holder[name]),
                            )
                        )
        self.head = [
            (h, k, h[k], Low(low_model[k]))
            for h, k in ((lm, "lm_head"), (lm.model, "hyper_connection_mixer"))
        ]
        self.rounded = [Rounded(layer) for layer in self.layers]
        self.low_now: frozenset = frozenset()

    def wide_matmuls(self, mode: str | None) -> None:
        """Every quantized matmul of a float32 module as a tensor-unit kernel could do it at the bf16 price: bf16 input, float32 sum, NOT rounded.

        ``rounded``: weights dequantized to bf16 as MLX's bf16 kernel does; ``exact``: weights in float32; None: MLX's own. This emulates the
        arithmetic (it is slow); bf16 modules (``Low``) keep MLX's kernels."""
        import mlx.nn as nn

        mx, bf, fp = self.mx, self.mx.bfloat16, self.mx.float32
        switch = next(
            type(spot[2].up_proj)
            for (cls, _), spots in self.places.items()
            if cls == "experts"
            for spot in spots
        )
        if not hasattr(self, "_calls"):
            self._calls = {c: c.__call__ for c in (nn.QuantizedLinear, switch)}
        linear, gather = self._calls[nn.QuantizedLinear], self._calls[switch]

        def weights(m):
            t = bf if mode == "rounded" else fp
            return mx.dequantize(
                m.weight,
                m.scales.astype(t),
                m.biases.astype(t),
                group_size=m.group_size,
                bits=m.bits,
            ).astype(fp)

        def one(m, x):
            if x.dtype != fp:
                return linear(m, x)
            y = x.astype(bf).astype(fp) @ weights(m).T
            return y + m["bias"] if "bias" in m else y

        def many(m, x, indices, sorted_indices=False):
            if x.dtype != fp:
                return gather(m, x, indices, sorted_indices=sorted_indices)
            return mx.gather_mm(
                x.astype(bf).astype(fp),
                weights(m).swapaxes(-1, -2),
                rhs_indices=indices,
                sorted_indices=sorted_indices,
            )

        nn.QuantizedLinear.__call__ = one if mode else linear
        switch.__call__ = many if mode else gather

    def _to(self, x, dtype):
        mx = self.mx
        if isinstance(x, mx.array):
            return x.astype(dtype) if mx.issubdtype(x.dtype, mx.floating) else x
        if isinstance(x, (list, tuple)):
            return type(x)(self._to(y, dtype) for y in x)
        return x

    def set(self, low=(), exact_from: int | None = None, plain=()) -> None:
        """``low`` classes compute in bf16. ``exact_from``: they do so only in the layers before it, and everything after it is exact.
        ``plain`` classes compute in fp32 with MLX's own kernels."""
        low = frozenset(low)
        last = len(self.layers) if exact_from is None else exact_from
        for (cls, i), spots in self.places.items():
            for holder, name, exact, bf, own in spots:
                holder[name] = (
                    bf if cls in low and i < last else own if cls in plain else exact
                )
        for holder, name, exact, bf in self.head:
            holder[name] = bf if "head" in low and exact_from is None else exact
        self.lm.model.layers = [
            self.rounded[i] if "residual" in low and i < last else layer
            for i, layer in enumerate(self.layers)
        ]

    # ---- state -----------------------------------------------------------------------------------------------------------------------

    def map_cache(self, cache, fn) -> None:
        mx = self.mx

        def walk(v, name):
            if isinstance(v, mx.array):
                return fn(v, name)
            if isinstance(v, (list, tuple)):
                return type(v)(walk(x, name) for x in v)
            return v

        for c in cache:
            for k, v in list(vars(c).items()):
                if k != "offset":
                    setattr(c, k, walk(v, k))

    def cast(self, cache, dtype) -> None:
        self.map_cache(cache, lambda a, _: self._to(a, dtype))

    def spread(self, cache, n: int) -> None:
        """A cache of one row becomes one of ``n`` equal rows."""

        def rows(a, name):
            if a.ndim == 0:
                return a
            axis = 1 if name == "index_position_ids" and a.ndim == 3 else 0
            return self.mx.repeat(a, n, axis=axis) if a.shape[axis] == 1 else a

        self.map_cache(cache, rows)

    def ids(self, tools, question) -> list[int]:
        from yunshu_engine.arch.qwen4 import qwen4_chat

        text = qwen4_chat.render(
            [{"role": "user", "content": question}],
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return [int(t) for t in self.tok.encode(text, add_special_tokens=False)]

    def prompt(self, ids, cuts=(), before_span=None):
        """(log-probs at the last position, cache). ``before_span(cache, k, of)`` may change the arithmetic and the state before span ``k``."""
        mx = self.mx
        cache = self.lm.make_cache()
        edges = [0, *cuts, len(ids)]
        spans = list(zip(edges, edges[1:], strict=False))
        for k, (a, b) in enumerate(spans):
            if before_span:
                before_span(cache, k, len(spans))
            got = self.lm(mx.array([ids[a:b]]), cache=cache)
            last = self.logprobs(got)[:, -1]
            mx.eval(last, [v for c in cache for v in self._arrays(c)])
        return last, cache

    def _arrays(self, c):
        out = []
        self.map_cache([c], lambda a, _: out.append(a) or a)
        return out

    def logprobs(self, got):
        mx = self.mx
        lg = (got.logits if hasattr(got, "logits") else got).astype(mx.float32)
        return lg - mx.logsumexp(lg, axis=-1, keepdims=True)

    def pick(self, lp, key, top_p=0.95, top_k=20):
        """One token a row at temperature 1: the nucleus of ``top_p``, then at most ``top_k`` of it (the order of mlx-lm's sampler)."""
        mx = self.mx
        order = mx.argpartition(-lp, top_k, axis=-1)[:, :top_k]
        best = mx.take_along_axis(lp, order, axis=-1)
        rank = mx.argsort(-best, axis=-1)
        order, best = (mx.take_along_axis(x, rank, axis=-1) for x in (order, best))
        p = mx.exp(best)
        keep = mx.cumsum(p, axis=-1) - p < top_p
        choice = mx.random.categorical(
            mx.where(keep, best, mx.array(-float("inf"))), axis=-1, key=key
        )
        return mx.take_along_axis(order, choice[:, None], axis=-1)

    def sample(self, last, cache, n: int, tokens: int, seed: int) -> list[list[int]]:
        """``n`` continuations of one prompt with the arithmetic that is set now. The cache is used up."""
        mx = self.mx
        self.spread(cache, n)
        lp = mx.repeat(last, n, axis=0)
        ends = {
            int(t)
            for name in ("<|im_end|>", "<|endoftext|>")
            for t in self.tok.encode(name, add_special_tokens=False)[:1]
        }
        out: list[list[int]] = [[] for _ in range(n)]
        done = [False] * n
        key = mx.random.key(seed)
        for step in range(tokens):
            key, sub = mx.random.split(key)
            token = self.pick(lp, sub)
            for r, t in enumerate(token[:, 0].tolist()):
                if not done[r]:
                    done[r] = t in ends
                    if not done[r]:
                        out[r].append(t)
            if all(done) or step + 1 == tokens:
                break
            lp = self.logprobs(self.lm(token, cache=cache))[:, -1]
            mx.eval(lp)
        return out
