"""Dense attention + SwiGLU families on the round driver: every decoding row in ONE forward (``DenseBatch``).

The generic layer calls the model once per row per step (solo == concurrent by construction, but c rows cost c
calls). ``DenseBatch`` keeps the same decoding-batch interface (``join`` / ``leave`` / ``cut_out`` / ``arrays`` /
``forward`` / ``commit``) and runs all rows through one forward:

- KV lives in ragged slot buffers (``batch.Slots``): one scatter writes every row's new keys. bf16 KV: attention is
  one stock ``sdpa_vector`` call per row and window position over exactly the keys that position sees (the call a
  lone one-token decode makes, so a position's bits do not depend on its window or on the other rows; a window of
  T positions costs T calls per layer). int8 KV: one ``ragged_decode_attention`` launch (``per_head``) reads each
  row's own length, for every window width alike;
- every projection of a quantized layer is ``row_exact_qmv.quantized_linear``: row ``r`` of the output equals the
  stock one-row ``quantized_matmul`` of ``x[r]`` bit for bit, whatever rows share the call, so a row's projections are
  the same bits as a lone decode (solo == concurrent, and the same arithmetic as the text fast path);
- norms, RoPE (per-row positions), the SwiGLU activation and the head use the model's own ops.

The structural probe ``supports`` accepts any model whose decoder layers are RMSNorm + q/k/v/o attention (biases
allowed, no q/k norm, no gate, no window) + SwiGLU MLP: Qwen2.5 and Llama (the bias flag is just a projection
property). It never looks at a ``model_type`` string.
"""

from __future__ import annotations

from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn

from ..arch.plan_build import build_plan, text_config
from ..blocks import registry
from ..blocks.decoder import decoder_parts
from ..blocks.kv import slot_attention
from ..blocks.linear import head_linear, head_rows, row_exact
from ..blocks.mlp import DenseMLP
from ..blocks.native import unwrap
from .batch import MAX_WINDOW, KVPlan, Slots
from .decode_set import DecodeSet
from .lora import RowLoRALinear

_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def _base(lin: Any) -> Any:
    """The projection under a per-row LoRA wrapper (``lora.RowLoRALinear``), else ``lin``."""
    return lin.base if isinstance(lin, RowLoRALinear) else lin


def adapter_linear(bank: Any, adapters: list, T: int) -> Any:
    """``row_exact`` plus each row's own adapter delta: row ``b`` owns tokens ``b * T .. (b + 1) * T`` of the
    flattened window. The base projection is the row-exact one (a row's bits do not depend on the others); a row's
    delta is computed from its own tokens alone (``(x @ A) @ B``, the generic layer's arithmetic), so solo ==
    concurrent for rows with the same or different adapters. Rows without an adapter get the base result."""

    def linear(lin: Any, x: mx.array) -> mx.array:
        path = lin._path if isinstance(lin, RowLoRALinear) else None
        y = row_exact(_base(lin), x)
        if path is None:
            return y
        parts, hit = [], False
        for b, adapter in enumerate(adapters):
            yb = y[b * T : (b + 1) * T]
            weights = bank.rows_of(adapter).get(path) if adapter else None
            if weights is not None:
                a, bb, scale = weights
                xb = x[b * T : (b + 1) * T]
                yb = yb + (scale * ((xb @ a) @ bb)).astype(x.dtype)
                hit = True
            parts.append(yb)
        return mx.concatenate(parts) if hit else y

    return linear


def _parts(lm: Any) -> tuple[Any, Any]:
    """(decoder body with ``embed_tokens`` / ``layers`` / ``norm``, the module that owns ``lm_head`` or None).

    ``lm`` is the driver's language model (body in ``.model``)."""
    return decoder_parts(lm)


_FALLBACK = {("attention", "plain_gqa"), ("mlp", "swiglu_dense")}


# Registered and CPU-proven, but not adopted by the dense layer until a real token-identity run passes on a checkpoint
# that uses it (geglu_dense: only Gemma carries it, and Gemma's sandwich norms keep it on the generic layer anyway);
# such a model keeps the generic layer.
_UNPROVEN: set[tuple[str, str]] = {
    ("mlp", "geglu_dense"),
    ("attention", "staged_gqa"),
    ("attention", "kv_shared_attention"),
    ("mlp", "plain_mlp"),
    ("mlp", "gated_mlp"),
}


def _executable(block: str, kind: str) -> bool:
    """A block this forward can run: a registered class, or the built-in plain GQA / SwiGLU path."""
    if (block, kind) in _UNPROVEN:
        return False
    return registry.get(block, kind) is not None or (block, kind) in _FALLBACK


def unsupported(lm: Any) -> str | None:
    """Why the dense layer cannot serve ``lm`` (None when it can), derived from the layer plan: the first plan
    choice that is unsupported or has no executable block, by name, so the engagement log and the fallback counter
    say what blocks the packed blocks instead of a bare False."""
    try:
        body, top = _parts(lm)
        layers = list(body.layers)
        body.embed_tokens, body.norm  # noqa: B018
    except (AttributeError, TypeError):
        return "no decoder body (embed_tokens / layers / norm) found"
    if not layers:
        return "no decoder layers"
    plan = build_plan(lm, text_config(top))
    for i, (layer, spec) in enumerate(zip(layers, plan.layers, strict=True)):
        attn = getattr(layer, "self_attn", None)
        if attn is None and getattr(layer, "linear_attn", None) is None:
            return f"layer {i} is not attention + MLP (self_attn / mlp missing)"
        if getattr(layer, "mlp", None) is None:
            return f"layer {i} is not attention + MLP (self_attn / mlp missing)"
        if not spec.mlp.unsupported and registry.get("mlp", spec.mlp.kind) is not None:
            # the bind-time bit-equality self-check, so a refused block keeps this layer off the dense path
            try:
                registry.bind("mlp", spec.mlp.kind, unwrap(layer.mlp), None, i)
            except registry.BindRefusedError as exc:
                return f"layer {i} mlp: {exc}"
        for block, choice in (("attention", spec.attention), ("mlp", spec.mlp)):
            if choice.unsupported:
                return f"layer {i} {block}: {choice.unsupported}"
            if not _executable(block, choice.kind):
                seen = [
                    n
                    for n in ("q_norm", "k_norm", "sinks", "window_size")
                    if attn is not None and hasattr(attn, n)
                ]
                note = f" ({', '.join(seen)})" if block == "attention" and seen else ""
                return f"layer {i} {block} {choice.kind} has no executable block{note}"
        if not all(
            hasattr(layer, n) for n in ("input_layernorm", "post_attention_layernorm")
        ):
            return (
                f"layer {i} lacks the pre-norm pair (input / post_attention layernorm)"
            )
        if any(
            hasattr(layer, n)
            for n in ("pre_feedforward_layernorm", "post_feedforward_layernorm")
        ):
            return f"layer {i} has feed-forward sandwich norms"
        if spec.attention.kind in ("plain_gqa", "qk_norm_gqa"):
            # the ragged slot kernels take head_dim a multiple of 32, whichever class runs the attention
            from yunshu_engine.blocks.attn_plain import head_counts

            try:
                d = int(cast(Any, attn).q_proj.weight.shape[0]) // head_counts(attn)[0]
            except AttributeError as exc:
                return f"layer {i} attention head counts not readable ({exc})"
            if d % 32 or getattr(attn, "head_dim", d) != d:
                return f"layer {i} head_dim {d} is not a multiple of 32 (or differs from the declared one)"
    return None


def supports(lm: Any) -> bool:
    """True when every decoder layer is the dense attention + SwiGLU block this layer implements."""
    return unsupported(lm) is None


def rows_unexact(lm: Any) -> str | None:
    """Why the projections are not all affine ``QuantizedLinear`` (bf16/fp16 scales) or bf16 float projections, or None: only then
    the row-exact kernels (and, for a float projection, the multi-row GEMV or one stock call per row) give a row the bits of a
    one-row decode whatever shares the call. A fp16 / fp32 projection stays on the generic per-row layer."""
    body, _top = _parts(lm)
    for i, layer in enumerate(body.layers):
        try:
            projections = (
                ("q_proj", _base(layer.self_attn.q_proj)),
                ("k_proj", _base(layer.self_attn.k_proj)),
                ("v_proj", _base(layer.self_attn.v_proj)),
                ("o_proj", _base(layer.self_attn.o_proj)),
                ("gate_proj", _base(layer.mlp.gate_proj)),
                ("up_proj", _base(layer.mlp.up_proj)),
                ("down_proj", _base(layer.mlp.down_proj)),
            )
        # a family whose attention / MLP is spelled another way (latent q, fused gate_up ...)
        except AttributeError as exc:
            return f"layer {i} has no plain q/k/v/o + gate/up/down projections ({exc})"
        for name, lin in projections:
            if not isinstance(lin, nn.QuantizedLinear):
                # a bf16 projection is row-exact per projection (blocks.linear.float_rows): the multi-row GEMV on the shapes whose
                # stock one-row kernel it repeats, one stock one-row call per row on the others (K not a multiple of 128, split-K
                # shapes, a float32 bias), the same bits as a lone decode either way. fp16 / fp32 weights stay generic: the ragged
                # slot attention takes bf16 only, and the masked stock attention it would fall back to is not row-invariant
                weight = getattr(lin, "weight", None)
                if weight is None or weight.dtype != mx.bfloat16:
                    return f"layer {i} {name} is not quantized and not bf16 (the ragged slot attention takes bf16; a batched float GEMM is not row-exact)"
                continue
            if getattr(lin, "mode", "affine") != "affine":
                return f"layer {i} {name} quantization mode {lin.mode!r} is not affine"
    return None


_PLAIN_ROPE_LIBRARIES = ("mlx.nn", "mlx_lm.")


def vlm_text_stack_refusal(lm: Any) -> str | None:
    """Why the text stack of a vision-language checkpoint cannot decode on the dense layer (None when it can). The dense layer reads
    ``embed_tokens`` / ``layers`` / ``norm`` and rotates keys by the row's cache offset, so a stack whose positions are not the offset
    (multimodal rotary: Qwen2/2.5/3-VL add per-row ``rope_deltas``) or whose embeddings are not the token table's (scaled / merged) must
    keep its own forward. Read from the attention's rope class: the nn / mlx-lm rotary classes take ``rope(x, offset=...)`` and nothing else."""
    try:
        body, _ = _parts(lm)
        layers = list(body.layers)
    except (AttributeError, TypeError):
        return "no decoder body (embed_tokens / layers / norm) found"
    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        rope = getattr(attn, "rope", None) if attn is not None else None
        if rope is None:
            rope = getattr(attn, "rotary_emb", None) if attn is not None else None
        if rope is None:
            return f"layer {i} attention has no rope module"
        library = type(rope).__module__
        if not library.startswith(_PLAIN_ROPE_LIBRARIES):
            return f"layer {i} rope is {type(rope).__name__} of {library} (positions that are not the cache offset)"
    for holder in (lm, getattr(lm, "model", None)):
        if holder is not None and any(
            hasattr(holder, n) for n in ("rope_deltas", "_rope_deltas", "position_ids")
        ):
            return "the text stack carries per-row rope deltas / position ids"
    return None


def new_row_cache(lm: Any) -> list:
    """A fresh prompt cache of the language model: its own ``make_cache`` (mlx-lm models, the text wrapper), else mlx-vlm's prompt cache for the
    stack (an mlx-vlm ``LanguageModel`` has no ``make_cache``: the generic layer builds its rows' caches the same way)."""
    make = getattr(lm, "make_cache", None)
    if callable(make):
        return cast(list, make())
    from .generic import new_cache

    return new_cache(lm)


def rows_exact(lm: Any) -> bool:
    return rows_unexact(lm) is None


def why_not(lm: Any) -> str | None:
    """The first reason the dense layer is unsupported for ``lm`` (structure, then row-exactness), or None."""
    return unsupported(lm) or rows_unexact(lm)


class DenseBatch(DecodeSet):
    """The decoding rows of a dense target, one forward for all of them (see the module docstring).

    Same interface as ``GenericBatch``; ``forward`` returns logits ``[N, V]`` (the generic layer's identity head)."""

    shared_buffers = True

    def __init__(
        self, language_model: Any, kv_format: str = "bf16", kernel: bool | None = None
    ):
        if kv_format not in ("bf16", "int8"):
            raise ValueError(f"dense round driver: unknown KV format {kv_format!r}")
        self.lm = language_model
        self.kv_format = kv_format
        self.body, self.top = _parts(language_model)
        self.layers = list(self.body.layers)
        self.slots = Slots(len(self.layers), kv_format)
        self.rows: list = []
        self.want_hidden = False
        self.hidden: mx.array | None = None
        # the driver times each drafting row's forward on its own when several rows share a round; one forward
        # serves every row here, so there is no per-row time (None: the shared step time is used)
        self.time_rows = False
        self.row_s: list = []
        # id(row) -> its window length in the last forward
        # keys stored per row, optimistic: the driver's lone-row pipelining builds step k + 1 before step k commits
        self._len: dict[int, int] = {}
        self.head = head_linear(self.body, self.top)
        plan = build_plan(language_model, text_config(self.top))
        cfg = text_config(self.top)
        self._attn: list = []
        self._mlp: list = []
        for i, (layer, spec) in enumerate(zip(self.layers, plan.layers, strict=True)):
            module = getattr(layer, "self_attn", None)
            if module is None:
                module = getattr(layer, "linear_attn", None)
            module = unwrap(
                module
            )  # the decode blocks read the original, never the prefill wrapper
            self._attn.append(
                registry.bind("attention", spec.attention.kind, module, cfg, i)
                if registry.get("attention", spec.attention.kind) is not None
                else None
            )
            self._mlp.append(
                registry.bind("mlp", spec.mlp.kind, unwrap(layer.mlp), cfg, i)
                if registry.get("mlp", spec.mlp.kind) is not None
                else None
            )
        # the Metal ragged kernel needs a GPU; the CPU reference (tests) reads the same slot buffers
        self.kernel = (mx.default_device() == mx.gpu) if kernel is None else kernel
        self.trace: list | None = (
            None  # (stage, array) after each stage when a list is set (diagnostics)
        )

    # ── membership ───────────────────────────────────────────────────────
    def join(self, rows: list) -> None:
        """Move prefilled rows (``cache`` / ``n`` set) into the slot buffers."""
        if not rows:
            return
        self._check_adapters(rows)
        self._alloc_slots(rows)
        for i in range(len(self.layers)):
            self._store_layer(i, rows)
        for row in rows:
            row.cache = None
            self._len[id(row)] = int(row.n)
        self.rows.extend(rows)

    def _bank(self) -> Any:
        return getattr(self.lm, "row_adapters", None)

    @staticmethod
    def _adapter_of(row: Any) -> str | None:
        return getattr(getattr(row, "req", None), "adapter", None)

    def _check_adapters(self, rows: list) -> None:
        """A row's adapter must target only the projections this layer applies it to (not the head or the
        embedding): a delta that would be dropped silently is refused."""
        bank = self._bank()
        for row in rows:
            adapter = self._adapter_of(row)
            if not adapter:
                continue
            if bank is None:
                raise ValueError("dense round driver: no LoRA adapter bank")
            for path in bank.weights.get(adapter, {}):
                if not path.endswith(_PROJECTIONS):
                    raise ValueError(
                        f"LoRA adapter {adapter!r} targets {path!r}, which the dense layer does not apply"
                    )

    def cut_out(self, row: Any) -> None:
        """Give ``row`` its own prompt cache back (copied out of the slots) holding ``row.n`` positions."""
        if (
            row.cache is not None
            or row.slot is None
            or row.n < 1
            or id(row) not in self._len
        ):
            return
        cache = new_row_cache(self.lm)
        for i, c in enumerate(cache):
            got = self.slots.read_prefix(i, row.slot, row.n)
            if got is None:
                raise RuntimeError("dense batch: layer without keys")
            if self.slots.int8:
                from ..kernels.int8_kv import Int8KVCache

                c = cache[i] = Int8KVCache()
                c.keys, c.values, c.k_scales, c.v_scales = got
            else:
                c.keys, c.values = got
            c.offset = int(row.n)
        row.cache = cache

    def take(self, row: Any) -> None:
        self.join([row])

    def moving_bytes(self, row: Any) -> int:
        return self._slot_moving_bytes(row)

    def leave(self, gone: list) -> None:
        self.close_windows(gone)
        ids = {id(r) for r in gone}
        for r in gone:
            self._len.pop(id(r), None)
        member = {id(x) for x in self.rows}
        for r in gone:
            if id(r) in member and r.slot is not None:
                self.slots.release(r.slot)
            r.slot = None
        self.rows = [r for r in self.rows if id(r) not in ids]
        if not self.rows:
            # an idle batch holds no KV: the next rows size the buffers to themselves
            self.slots = Slots(len(self.layers), self.kv_format)

    @property
    def cache(self) -> list | None:
        return None  # rows decode in shared slots, not in caches of their own

    def arrays(self) -> list:
        return cast(list, self.slots.arrays())

    def can_trim(self, extra: int = 0, row: Any = None) -> bool:
        """A window of ``extra`` more positions fits the tile; its rejected tail is cut by ``commit_window``
        (the row's key count drops and the next step overwrites those slots)."""
        return int(extra) <= MAX_WINDOW

    # ── one decode step ──────────────────────────────────────────────────
    def _tap(self, stage: str, a: mx.array) -> None:
        if self.trace is not None:
            self.trace.append((stage, a))

    def forward(self, lens: list[int], tokens: mx.array) -> mx.array:
        """Every row's window (``lens[b]`` tokens back to back in ``tokens`` [N]) through the decoder; logits ``[N, V]``
        in row / window order. KV is appended for every window position (``commit`` keeps what the row accepted)."""
        if len(lens) != len(self.rows) or any(int(n) < 1 for n in lens):
            raise ValueError("dense round driver needs a nonempty window per row")
        lens = [int(n) for n in lens]
        T = max(lens)
        if T > MAX_WINDOW:
            raise ValueError("decode window longer than the tile window")
        for r, n in zip(self.rows, lens, strict=True):
            self.hold(r, n)
        self.hidden = None
        self.row_s = [None] * len(lens)
        n0 = [self._len[id(r)] for r in self.rows]
        self.slots.reserve(max(n0) + T + 1)
        plan = KVPlan.make([r.slot for r in self.rows], n0, T)
        plan.offsets = mx.array([int(n) for n in n0], dtype=mx.int32)
        for r, n in zip(self.rows, lens, strict=True):
            self._len[id(r)] += n  # the next step may be built before this one commits
        if any(n != T for n in lens):
            # right-pad every window to T (padding repeats the row's last token, its keys are never read)
            parts, at = [], 0
            for n in lens:
                w = tokens[at : at + n]
                parts.append(
                    w if n == T else mx.concatenate([w, mx.repeat(w[-1:], T - n)])
                )
                at += n
            padded = mx.concatenate(parts)
        else:
            padded = tokens
        x = self.body.embed_tokens(padded)  # [B*T, D]
        bank = self._bank()
        adapters = [self._adapter_of(r) for r in self.rows]
        linear = (
            adapter_linear(bank, adapters, T)
            if bank is not None and any(adapters)
            else row_exact
        )
        for i, layer in enumerate(self.layers):
            h = layer.input_layernorm(x)
            block = self._attn[i]
            a = (
                block(h, plan, linear, self.slots)
                if block is not None
                else slot_attention(
                    unwrap(layer.self_attn),
                    h,
                    i,
                    plan,
                    self.slots,
                    linear,
                    self.kernel,
                )
            )
            self._tap(f"{i}.attn", a)
            x = x + a
            h = layer.post_attention_layernorm(x)
            mlp = self._mlp[i]
            f = (
                mlp.rows(h, linear)
                if mlp is not None
                else DenseMLP(unwrap(layer.mlp)).rows(h, linear)
            )
            self._tap(f"{i}.mlp", f)
            x = x + f
            self._tap(f"{i}.out", x)
        x = self.body.norm(x)
        logits = head_rows(self.body, self.head, x)
        if any(n != T for n in lens):
            keep = [b * T + t for b, n in enumerate(lens) for t in range(n)]
            logits = mx.take(logits, mx.array(keep, dtype=mx.int32), axis=0)
        return cast(mx.array, logits)

    # -- the open window of a row (DecodeSet): its length, held by ``forward`` when the positions are counted ----

    def _abort_window(self, row: Any, handle: int) -> None:
        """Forget the window's positions: the forward counts them before the layers run."""
        if id(row) in self._len:
            self._len[id(row)] = int(row.n)

    def _commit_window(self, row: Any, handle: int, path: Any) -> None:
        u = len(path)
        row.n += u
        # a rejected window tail: the next step overwrites its keys
        self._len[id(row)] -= handle - u


__all__ = ["DenseBatch", "rows_exact", "supports", "unsupported", "why_not"]
