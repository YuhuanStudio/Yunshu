# Upstream (derived): ashhart/TensorFold (MIT) src/tensorfold/kernels/qwen/dense/v1/lane_qmm.py @ 34bae79a
"""Row-invariant quantized projections for the round driver (any row count).

TensorFold's lane matmul (``kernels.tensorfold.lane_qmm``, MIT) multiplies bf16
rows by MLX affine-quantized weights (2..8 bits) with hardware-selected cooperative tensor fragment layouts and a
per-group fma order fixed by the weight shape: a row's result has the same bits
whether it is alone or one of up to 128 rows in the call. ``LaneLinear`` holds
a projection in the kernel's layout (weight tiled 32 columns wide, group-major
(scale, bias) pairs — the same bytes as the checkpoint's weight, scales and
biases, so memory does not grow) and cuts calls wider than 128 rows into
128-row pieces, so *every* call is row-invariant: decode rows, speculative
verify rows and prefill chunks packed into one forward get the bits each row
would get alone.

``convert`` swaps a language model's eligible ``nn.QuantizedLinear`` layers
(and, for tied embeddings, builds a lane head from the quantized embedding) —
the round driver's forward and every other caller of those modules then use it.
"""

from __future__ import annotations

import enum
import logging
from collections.abc import Callable
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .. import engagement
from ..kernels import arming, gdn_prefill, lane_qmv, nax_prefill
from ..kernels.tensorfold import lane_qmm
from .owned import unbound_class

logger = logging.getLogger(__name__)

_CALLS = engagement.cheap("lane_linear")
# one-row calls that took the precomputed plan (the "round driver idle" line reports it)
ONE_ROW_HITS = engagement.cheap("lane_one_row_plan")
PIECE = 512  # prefill dispatch only; other lane callers retain the 128-row guard
NARROW = 256  # outputs below this run the lane matmul in prefill too
# checkpoint groups of 128 are read as two 64-groups with the scale and bias repeated
WIDE_GROUP = 128
# The stock-rows threshold (calls above it run MLX's own quantized matmul on the weight untiled for the call: the lane kernel
# reads the whole weight once per 128 rows, ~25% of a cold prefill) and the group-sum policy live in ``kernels.arming``.
# what the runner turns it on at (untiling the weight costs ~0.16 s a call; lane costs ~0.3 ms/token more)
STOCK_MIN_ROWS = 512
# == kernels.window_rows.MAX_ROWS (the row-exact qmv contract's widest window); callers pass their own
WINDOW_MAX_ROWS = 8


def eligible(module: Any) -> bool:
    """An affine bias-free-or-biased QuantizedLinear the lane kernel reads."""
    return unsupported_reason(module) is None


def unsupported_reason(module: Any) -> str | None:
    """The lane admission gate, with the property that keeps a projection on stock ops."""
    if unbound_class(type(module)) is not nn.QuantizedLinear:
        return f"projection class={type(module).__name__}, requires QuantizedLinear"
    if getattr(module, "mode", "affine") != "affine":
        return f"quantization mode={module.mode}, requires affine"
    if module.get("biases") is None:
        return "quantization biases absent, requires affine scale/bias pairs"
    if module.scales.dtype != mx.bfloat16:
        return f"scales dtype={module.scales.dtype}, requires bfloat16"
    bits, group = int(module.bits), int(module.group_size)
    if group == WIDE_GROUP:
        group = group // 2  # read as two 64-groups sharing one scale and bias
    if not lane_qmm.readable(bits, group):
        return f"quantization bits={bits} group_size={module.group_size} not readable"
    if not lane_qmm.ready():
        return "lane_qmm device/ABI self-test not ready"
    n = int(module.weight.shape[0])
    k = int(module.weight.shape[1]) * 32 // bits
    tiled = n % lane_qmm.NT == 0
    if k % int(module.group_size) or k % 64 or n % 4:
        return f"projection K={k} N={n} group_size={module.group_size}: requires K aligned to group/64 and N to 4"
    if not lane_qmm.slice_offset_ok(n, k, bits, tiled=tiled):
        return f"projection K={k} N={n} bits={bits} tiled={tiled}: slice offset exceeds kernel limit"
    return None


def _note_stock_prefill(m: int, k: int, n: int, bits: int) -> None:
    """Counted: a NAX-device prefill matmul the NAX atoms and tails do not take (stock QMM instead)."""
    from .. import fallbacks

    fallbacks.record(
        "nax_prefill_shape",
        lambda: f"rows={m} K={k} N={n} bits={bits}: no NAX atom or tail, stock QMM",
    )


class LinearRoute(enum.Enum):
    """Which kernel a lane projection call takes. Chosen by ``linear_route`` from the call's shape and the armed mode,
    never from the model or its family (the first op of the shape-keyed route table, MODV2 T-78 / T-82)."""

    # split-invariant prefill, narrow/wide output, full-atom single launch
    SPLIT_NARROW_ATOM = "split_narrow_atom"
    SPLIT_NARROW_PIECE = (
        "split_narrow_piece"  # same outputs, at most one piece: the lane rows kernel
    )
    SPLIT_NARROW_LANE = (
        "split_narrow_lane"  # same outputs, more than one piece: lane only
    )
    # a projection split-invariant prefill cannot take: an error
    SPLIT_UNQUALIFIED = "split_unqualified"
    SPLIT_ATOM = "split_atom"  # full NAX atoms
    SPLIT_TAIL = "split_tail"  # M64 tail of the atom arithmetic
    STOCK_NARROW_ATOM = "stock_narrow_atom"  # stock-rows mode: narrow full atoms
    STOCK_ATOM = "stock_atom"
    STOCK_TAIL = "stock_tail"
    STOCK_QMM = (
        "stock_qmm"  # NAX device, no atom or tail takes the rows: stock QMM, counted
    )
    LANE_VECTOR = "lane_vector"  # one row on the lane layout: the vector kernel
    LANE_PIECE = "lane_piece"  # at most one piece of rows
    LANE_PIECES = "lane_pieces"  # more rows: the lane kernel in pieces
    # decode window: the vocabulary projection (quantized embedding read as a linear) over the window rows
    HEAD_ROWS = "head_rows"
    WINDOW_ROWS = (
        "window_rows"  # decode window: any other marked projection over the window rows
    )


def linear_route(
    m: int,
    k: int,
    n: int,
    bits: int,
    group: int,
    tiled: bool,
    *,
    split: bool,
    stock_rows: int,
    nt: int | None = None,
) -> LinearRoute:
    """The kernel for an ``m``-row call of a ``k`` x ``n`` projection. ``split`` is split-invariant prefill running
    (``span.split_active()`` in a prompt body); ``stock_rows`` is the armed stock-rows threshold (0: off); ``nt`` is the
    lane layout's columns per tile (None: not the lane layout).
    Each envelope is the owning kernel's own predicate (``nax_prefill``); this function only orders them."""
    R = LinearRoute
    if split:
        if n < NARROW or n >= 100_000:
            if nax_prefill.narrow_eligible(m, k, n, bits, group):
                return R.SPLIT_NARROW_ATOM
            return R.SPLIT_NARROW_PIECE if m <= PIECE else R.SPLIT_NARROW_LANE
        if not nax_prefill.split_eligible(m, k, n, bits, group, tiled):
            return R.SPLIT_UNQUALIFIED
        if nax_prefill.eligible(m, k, n, bits, group, tiled):
            return R.SPLIT_ATOM
        return R.SPLIT_TAIL
    if stock_rows and m > stock_rows:
        if nax_prefill.narrow_eligible(m, k, n, bits, group):
            return R.STOCK_NARROW_ATOM
        if nax_prefill.eligible(m, k, n, bits, group, tiled):
            return R.STOCK_ATOM
        if nax_prefill.tail_eligible(m, k, n, bits, group, tiled):
            return R.STOCK_TAIL
        if n >= NARROW:
            return R.STOCK_QMM
    if m == 1 and nt == lane_qmv.NT and lane_qmv.supports(n, k, bits, group, tiled):
        return R.LANE_VECTOR
    return R.LANE_PIECE if m <= PIECE else R.LANE_PIECES


def window_route(
    m: int,
    *,
    depth: int,
    marked: bool,
    head: bool,
    max_rows: int = WINDOW_MAX_ROWS,
) -> LinearRoute | None:
    """The window entry for an ``m``-row call, or None (the stock layer). ``depth`` is the open decode-window scope
    count, ``marked`` that the module was flagged by ``window_rows.mark``, ``head`` that it is the vocabulary head.
    ``max_rows`` is the kernels' own bound (``window_rows.MAX_ROWS``, passed by the caller: kernels import blocks late,
    never the reverse at call time); chosen by shape and armed scope, never by family."""
    if depth and marked and 1 < m <= max_rows:
        return LinearRoute.HEAD_ROWS if head else LinearRoute.WINDOW_ROWS
    return None


class PrefillRoute(enum.Enum):
    """Which kernel one prompt span of ``LaneLinear.prefill`` takes (``prefill_route``)."""

    LANE = "lane"  # narrow outputs: the lane kernel, whatever the cut
    ATOM_RUN = "atom_run"  # a run of full 512-row NAX atoms
    TAIL = "tail"  # a qualified short tail on the padded native loader
    STOCK = "stock"  # MLX's own quantized matmul on the untiled weight


def prefill_route(
    m: int, k: int, n: int, bits: int, group: int, tiled: bool
) -> PrefillRoute:
    """The kernel for one ``m``-row prompt span of a ``k`` x ``n`` projection (shape-keyed route table, second op)."""
    if n < NARROW:
        return PrefillRoute.LANE
    # the row bound is the engine's; atoms start at 512
    if (
        m % 512 == 0
        and m <= 4096
        and nax_prefill.eligible(max(m, 640), k, n, bits, group, tiled)
    ):
        return PrefillRoute.ATOM_RUN
    if nax_prefill.tail_eligible(m, k, n, bits, group, tiled):
        return PrefillRoute.TAIL
    return PrefillRoute.STOCK


class _OnePlan:
    """A one-row launch plan (``lane_qmm.one_row_plan``) behind a plain object: an nn.Module stores a tuple attribute as a parameter
    container, which costs a ``__getattr__`` per read."""

    __slots__ = ("plan", "qmv_sk", "validated")

    def __init__(self, plan: tuple | None, qmv_sk: int | None = None) -> None:
        self.plan = plan
        # K slices of the vector kernel (``lane_qmv``) when this projection's one-row call may use it, else None
        self.qmv_sk = qmv_sk
        # the lane plan is used once a full call has run (the vector kernel needs no validation)
        self.validated = False


class LaneLinear(nn.Module):
    """A quantized projection whose every call runs the row-invariant lane
    matmul (in 128-row pieces above 128 rows)."""

    # Per-module overrides (the drafter's split-K, a stacked tile width) are instance attributes. The defaults live on
    # the class: ``getattr(self, "sk", None)`` on an nn.Module that lacks the attribute runs ``Module.__getattr__`` and
    # raises inside it, twice per projection per decode step (994 calls a round on 27B, host profile 1126).
    nt = lane_qmm.NT
    sk: int | None = None
    # the one-row plan holder (``_OnePlan``), set by the first one-row call
    _one: Any = None

    def __init__(self, weight, scales, biases, bits: int, group_size: int, bias=None):
        super().__init__()
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.output_dims = int(weight.shape[0])
        self.input_dims = int(weight.shape[1]) * 32 // self.bits
        # 32-column tiles where the width allows (contiguous weight reads);
        # narrow projections (GDN in_proj_a/b) keep MLX's layout
        self.tiled = self.output_dims % lane_qmm.NT == 0
        self.weight = (
            lane_qmm.tile_weight(weight, lane_qmm.NT, self.group_size, bits=self.bits)
            if self.tiled
            else weight
        )
        self.sbt = lane_qmm.pack_scales(scales, biases)
        if bias is not None:
            self.bias = bias
        self.freeze()

    @classmethod
    def from_quantized(cls, linear: nn.QuantizedLinear) -> LaneLinear:
        scales, biases, group = linear.scales, linear.biases, int(linear.group_size)
        assert biases is not None  # eligible() requires affine weights with biases
        if group == WIDE_GROUP:
            # the same dequantized values: each 128-group's scale and bias serve both of its 64-groups
            scales, biases, group = (
                mx.repeat(scales, 2, axis=1),
                mx.repeat(biases, 2, axis=1),
                group // 2,
            )
        return cls(
            linear.weight, scales, biases, linear.bits, group, linear.get("bias")
        )

    def quantized_rows(self, ids: mx.array):
        """MLX-layout (weight, scales, biases) of the rows ``ids`` (draft vocabulary)."""
        n, kg = self.output_dims, self.input_dims // self.group_size
        if self.tiled:
            nt = lane_qmm.NT
            w = self.weight.reshape(n // nt, kg, nt, -1)
            rows = w[ids // nt, :, ids % nt, :]
            rows = rows.reshape(int(ids.shape[0]), -1)
        else:
            rows = mx.take(self.weight, ids, axis=0)
        sb = mx.take(self.sbt, ids, axis=1)  # (KG, n_ids, 2)
        return rows, sb[..., 0].T, sb[..., 1].T

    def _extra_repr(self) -> str:
        return (
            f"input_dims={self.input_dims}, output_dims={self.output_dims}, "
            f"bits={self.bits}, group_size={self.group_size}, lane"
        )

    def _rows(
        self, x2: mx.array, *, prefill_narrow: bool = False, cache_input=None
    ) -> mx.array:
        # 17..48 rows: 16-row threadgroup blocks (same bits per row as the
        # default 32-row block, 10-35% faster on projections up to ~20K wide;
        # the 248K-wide LM head is slower that way)
        m = int(x2.shape[0])
        # engagement counter "lane_linear": every lane projection that ran (read via engagement.cheap)
        _CALLS[0] += 1
        block = (
            32
            if prefill_narrow
            else (16 if 16 < m <= 48 and self.output_dims < 100_000 else None)
        )
        # arrays are items of the Module dict: indexing skips Module.__getattr__ (a Python call per read)
        return lane_qmm.lane_matmul(
            cache_input if cache_input is not None else x2,
            self["weight"],
            self["sbt"],
            tiled=self.tiled,
            nt=self.nt,
            group=self.group_size,
            row_block=block,
            row_limit=PIECE,
            # a per-module split (the drafter's) is tuned for draft rows, not for a
            # context-window projection (2047 rows at a warm hit: +18 ms TTFT)
            sk=self.sk if m <= 32 else None,
            prefill_narrow=prefill_narrow,
        )

    def stock(self) -> tuple[mx.array, mx.array, mx.array]:
        """The projection in MLX's own layout (weight, scales, biases): the
        tiling undone, the pairs split. Fresh buffers, meant to live for one
        layer of a prefill forward (``prefill``)."""
        weight = (
            lane_qmm.untile_weight(
                self.weight, lane_qmm.NT, self.group_size, bits=self.bits
            )
            if self.tiled
            else self.weight
        )
        scales = mx.contiguous(self.sbt[..., 0].T)
        biases = mx.contiguous(self.sbt[..., 1].T)
        return weight, scales, biases

    def prefill(self, xs: list[mx.array]) -> list[mx.array]:
        """Each of ``xs`` through MLX's quantized matmul, one call per array.

        Prefill spans are large enough that the lane kernel (128 rows a call,
        a weight read per piece, a per-group epilogue) runs at ~75% of stock
        matmul speed. A stock call's bits depend on its own row count, so the
        caller passes each prompt span as its own array: a prompt's prefill
        never depends on what shares the step. The weight is untiled once for
        all spans (a transient copy, not a second resident one). Qualified
        short tails instead pad only the input rows for the native tiled-weight
        loader and crop its output, avoiding a transient stock weight copy.

        Narrow projections (GDN ``in_proj_a`` / ``in_proj_b``, a few dozen
        outputs) are not span-invariant in the stock matmul (its kernel choice
        follows the row count), and cost nothing: they take the lane path, so
        a prompt's bits do not depend on how it was cut into spans."""
        stock = None
        out = []
        for x in xs:
            lead = x.shape[:-1]
            x2 = x.reshape(-1, self.input_dims)
            dtype = x2.dtype
            if dtype != mx.bfloat16:
                x2 = x2.astype(mx.bfloat16)
            route = prefill_route(
                int(x2.shape[0]),
                self.input_dims,
                self.output_dims,
                self.bits,
                self.group_size,
                self.tiled,
            )
            if route is PrefillRoute.LANE:
                out.append(self.lane_only(x))
                continue
            if route is PrefillRoute.ATOM_RUN:
                # a run of full 512-row atoms: the NAX tile kernel computes each row from its own row and the
                # weight (one 128-row tile config up to 4096 rows), so an atom's bits equal its run's
                y = self._atom(x2)
            elif route is PrefillRoute.TAIL:
                y = self._tail(x2)
            else:
                if stock is None:
                    stock = self.stock()
                y = self._stock_qmm(x2, stock)
            if "bias" in self:
                y = y + self["bias"]
            out.append(y.reshape(*lead, self.output_dims).astype(dtype))
        return out

    def _atom(self, x2: mx.array) -> mx.array:
        """Full NAX atoms (the one body of the prompt route tables: ``__call__`` and ``prefill``)."""
        return nax_prefill.matmul(x2, self.weight, self.sbt, bits=self.bits)

    def _tail(self, x2: mx.array) -> mx.array:
        """A qualified short tail on the padded native loader (the one body of both route tables)."""
        return nax_prefill.tail_matmul(x2, self.weight, self.sbt, bits=self.bits)

    def _stock_qmm(self, x2: mx.array, stock: Any = None) -> mx.array:
        """MLX's own quantized matmul on the untiled weight (``stock`` carries a layer's one untiling)."""
        weight, scales, biases = stock if stock is not None else self.stock()
        return mx.quantized_matmul(
            x2,
            weight,
            scales,
            biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )

    def lane_only(self, x: mx.array) -> mx.array:
        """The lane kernel for any row count, in PIECE-row pieces, never the
        stock / NAX prefill dispatch of ``__call__`` (whose bits follow the
        call's row count, and which the engine turns on for the upstream path)."""
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.input_dims)
        dtype = x2.dtype
        if dtype != mx.bfloat16:
            x2 = x2.astype(mx.bfloat16)
        y = mx.concatenate(
            [self._rows(x2[i : i + PIECE]) for i in range(0, int(x2.shape[0]), PIECE)],
            axis=0,
        )
        if "bias" in self:
            y = y + self["bias"]
        return y.reshape(*lead, self.output_dims).astype(dtype)

    def _one_row_plan(self) -> _OnePlan:
        """What this projection's one-row call runs, decided once by ``linear_route``: the vector kernel (its K slices),
        else the lane plan, used after a first full call."""
        plan = lane_qmm.one_row_plan(
            self.output_dims,
            self.input_dims,
            tiled=self.tiled,
            nt=self.nt,
            sk=self.sk,
            group=self.group_size,
            bits=self.bits,
        )
        # no plan: a device or layout without the lane's one-row launch, which keeps its own path
        vector = (
            plan is not None
            and linear_route(
                1,
                self.input_dims,
                self.output_dims,
                self.bits,
                self.group_size,
                self.tiled,
                split=False,
                stock_rows=0,
                nt=self.nt,
            )
            is LinearRoute.LANE_VECTOR
        )
        return _OnePlan(
            plan,
            lane_qmv.split_k(self.output_dims, self.input_dims) if vector else None,
        )

    def _route(self, m: int, one_row: bool = False) -> LinearRoute:
        return linear_route(
            m,
            self.input_dims,
            self.output_dims,
            self.bits,
            self.group_size,
            self.tiled,
            split=gdn_prefill.split_projection(),
            stock_rows=arming.stock_rows(),
            nt=self.nt if one_row else None,
        )

    def __call__(self, x: mx.array) -> mx.array:
        if (
            x.size == self.input_dims
            and x.dtype == mx.bfloat16
            and not gdn_prefill.split_projection()
        ):
            # The plan is made on the first one-row call, before anything is traced: a layer's feed-forward is an
            # mx.compile d function whose first call records this branch for good.
            one = self._one
            if one is None:
                one = self._one = self._one_row_plan()
            y = None
            if one.qmv_sk is not None:
                # one live row on the lane layout: the vector kernel (stock-qmv speed; the tensor-op lane kernel
                # would run a 16-row tile for this one row)
                y = lane_qmv.qmv_one(
                    x,
                    self["weight"],
                    self["sbt"],
                    self.output_dims,
                    self.input_dims,
                    one.qmv_sk,
                )
            elif one.validated and one.plan is not None:
                # the plan was validated by this module's first full call: the same lane kernel without the per-call checks
                y = lane_qmm.lane_matmul_one(
                    x,
                    x.reshape(1, self.input_dims),
                    self["weight"],
                    self["sbt"],
                    one.plan,
                )
            if y is not None:
                _CALLS[0] += 1
                ONE_ROW_HITS[0] += 1
                if "bias" in self:
                    y = y + self["bias"]
                return y.reshape(*x.shape[:-1], self.output_dims)
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.input_dims)
        dtype = x2.dtype
        if dtype != mx.bfloat16:
            x2 = x2.astype(mx.bfloat16)
        m = int(x2.shape[0])
        if m == 1 and self._one is None:
            self._one = self._one_row_plan()
        route = self._route(m, m == 1 and self._one.plan is not None)
        R = LinearRoute
        reuse = x if arming.sum_reuse() and dtype == mx.bfloat16 and m <= 128 else None
        if route is R.SPLIT_NARROW_ATOM:
            # Both have fixed per-row reductions. Preserve the measured single-launch schedule for full-atom
            # narrow gates.
            y = self._rows(x2, prefill_narrow=True)
        elif route is R.SPLIT_NARROW_PIECE:
            y = self._rows(x2, cache_input=reuse)
        elif route is R.SPLIT_NARROW_LANE:
            return self.lane_only(x)
        elif route is R.SPLIT_UNQUALIFIED:
            raise ValueError("unqualified split-invariant prefill projection")
        elif route is R.SPLIT_ATOM:
            # Full atoms keep their measured M128/M64 schedule.
            y = self._atom(x2)
        elif route is R.SPLIT_TAIL:
            # Short or unaligned pieces use the equivalent M64 row loader.
            y = nax_prefill.split_matmul(x2, self.weight, self.sbt, bits=self.bits)
        elif route is R.STOCK_NARROW_ATOM:
            nax_prefill.record_dispatch(m, self.input_dims, self.output_dims, self.bits)
            y = self._rows(x2, prefill_narrow=True)
        elif route is R.STOCK_ATOM:
            y = self._atom(x2)
        elif route is R.STOCK_TAIL:
            y = self._tail(x2)
        elif route is R.STOCK_QMM:
            # NAX device, but no atom or tail takes these rows
            if nax_prefill.enabled():
                _note_stock_prefill(m, self.input_dims, self.output_dims, self.bits)
            y = self._stock_qmm(x2)
        elif route is R.LANE_VECTOR:
            y = lane_qmv.qmv_one(
                x2, self["weight"], self["sbt"], self.output_dims, self.input_dims
            )
        elif route is R.LANE_PIECE:
            y = self._rows(x2, cache_input=reuse)
        else:
            y = mx.concatenate(
                [self._rows(x2[i : i + PIECE]) for i in range(0, m, PIECE)], axis=0
            )
        if "bias" in self:
            y = y + self["bias"]
        if m == 1:
            self._one.validated = True
        return y.reshape(*lead, self.output_dims).astype(dtype)


def embedding_as_linear(emb: Any) -> Any:
    """A QuantizedLinear that reads a QuantizedEmbedding's table (tied head); one builder for the lane and row-exact heads."""
    lin = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(lin)
    lin.weight, lin.scales, lin.biases = emb.weight, emb.scales, emb.biases
    lin.group_size, lin.bits = emb.group_size, emb.bits
    lin.mode = getattr(emb, "mode", "affine")
    return lin


def lane_head(embedding: Any) -> LaneLinear | None:
    """A lane projection with a quantized embedding's table (tied LM head)."""
    if not isinstance(embedding, nn.QuantizedEmbedding):
        return None
    if getattr(embedding, "mode", "affine") != "affine":
        return None
    linear = embedding_as_linear(embedding)
    if not eligible(linear):
        return None
    # the one conversion: group-128 tables are read as two 64-groups
    return LaneLinear.from_quantized(linear)


EVAL_BATCH_BYTES = (
    2 * 1024**3
)  # converted weights materialised per batch (old copies free after each)


def convert(language_model: Any, *, skip: tuple[str, ...] = ()) -> dict:
    """Replace the eligible quantized projections of ``language_model`` (the
    decoder and ``lm_head``) with ``LaneLinear``; returns counts. Layers the
    kernel cannot read stay as they are (``skipped``) — the round driver runs
    those one row at a time."""
    converted, skipped, pending = 0, [], []
    # Only the parents are kept: a snapshot of every module (leaves included) held each replaced
    # QuantizedLinear, and so its full weight, until the end, so the model's projections existed twice
    # at the load peak (+12 GiB on the 27B: 17 -> 30 GiB for 0.3 s).
    parents = [
        (name, module)
        for name, module in language_model.named_modules()
        if any(isinstance(c, nn.QuantizedLinear) for c in module.children().values())
    ]
    for name, module in parents:
        children = [
            (key, child)
            for key, child in module.children().items()
            if isinstance(child, nn.QuantizedLinear)
        ]
        updates = {}
        for key, child in children:
            path = f"{name}.{key}" if name else key
            if any(tail in path for tail in skip):
                continue
            reason = unsupported_reason(child)
            if reason is None:
                lane = LaneLinear.from_quantized(child)
                updates[key] = lane
                pending += [lane.weight, lane.sbt]
                converted += 1
            else:
                from .. import fallbacks

                fallbacks.record("lane_projection_refused", f"{path}: {reason}")
                engagement.count("lane_projection_refused")
                skipped.append(path)
        if updates:
            module.update_modules(updates)
        # the replaced layers' last references (rebinding, not del: child is unbound when a module has none)
        children = child = updates = None  # type: ignore[assignment]
        if sum(a.nbytes for a in pending) > EVAL_BATCH_BYTES:
            mx.eval(pending)
            pending = []
    if pending:
        mx.eval(pending)
    mx.clear_cache()
    # Wide verify windows are row-invariant only when every projection is a lane one
    # (tree_verify.lane_projections); a skipped one keeps them at sg8's 8 rows.
    language_model._yunshu_lane_skipped = len(skipped)
    if skipped:
        logger.info("lane projections: %d skipped (%s)", len(skipped), skipped[:4])
    return {"converted": converted, "skipped": skipped}


__all__ = ["LaneLinear", "convert", "eligible", "lane_head"]


ROWS_PER_CALL = 8  # row_exact_qmv's row limit: more rows are issued in groups

# The one-row-arithmetic quantized projection is a family kernel (arch row_exact_qmv). The family hooks register it
# (LoadHooks.install_kernels, before any shared call); this module never imports an arch package.
_QUANTIZED_LINEAR: Callable[[Any, mx.array], mx.array] | None = None


def register_quantized_linear(fn: Callable[[Any, mx.array], mx.array]) -> None:
    """Install ``fn(linear, x)``: the row-exact quantized projection of a [rows, K] input."""
    global _QUANTIZED_LINEAR
    _QUANTIZED_LINEAR = fn


def get_quantized_linear() -> Callable[[Any, mx.array], mx.array]:
    """The registered row-exact quantized projection; raises when no family hook registered one."""
    if _QUANTIZED_LINEAR is None:
        raise RuntimeError(
            "no row-exact quantized projection registered (LoadHooks.install_kernels did not run)"
        )
    return _QUANTIZED_LINEAR


# Whether the registered projection runs one shared kernel on this layout (else the stock per-row call).
_QUANTIZED_SUPPORTED: Callable[[Any, mx.array], bool] | None = None


def register_quantized_supported(fn: Callable[[Any, mx.array], bool]) -> None:
    """Install ``fn(linear, x)``: True when the registered row-exact projection takes this layout in one kernel."""
    global _QUANTIZED_SUPPORTED
    _QUANTIZED_SUPPORTED = fn


def get_quantized_supported() -> Callable[[Any, mx.array], bool]:
    if _QUANTIZED_SUPPORTED is None:
        raise RuntimeError(
            "no row-exact quantized layout check registered (LoadHooks.register_shared_providers did not run)"
        )
    return _QUANTIZED_SUPPORTED


def row_exact(lin: Any, x: mx.array) -> mx.array:
    """``lin`` over ``x`` [rows, K]: row-exact for a quantized layer (groups of ROWS_PER_CALL rows), else the layer.

    Row ``r`` of a quantized result equals the stock one-row ``quantized_matmul`` of ``x[r]`` bit for bit, whatever
    rows share the call. A float layer's batched GEMM is not row-invariant: one call per row (test models; the
    engine keeps such models on the generic layer)."""
    if not isinstance(lin, nn.QuantizedLinear):
        return float_rows(lin, x)
    quantized_linear = get_quantized_linear()

    rows = int(x.shape[0])
    if rows <= ROWS_PER_CALL:
        return quantized_linear(lin, x)
    return mx.concatenate(
        [
            quantized_linear(lin, x[i : i + ROWS_PER_CALL])
            for i in range(0, rows, ROWS_PER_CALL)
        ]
    )


def float_projection_ok(lin: Any) -> bool:
    """A bf16 float projection (bias-free or a bf16 bias) whose shape the multi-row GEMV (``row_lockstep.rows_matmul``) takes: it then reads the weight
    once for all rows with the bits of MLX's one-row GEMV (the shape gate ``row_lockstep.supported`` keeps the split-K variants out)."""
    from ..kernels import row_lockstep

    weight = getattr(lin, "weight", None)
    return bool(
        weight is not None
        and weight.ndim == 2
        and weight.dtype == mx.bfloat16
        and row_lockstep.supported(int(weight.shape[0]), int(weight.shape[1]))
        and row_lockstep.bias_ok(lin, int(weight.shape[0]))
    )


def float_rows_exact(lin: Any, x: mx.array) -> bool:
    return bool(x.ndim == 2 and x.dtype == mx.bfloat16 and float_projection_ok(lin))


def float_rows(lin: Any, x: mx.array) -> mx.array:
    """A float layer (a linear, or an embedding read as the head) over ``x`` [rows, K], every row the bits of the one-row call:
    groups of ``ROWS_PER_CALL`` rows through the multi-row GEMV when the layer qualifies, else one stock call per row."""
    one = lin.as_linear if isinstance(lin, nn.Embedding) else lin
    rows = int(x.shape[0])
    if rows > 1 and float_rows_exact(lin, x):
        from ..kernels import row_lockstep

        parts = []
        for i in range(0, rows, ROWS_PER_CALL):
            group = x[i : i + ROWS_PER_CALL]
            parts.append(
                row_lockstep.rows_matmul(lin.weight, group, lin.get("bias"))
                if int(group.shape[0]) > 1
                else one(group)
            )
        return mx.concatenate(parts)
    return mx.concatenate([one(x[r : r + 1]) for r in range(rows)])


def head_linear(body: Any, top: Any) -> Any:
    """The vocabulary projection as a linear: ``lm_head``, else the (quantized) embedding read as a linear so the
    row-exact kernel can take it; None for a float embedding (``as_linear``)."""
    head = getattr(top, "lm_head", None)
    if head is not None:
        return head
    emb = body.embed_tokens
    if isinstance(emb, nn.QuantizedEmbedding):
        return embedding_as_linear(emb)
    return None


def head_rows(body: Any, head: Any, x: mx.array) -> mx.array:
    """The head over ``x`` [rows, D]: the row-exact linear, or a float embedding read one row at a time."""
    if head is not None:
        return row_exact(head, x)
    return float_rows(body.embed_tokens, x)
