"""The Qwen3.5 packed decode set: ``DecodeBatch`` (shared KV slot buffers and GDN state, see ``round_driver/batch.py``).

The slot buffers, ``attend`` and the row packing are shared round-driver machinery (``round_driver/batch.py``); this class
is the Qwen3.5 / GDN part: its GDN layers run through ``tree_verify._gdn_layer`` and its commit replays the accepted chain
with ``tree_commit``.
"""

from __future__ import annotations

import functools
from typing import Any, cast

import mlx.core as mx

from yunshu_engine.arch.qwen35 import tree_verify as tv
from yunshu_engine.arch.qwen35 import window_layers as wl
from yunshu_engine.blocks.speculative import window_spans
from yunshu_engine.round_driver.batch import MAX_WINDOW, KVPlan, Pack, Slots, attend
from yunshu_engine.round_driver.decode_set import DecodeSet


@functools.cache
def _chain_shape(width: int) -> tv.TreeShape:
    """The chain window of ``width`` rows, shared: its index tables are built once, not per layer."""
    return tv.TreeShape(list(range(-1, width - 1)))


class _Cell(list):
    """A GDN layer's ``[conv, state]`` pair as ``tree_commit`` reads and writes a cache entry."""

    def __init__(self, conv, state):
        super().__init__([conv, state])
        self._omlx_gdn_pending = None


class DecodeBatch(DecodeSet):
    """The decoding rows of one target model (see the module docstring)."""

    packed_slot_rows = True
    shared_buffers = True

    def __init__(
        self, language_model: Any, kv_format: str = "bf16", verifier: Any = None
    ):
        if verifier is None:
            raise ValueError(
                "round driver: DecodeBatch needs the family's exact speculative verifier"
            )
        self.lm = language_model
        self.kv_format = kv_format
        self.verifier = verifier
        layers = language_model.model.layers
        self.linear = [bool(layer.is_linear) for layer in layers]
        self.slots = Slots(len(layers), kv_format)
        self.rows: list = []  # decode order: index b of every batch array
        # GDN layers: one [1, Hv, Dv, Dk] state and one [1, K-1, C] conv window per row, in decode order
        self.state: list[list[mx.array]] = [[] for _ in layers]
        self.conv: list[list[mx.array]] = [[] for _ in layers]

    # ── membership ───────────────────────────────────────────────────────
    def join(self, rows: list) -> None:
        """Move prefilled rows (their ``cache`` / ``n`` set) into the batch."""
        if not rows:
            return
        self._alloc_slots(rows)
        for i, lin in enumerate(self.linear):
            if lin:
                for r in rows:
                    self.state[i].append(r.cache[i][1])
                    self.conv[i].append(r.cache[i][0])
            else:
                self._store_layer(i, rows)
        for row in rows:
            row.cache = None
        self.rows.extend(rows)

    def cut_out(self, row: Any) -> None:
        """Give ``row`` its own cache back (cut out of the slots / state lists, copied) before it leaves:
        the layout its prefill had (bf16 ``KVCache`` / int8 ``Int8KVCache`` per attention layer, the
        model's GDN cache objects), holding ``row.n`` positions."""
        if (
            row.cache is not None
            or row.slot is None
            or row.n < 1
            or row not in self.rows
        ):
            return
        b = next(i for i, r in enumerate(self.rows) if r is row)
        cache = self.lm.make_cache()
        for i, lin in enumerate(self.linear):
            if lin:
                cache[i][0], cache[i][1] = self.conv[i][b], self.state[i][b]
                continue
            got = self.slots.read_prefix(i, row.slot, row.n)
            if got is None:
                raise RuntimeError("decode batch: attention layer without keys")
            c = cache[i]
            if self.slots.int8:
                from yunshu_engine.kernels.int8_kv import Int8KVCache

                c = cache[i] = Int8KVCache()
                c.keys, c.values, c.k_scales, c.v_scales = got
            else:
                c.keys, c.values = got
            c.offset = int(row.n)
        gdn = [a for i, lin in enumerate(self.linear) if lin for a in cache[i]]
        mx.eval(
            *[a for a in gdn if a is not None]
        )  # copies, not views of the batch lists
        row.cache = cache

    def take(self, row: Any) -> None:
        self.join([row])

    def moving_bytes(self, row: Any) -> int:
        return self._slot_moving_bytes(row)

    def leave(self, gone: list) -> None:
        """Drop rows (finished or cancelled) from the batch."""
        self.close_windows(gone)
        ids = {id(r) for r in gone}
        keep = [b for b, r in enumerate(self.rows) if id(r) not in ids]
        if len(keep) == len(self.rows):
            return
        for r in self.rows:
            if id(r) in ids:
                self.slots.release(r.slot)
                r.slot = None
        self.rows = [self.rows[b] for b in keep]
        if not keep:
            self.state = [[] for _ in self.linear]
            self.conv = [[] for _ in self.linear]
            # an idle batch holds no KV: the next rows size the buffers to
            # themselves, not to the longest row ever served. A one-slot pool's buffers
            # go to the restore pool (the next request's cache hit overwrites them in
            # place instead of allocating a fresh context-sized buffer), as the other
            # runner paths offer a finished request's buffers.
            if self.slots.S == 1 and not self.slots.int8:
                from yunshu_engine.kernels import buffer_cache

                buffer_cache.offer_arrays(self.slots.arrays())
            self.slots = Slots(len(self.linear), self.slots.kv_format)
            return
        for i, lin in enumerate(self.linear):
            if lin:
                self.state[i] = [self.state[i][b] for b in keep]
                self.conv[i] = [self.conv[i][b] for b in keep]

    def reset(self) -> None:
        self.leave(list(self.rows))
        # a join that failed has taken slots and put states of some layers in front of the next row's
        self.state = [[] for _ in self.linear]
        self.conv = [[] for _ in self.linear]
        self.slots = Slots(len(self.linear), self.slots.kv_format)

    def arrays(self) -> list[mx.array]:
        """Everything the batch keeps between steps (evaluated each step so no
        lazy graph carries over)."""
        out: list[mx.array] = self.slots.arrays()
        out += [a for rows in self.state + self.conv for a in rows if a is not None]
        return out

    # ── one decode step ──────────────────────────────────────────────────
    def forward(self, lens: list[int], tokens: mx.array) -> mx.array:
        """Run every row's window (``lens[b]`` tokens: the row's pending token
        and drafts, back to back in ``tokens`` [N] int32, which may still be a
        lazy graph) through the decoder; returns final-norm hidden states
        ``[N, D]`` (the rows' tokens back to back, ``N = sum(len(w))``). KV is appended and the GDN state advanced optimistically
        (all of every window kept); ``commit`` corrects rows that keep less."""
        model = self.lm.model
        lens = list(lens)
        T = max(lens)
        if T > MAX_WINDOW:
            raise ValueError("decode window longer than the tile window")
        n0 = [r.n for r in self.rows]
        self.slots.reserve(max(n0) + T + 1)
        plan = KVPlan.make(
            [r.slot for r in self.rows],
            n0,
            T,
            [r.req.rope_delta for r in self.rows],
        )
        pack = Pack(lens, T)
        # The arithmetic of tree_forward / the packed verify: the verifier's row-invariant projections and
        # feed-forward, the fused GDN prework + tree GDN kernel per row, the fused norm-gate. A plain
        # one-token round here is therefore the same bits as a DFlash-batch plain-verify round, so spec
        # on == spec off holds whichever batch a row is in.
        verifier = self.verifier
        x = model.embed_tokens(tokens)[None]  # [1, N, D]
        recs: list[dict] = [
            {} for _ in lens
        ]  # per row: layer -> GDN record the commit replays

        def mix(i, layer, xn):
            if self.linear[i]:
                return self._gdn(verifier, layer.linear_attn, xn, i, lens, recs)
            return attend(layer.self_attn, xn[0], self.slots, i, plan, pack, verifier)[
                None
            ]

        x = wl.decoder_loop(self.lm, x, verifier, mix)
        for row, rec, width in zip(self.rows, recs, lens, strict=True):
            self.hold(row, (rec, width))
        return cast(mx.array, model.norm(x)[0])

    def _gdn(self, verifier, g, xn, i, lens, recs) -> mx.array:
        """One GDN layer over the rows' windows, row by row through ``tree_verify._gdn_layer`` (a chain
        window); the state advance is the commit's replay, as in the DFlash batch."""
        rows = [
            ((self.conv[i][b], self.state[i][b]), _chain_shape(w), s, e)
            for b, (w, (s, e)) in enumerate(zip(lens, window_spans(lens), strict=True))
        ]

        def record(b, rec):
            recs[b][i] = rec

        return wl.gdn_rows(verifier, g, xn, rows, record)

    # -- the open window of a row (DecodeSet): (its GDN records, its width), held by ``forward`` -------------
    # The forward writes the window's K/V into the row's slot and advances the GDN state optimistically, recording
    # what the commit replays: a dropped window leaves only slot positions beyond ``row.n``, so there is nothing
    # to undo.

    def _abort_window(self, row: Any, handle: tuple) -> None:
        return None

    def _commit_window(self, row: Any, handle: tuple, path: Any) -> None:
        """Keep the first ``len(path)`` positions of the row's window: its KV length advances and its GDN state /
        conv window advance by the accepted chain through the tree commit's replay kernels."""
        rec, width = handle
        b = next(i for i, r in enumerate(self.rows) if r is row)
        u = len(path)
        row.n += u
        if not rec:
            return
        cells = {i: _Cell(self.conv[i][b], self.state[i][b]) for i in rec}
        res = tv.TreeResult(
            shape=_chain_shape(width),
            n0=0,
            hidden=None,
        )
        res.records = dict(rec)
        tv.tree_commit(self.lm, cells, res, list(path))
        for i, cell in cells.items():
            self.conv[i][b], self.state[i][b] = cell[0], cell[1]
