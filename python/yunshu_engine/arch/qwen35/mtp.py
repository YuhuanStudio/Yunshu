# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/speculative/drafters/qwen3_5_mtp/qwen3_5_mtp.py @ 00093678
"""The checkpoint's MTP head as a per-row drafter for the round driver.

Qwen3.5's MTP head is one decoder layer that, at target position ``p``, reads
``(embed(token[p + 1]), target_hidden[p])`` and predicts ``token[p + 2]``. It
has its own KV over every earlier position, so a row can only draft if that KV
covers its whole history. Here every draftable row *absorbs* each committed
position right after its step — prompt chunks as they prefill, then each
step's kept window positions — always with the target's own hidden states.
The head's cache is therefore the same whether or not (and how deep) the row
drafted, and any row can start drafting at any step.

Drafting chains ``depth`` tokens: the first from the head's output at the last
absorbed position, each next one by feeding the previous draft with the head's
own hidden (upstream's draft loop). Those chain entries are temporary: the next
``absorb`` trims them before appending the committed positions. Rows are packed
into one head forward per chain depth (projections shared, attention per row).
Drafts only decide how much a step can commit, never what: the target verifies.
"""

from __future__ import annotations

from typing import Any, cast

import mlx.core as mx

from yunshu_engine.blocks import attn_chain
from yunshu_engine.blocks.draft_chain import draft_chain
from yunshu_engine.round_driver.batch import KVPlan, Slots, attend


class MTPHead:
    """Upstream ``Qwen3_5MTPDraftModel`` weights, driven per row."""

    shared_buffers = True  # see ``DecodeSet.shared_buffers``
    republishes_slots = True  # joining the decode batch copies the head's rows into its slots and drops the row's own

    def __init__(self, drafter: Any, language_model: Any, logits_fn):
        self.drafter = drafter
        self.lm = language_model
        self.embed = language_model.model.embed_tokens
        self.logits = logits_fn
        # The lane's reduced-vocabulary greedy readout (draft_vocab.py), when the
        # engine installed one: a draft only proposes, the target verifies.
        self.vocab = getattr(drafter, "_draft_vocab", None)
        self.slots = Slots(len(drafter.layers))
        self.rows: list = []  # rows in the slot buffers

    def readout(self, hidden: mx.array, single: bool = False) -> mx.array:
        """Greedy token ids [R] (int32) of head outputs ``hidden`` [R, D].
        ``single``: one row drafts, so the reduced vocabulary (kept for one
        request) applies; with several rows the full head reads out."""
        if self.vocab is not None and single:
            out: mx.array = self.drafter._greedy_token(hidden).astype(mx.int32)
            return out
        return mx.argmax(self.logits(hidden), axis=-1).astype(mx.int32)

    def make_cache(self) -> list:
        from mlx_vlm.models.cache import KVCache

        return [KVCache() for _ in self.drafter.layers]

    # ── one packed head forward over rows ────────────────────────────────
    def _forward(
        self,
        caches: list[list],
        tokens: list[mx.array],
        hidden: list[mx.array],
        positions: list[mx.array | None] | None = None,
    ) -> list[mx.array]:
        """Each row's ``tokens`` [n] with target-side ``hidden`` [n, D] through
        the head; returns each row's head output [n, D] (after its norm).
        ``positions``: per row the [3, n] mRoPE positions of a media prompt chunk
        (None: the cache index, a text row)."""
        d = self.drafter
        lengths = [int(t.shape[0]) for t in tokens]
        emb = self.embed(mx.concatenate(tokens).astype(mx.int32))
        hid = mx.concatenate(hidden, axis=0).astype(emb.dtype)
        h = mx.concatenate(
            [d.pre_fc_norm_embedding(emb), d.pre_fc_norm_hidden(hid)], axis=-1
        )
        x = d.fc(h)[None]
        for li, layer in enumerate(d.layers):
            xn = layer.input_layernorm(x)
            at = layer.self_attn
            q, k, v = at.q_proj(xn), at.k_proj(xn), at.v_proj(xn)
            parts, s = [], 0
            for b, (cache, n) in enumerate(zip(caches, lengths, strict=True)):
                pos = None if positions is None else positions[b]
                queries, keys, values, gate, _ = attn_chain.prepare_qkv(
                    at,
                    q[:, s : s + n],
                    k[:, s : s + n],
                    v[:, s : s + n],
                    cache[li],
                    None if pos is None else pos[:, None, :],
                )
                out = mx.fast.scaled_dot_product_attention(
                    queries,
                    keys,
                    values,
                    scale=at.scale,
                    mask="causal" if n > 1 else None,
                )
                parts.append(attn_chain.gated_output(out, gate))
                s += n
            r = at.o_proj(mx.concatenate(parts, axis=1))
            hh = x + r
            x = hh + layer.mlp(layer.post_attention_layernorm(hh))
        out = d.norm(x)[0]
        res, s = [], 0
        for n in lengths:
            res.append(out[s : s + n])
            s += n
        return res

    # ── prompt chunks: per row, on the row's own KV ─────────────────────
    def absorb_prompt(self, rows: list[tuple]) -> list[mx.array]:
        """``rows``: (row state with ``mtp_cache``, next tokens, target hidden
        [n, D][, mRoPE positions [3, n] of a media chunk]) of prompt chunks —
        position ``p`` pairs token ``p + 1`` with hidden ``p``. Returns each row's
        head output at its last absorbed position [D]."""
        if not rows:
            return []
        outs = self._forward(
            [r[0].mtp_cache for r in rows],
            [mx.array(r[1], dtype=mx.int32) for r in rows],
            [r[2] for r in rows],
            [r[3] if len(r) > 3 else None for r in rows],
        )
        return [o[-1] for o in outs]

    # ── decoding rows: shared slot buffers, one launch per layer ─────────
    def join(self, rows: list) -> None:
        """Move rows whose prompt is absorbed (``mtp_cache`` holds ``hn``
        positions) into the slot buffers."""
        slots = self.slots
        for row in rows:
            row.hslot = slots.alloc()
            row.hn = int(row.mtp_cache[0].offset)
        slots.reserve(max(r.hn for r in rows) + 16)
        for row in rows:
            for li, c in enumerate(row.mtp_cache):
                slots.write_prefix(li, row.hslot, c.keys, c.values, row.hn)
            row.mtp_cache = None
        self.rows.extend(rows)

    def restore(self, row: Any) -> list | None:
        """The row's head cache cut to its ``row.n`` kept positions (copied), the layout of the drafting APC
        salt; None when the head lags the target (it did not absorb every kept position)."""
        if row.hslot is None or row.hn < row.n:
            return None
        caches = self.make_cache()
        for li, c in enumerate(caches):
            got = self.slots.read_prefix(li, row.hslot, row.n)
            if got is None:
                return None
            c.keys, c.values = got
            c.offset = int(row.n)
        return caches

    def hand_over(self, row: Any, to: Any) -> None:
        """The row's head state goes on in ``to``, the head of another driver of this model."""
        row.mtp_cache = self.restore(row)
        self.leave([row])
        if row.mtp_cache is not None:
            to.join([row])

    def leave(self, gone: list) -> None:
        ids = {id(r) for r in gone}
        for r in self.rows:
            if id(r) in ids:
                self.slots.release(r.hslot)
                r.hslot = None
        self.rows = [r for r in self.rows if id(r) not in ids]
        if not self.rows:
            self.slots = Slots(len(self.drafter.layers))

    def reset(self) -> None:
        """Every row out and nothing kept, also of rows whose join failed half way."""
        self.leave(list(self.rows))
        self.slots = Slots(len(self.drafter.layers))

    def _run(self, rows: list, T: int, emb: mx.array, hid: mx.array) -> mx.array:
        """Head forward over the rows' ``T`` padded tokens (``emb`` / ``hid``
        [B * T, D]); keys go to positions ``hn .. hn + T - 1``. [B, T, D]."""
        d = self.drafter
        self.slots.reserve(max(r.hn for r in rows) + T + 1)
        plan = KVPlan.make(
            [r.hslot for r in rows],
            [r.hn for r in rows],
            T,
            [r.req.rope_delta for r in rows],
        )
        h = mx.concatenate(
            [d.pre_fc_norm_embedding(emb), d.pre_fc_norm_hidden(hid.astype(emb.dtype))],
            axis=-1,
        )
        x = d.fc(h).reshape(len(rows), T, -1)
        for li, layer in enumerate(d.layers):
            xn = layer.input_layernorm(x)
            hh = x + attend(layer.self_attn, xn, self.slots, li, plan)
            x = hh + layer.mlp(layer.post_attention_layernorm(hh))
        return cast(mx.array, d.norm(x))

    def absorb_window(
        self, rows: list, tokens: mx.array, hidden: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Early absorb: the head over every position of the rows' verify
        windows before the host knows how many land. ``tokens`` [B, T] are the
        target's next tokens (position ``p`` pairs token ``p + 1`` with hidden
        ``p``), ``hidden`` [B, T, D] the target's hidden states. Keys go to
        ``hn .. hn + T - 1``; once a row's ``used`` positions are known the
        caller advances ``hn`` by ``used`` and the rest is overwritten by the
        next window. Returns the head outputs [B, T, D] and the greedy token
        read out of each [B, T] (the row's first draft is the one at its last
        kept position)."""
        B, T = (int(s) for s in tokens.shape)
        out = self._run(
            rows,
            T,
            self.embed(tokens.reshape(-1)),
            hidden.reshape(B * T, -1),
        )
        return out, self.readout(out.reshape(B * T, -1), B == 1).reshape(B, T)

    def draft(
        self,
        rows: list,
        heads: mx.array,
        depths: list[int],
        first: mx.array | None = None,
    ) -> list[mx.array]:
        """``heads`` [B, D]: each row's head output at its last absorbed
        position (``first`` [B] int32: the greedy token already read out of
        it). Returns each row's ``depth`` greedy drafts as lazy int32 arrays
        (chain entries are written past ``hn`` and overwritten by the next
        absorb); nothing is evaluated here."""

        def readout(hid, lrows):
            return self.readout(hid, len(lrows) == 1 and len(self.rows) == 1)

        def step(j, lrows, hid, tok):
            saved = [r.hn for r in lrows]
            for r in lrows:
                r.hn += j - 1
            hid = self._run(lrows, 1, self.embed(tok), hid)[:, 0]
            for r, n in zip(lrows, saved, strict=True):
                r.hn = n
            return hid, readout(hid, lrows)

        return draft_chain(rows, heads, depths, first, readout, step)


__all__ = ["MTPHead"]
