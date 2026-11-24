# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/qwen3_5/language.py Qwen3_5Attention.__call__ (see vendor.json)
"""Split-prefill gated attention, owned in place (MODM post-release row 1, slice b; the family's block: it lives in arch/qwen35).

``SplitPrefillAttention`` is the mixin ``blocks.owned.own`` puts in front of a Qwen3.5-family gated attention module. In a
split-invariant prompt segment its ``__call__`` runs the block's explicit body: upstream's own ops in upstream's order
(projections, ``_prepare_projected_qkv``, the attention, the gate, ``o_proj``) with the plan's split / tail bits read ONCE
at the entry and passed to ``attn_prefill.sdpa``. Everything else (decode, verify, the dense-lane tails of 1..8 rows that
``blocks.kv``'s class patch serves, a media or padded call) is ``super().__call__``: the class-level patches, unchanged.
The module keeps its class name, module, identity and parameters (``owned_class``), so name matchers, type gates and the
kv patcher see the model's own class.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx

from yunshu_engine.blocks import kv, owned, span
from yunshu_engine.blocks.decoder import decoder_layers

# the signature of the upstream method this body mirrors (a new upstream signature must be reviewed here)
EXPECTED_SIGNATURE = (
    "self",
    "x",
    "mask",
    "cache",
    "position_ids",
    "position_embeddings",
)


class SplitPrefillAttention:
    OWNED_BY = "kernels.attn_prefill"  # the patching module whose uninstall releases the modules owned with this mixin

    def __call__(
        self, x, mask=None, cache=None, position_ids=None, position_embeddings=None
    ):
        if (
            not span.split_active()
            or kv.dense_lane_active()
            or (isinstance(mask, str) and mask == "left_padded_decode")
        ):
            return super().__call__(  # type: ignore[misc]
                x, mask, cache, position_ids, position_embeddings
            )
        from yunshu_engine.kernels import attn_prefill, gdn_prefill

        tail = gdn_prefill.in_tail()  # the one read of the tail bit for this call
        B, L, _ = x.shape
        q_proj_output, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        queries, keys, values, gate, mask = self._prepare_projected_qkv(
            q_proj_output, keys, values, cache, position_ids, position_embeddings, mask
        )
        output = attn_prefill.sdpa(
            queries,
            keys,
            values,
            cache,
            self.scale,
            mask,
            split=True,
            tail=tail,
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output * mx.sigmoid(gate))


def install(lm: Any, matches: Callable[[type], bool]) -> int:
    """Own the decoder's gated attention modules whose class ``matches`` (the family's matcher); the number owned now.
    ``blocks.owned.release(SplitPrefillAttention)`` (called by ``attn_prefill.uninstall``) puts the model's own classes back."""
    count = 0
    for layer in decoder_layers(lm):
        attention = getattr(layer, "self_attn", None)
        if attention is None or not matches(owned.base_class(type(attention))):
            continue
        owned.own(attention, SplitPrefillAttention)
        count += 1
    return count
