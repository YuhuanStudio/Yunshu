"""Dense attention + SwiGLU families (``round_driver/dense.py``): the generic layer's prefill / APC / row state,
the decoding rows in ONE forward on ragged slot KV with row-exact projections. Chosen by structure
(``dense.supports``), never by ``model_type``, so it claims no model type."""

from ..generic import MANIFEST as _GENERIC
from ..manifest import Block as B
from ..manifest import Feature as F
from ..manifest import Support, no, yes

# as the generic layer, except: rows leave their own caches in the slot buffers, so no n-gram windows
# (they trim a row's own cache)
MANIFEST: dict[F, Support] = {
    **_GENERIC,
    F.SPEC_NGRAM: no(
        "rows live in slot buffers; n-gram windows trim a row's own cache"
    ),
}

_NOT = "dense decode runs the model's own ops around the shared blocks"

BLOCKS: dict[B, Support] = {b: no(_NOT) for b in B}
BLOCKS[B.LANE_MATMUL] = yes("row_exact quantized projections")
BLOCKS[B.SLOT_KV] = yes("ragged slot decode attention")
BLOCKS[B.INT8_KV] = yes("int8 slot buffers")
