"""Dense attention + SwiGLU families (``round_driver/dense.py``): the generic layer's prefill / APC / row state,
the decoding rows in ONE forward on ragged slot KV with row-exact projections. Chosen by structure
(``dense.supports``), never by ``model_type``, so it claims no model type."""

from ..generic import MANIFEST as _GENERIC
from ..manifest import Block as B
from ..manifest import Feature as F
from ..manifest import Support, no, yes

# as the generic layer: a window runs in the slot buffers through the same row-exact projections and ragged attention
# as a one-token decode, and a rejected tail is cut by lowering the row's key count (the next step overwrites it)
MANIFEST: dict[F, Support] = {
    **_GENERIC,
    F.SPEC_NGRAM: yes(
        "windows run in the slot buffers; a rejected tail is dropped by the row's key count"
    ),
    F.COPY_DRAFT: yes(
        "model-free n-gram rows (opt-in speculation), one upstream window"
    ),
    F.SPLIT_INVARIANT_PREFILL: no("upstream prefill: grid spans only"),
    F.UPSTREAM_ROWS: no("decoding rows run one forward on ragged slot KV (DenseBatch)"),
}

_NOT = "dense decode runs the model's own ops around the shared blocks"

BLOCKS: dict[B, Support] = {b: no(_NOT) for b in B}
BLOCKS[B.LANE_MATMUL] = yes("row_exact quantized projections")
BLOCKS[B.SLOT_KV] = yes("ragged slot decode attention")
BLOCKS[B.INT8_KV] = yes("int8 slot buffers")
