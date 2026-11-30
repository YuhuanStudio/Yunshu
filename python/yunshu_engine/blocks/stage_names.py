"""The module children the ``staged_gqa`` block computes (stdlib only: the plan probe and the block both read them)."""

PRE_NORMS = ("q_norm", "k_norm")
POST_NORMS = ("query_layernorm", "key_layernorm")
GATES = ("gate_proj", "g_proj")
SUB_NORM = "attn_sub_norm"
VALUE_NORM = "v_norm"
STAGE_NAMES = frozenset((*PRE_NORMS, *POST_NORMS, *GATES, SUB_NORM, VALUE_NORM))
