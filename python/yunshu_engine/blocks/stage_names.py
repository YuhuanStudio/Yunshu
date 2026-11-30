"""The module children the ``staged_gqa`` block computes (stdlib only: the plan probe and the block both read them)."""

PRE_NORMS = ("q_norm", "k_norm")
POST_NORMS = ("query_layernorm", "key_layernorm")
GATES = ("gate_proj", "g_proj")
SUB_NORM = "attn_sub_norm"
VALUE_NORM = "v_norm"
# spellings of the same stage (LFM2 norms its heads before rope under q_layernorm / k_layernorm; one fused [q | k | v] projection is qkv_proj or q_k_v_proj;
# the output projection is o_proj, Phi's dense or out_proj)
PRE_NORM_PAIRS = (("q_norm", "k_norm"), ("q_layernorm", "k_layernorm"))
FUSED_QKV = ("qkv_proj", "q_k_v_proj")
OUT_PROJ = ("o_proj", "dense", "out_proj")
STAGE_NAMES = frozenset((*PRE_NORMS, *POST_NORMS, *GATES, SUB_NORM, VALUE_NORM, "q_layernorm", "k_layernorm"))


def first_of(module, names):
    """The first child of ``module`` among ``names`` (None when it has none; an nn.Module is a dict, so no truthiness)."""
    for name in names:
        value = getattr(module, name, None)
        if value is not None:
            return value
    return None
