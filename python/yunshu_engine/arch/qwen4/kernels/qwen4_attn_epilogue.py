# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/qwen4_exp/language.py Qwen4ExpBatchInvariantForward._qsa_attention and mlx_vlm/models/qwen3_5/speculative_verifier.py Qwen3_5BatchInvariantForward._attention (see vendor.json)
"""Flash-Next attention output gate as one launch: ``out.transpose(0, 2, 1, 3).reshape(B, L, -1) * mx.sigmoid(gate)``.

Both Flash-Next attention paths (dense ``_attention``, sparse ``_qsa_attention``) end with that line: a transposed
copy, a sigmoid and a multiply (3 dispatches per full-attention layer). ``blocks/attn_chain.gated_output`` does the
three in one kernel (verified bit-equal to the installed ``mx.sigmoid`` at import by a bf16 code sweep), reading the
gate where it lies inside the q projection. Here the two upstream methods are rebuilt from their own source with
that one line replaced (``install`` checks the line occurs exactly once, so an upstream change raises instead of
silently not engaging); the gate array ``_prepare_projected_qkv`` returns stays lazy and is never evaluated.
``vendor.json`` pins both upstream sources. The 27B / Qwen3.5 forward is untouched: the dense method is installed on
the Qwen4 forward class only.
"""

from __future__ import annotations

import inspect
import logging
import textwrap
from typing import Any

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.blocks import attn_chain
from yunshu_engine.kernels import gdn_flavor, install_registry
from yunshu_engine.kernels.patching import PatchSet

_C_ATTN_CHAIN_EPILOGUE = engagement.cheap("attn_chain.epilogue")
_CELLS: dict[str, list[int]] = {}  # per-branch cells, created on first use

_PATCHES = PatchSet()

logger = logging.getLogger(__name__)
ORIGINAL: dict[
    str, Any
] = {}  # the upstream functions install() replaced (tests compare against them)

_OLD = (
    "output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)\n"
    "    return self._linear(attention.o_proj, output * mx.sigmoid(gate))"
)
_NEW = "return self._linear(attention.o_proj, _yunshu_gated(output, {q}, attention, {branch!r}))"
# Upstream attends a two-position window in ONE call over prefix + 2 keys with an explicit mask; the plain step attends over prefix + 1 keys
# with none. MLX's vector SDPA splits a 1024+ key axis into blocks whose size follows the key count, so the two calls sum the same keys in a
# different order (position 1023 of a window starting there, 1 of 32 positions past 1024, differs in the last bits and can flip a near-tie).
# Wider windows already take one call per position over exactly the keys the plain step sees; a pair takes that branch too.
_PAIR_OLD = "if output is None and length == 2:"
_PAIR_NEW = "if output is None and length > 1 and _yunshu_one_call():  # one call only for a dense-phase window (see qwen4_attn_epilogue.py)"
_ONE_CALL = {"on": False}


def one_call() -> bool:
    return _ONE_CALL["on"]


def window_attention(forward: Any, *args: Any) -> Any:
    """The dense attention of a dense-phase window: ONE causal SDPA over prefix + window keys (not one call per position)."""
    _ONE_CALL["on"] = True
    try:
        return forward._attention(*args)
    finally:
        _ONE_CALL["on"] = False


_DENSE_OLD = (
    "projected = self._linear(attention.indexer.index_qk_proj, hidden_states)\n"
)
_DENSE_NEW = (
    _DENSE_OLD
    + "    if hidden_states.shape[1] > 1 and _yunshu_dense_window(attention, cache, projected, position_ids, standard_causal):\n"
    + "        return _yunshu_window_attention(self, attention, hidden_states, 'causal', cache, position_ids, None)\n"
)


def dense_window(
    attention: Any,
    cache: Any,
    projected: mx.array,
    position_ids: Any,
    standard_causal: bool,
) -> bool:
    """True when a multi-position window's whole prefix fits the indexer budget (the dense phase): the window is attended
    densely and the indexer only records its keys. Upstream scores every pooled block, selects the top-k and builds the
    full QSA mask for such a window first, then discards the selection (it keeps every block)."""
    if not standard_causal or cache is None:
        return False
    idx = attention.indexer
    # rows of one step: the batched plan (``qsa_fused_select.plan_rows_selection``) has recorded every row's index keys
    # already and answers from its table; recording them here again put the index ahead of the K/V (B-571)
    planned = vars(idx).get("select_from_projected")
    if planned is not None:
        return planned(projected, cache, position_ids) is None
    past = getattr(cache, "index_offset", getattr(cache, "offset", 0))
    if isinstance(past, mx.array):
        return False
    batch, length, _ = projected.shape
    if (int(past) + length) // idx.compress_ratio > idx.block_topk:
        return False
    if position_ids is None:
        position_ids = idx._default_position_ids(batch, cache.offset, length)
    qk = projected.reshape(batch, length, idx.n_heads + idx.kv_heads, idx.head_dim)
    cache.update_indexer(qk[:, :, idx.n_heads :].squeeze(2), position_ids)
    return True


MAX_ROWS = 8  # decode / verify windows; longer windows (replayed prefill tails) keep upstream's three ops


def gated(output: mx.array, q_proj: mx.array, attention: Any, branch: str) -> mx.array:
    """``output`` ``[B, H, L, D]`` x sigmoid of the gate half of ``q_proj`` ``[B, L, H * 2 * D]`` -> ``[B, L, H * D]``."""
    ref = attn_chain.GateRef(
        q_proj, int(attention.num_attention_heads), int(output.shape[-1])
    )
    if int(output.shape[2]) > MAX_ROWS:
        return output.transpose(0, 2, 1, 3).reshape(
            output.shape[0], output.shape[2], -1
        ) * mx.sigmoid(ref.array())
    before = _C_ATTN_CHAIN_EPILOGUE[0]
    result = attn_chain.gated_output(output, ref)
    if _C_ATTN_CHAIN_EPILOGUE[0] > before:
        branch_cell = _CELLS.get(branch)
        if branch_cell is None:
            branch_cell = _CELLS[branch] = engagement.cheap(f"qsa.epilogue.{branch}")
        branch_cell[0] += 1
        # first fuse for this branch; a reset() in a test does not re-log
        if branch_cell[0] == 1:
            logger.info(
                "Qwen4 attention epilogue fused (%s attention: transpose + sigmoid gate, one launch)",
                branch,
            )
    return result


def rebuilt(func: Any, q_name: str, branch: str) -> Any:
    """``func`` with its final gate line replaced by ``gated`` (and, for the dense method, the two-position single call by the per-position
    branch); raises if a replaced line is not in its source exactly once."""
    source = textwrap.dedent(inspect.getsource(func))
    if source.count(_OLD) != 1:
        raise RuntimeError(
            f"{func.__qualname__} no longer ends with the output gate line patched by "
            "arch/qwen4/kernels/qwen4_attn_epilogue.py: review it against the new upstream source (just vendor-check)"
        )
    source = source.replace(_OLD, _NEW.format(q=q_name, branch=branch))
    if branch == "sparse":
        if source.count(_DENSE_OLD) != 1:
            raise RuntimeError(
                f"{func.__qualname__} no longer projects the indexer once as patched by "
                "arch/qwen4/kernels/qwen4_attn_epilogue.py: review it against the new upstream source (just vendor-check)"
            )
        source = source.replace(_DENSE_OLD, _DENSE_NEW)
    if branch == "dense":
        if source.count(_PAIR_OLD) != 1:
            raise RuntimeError(
                f"{func.__qualname__} no longer has the two-position single-call branch replaced by "
                "arch/qwen4/kernels/qwen4_attn_epilogue.py: review it against the new upstream source (just vendor-check)"
            )
        source = source.replace(_PAIR_OLD, _PAIR_NEW)
    # the module's own names, not a copy: a dispatcher installed or put back later must reach this method too (a copy kept
    # upstream's, which cannot read the two-segment K / V the cache hands out once ours is in the module)
    names = func.__globals__
    names.update(
        _yunshu_gated=gated,
        _yunshu_dense_window=dense_window,
        _yunshu_window_attention=window_attention,
        _yunshu_one_call=one_call,
    )
    made: dict[str, Any] = {}
    exec(  # noqa: S102
        compile(source, f"<yunshu epilogue of {func.__qualname__}>", "exec"),
        names,
        made,
    )
    new = made[func.__name__]
    new._yunshu_epilogue = True
    return new


def _upstream(func: Any, owner: type, attr: str) -> Any:
    """``func``, or the upstream method a wrapper (``blocks/kv.install`` wraps the base ``_attention``) closes over:
    the closure function that ``owner`` defines as ``attr`` (module and qualified name, no bare-name match)."""
    qualname = f"{owner.__qualname__}.{attr}"
    if func.__module__ == owner.__module__ and func.__qualname__ == qualname:
        return func
    for cell in func.__closure__ or ():
        inner = cell.cell_contents
        if (
            callable(inner)
            and getattr(inner, "__module__", None) == owner.__module__
            and getattr(inner, "__qualname__", None) == qualname
        ):
            return inner
    return func


def _forward_class(language: Any) -> type:
    """The family's forward class: the registered verifier class (``gdn_flavor``) that has the sparse attention method."""
    for name in gdn_flavor.verifier_class_names("qwen4"):
        cls = getattr(language, name, None)
        if isinstance(cls, type) and "_qsa_attention" in vars(cls):
            return cls
    raise RuntimeError(
        "no registered qwen4 verifier class defines _qsa_attention: review the installed mlx-vlm against "
        "arch/qwen4/family.register_gdn_flavor"
    )


def _dense_owner(cls: type) -> type:
    """The base class of ``cls`` whose own ``_attention`` the family inherits (upstream's Qwen3.5 verifier)."""
    owner = next((k for k in cls.__mro__[1:] if "_attention" in vars(k)), None)
    if owner is None:
        raise RuntimeError(f"{cls.__name__} inherits no _attention from a base class")
    return owner


def install() -> None:
    """Replace the two methods on the Qwen4 forward class (idempotent); raises if upstream's are not the ones patched."""
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    language = qwen4_first_module("language")
    if language is None:
        raise RuntimeError("the installed mlx-vlm has no Qwen4 language module")
    cls = _forward_class(language)
    if getattr(cls.__dict__.get("_qsa_attention"), "_yunshu_epilogue", False):
        return
    owner = _dense_owner(cls)
    dense = _upstream(vars(owner)["_attention"], owner, "_attention")
    sparse = cls.__dict__["_qsa_attention"]
    new_dense = rebuilt(dense, "q_proj_output", "dense")
    new_sparse = rebuilt(sparse, "q_proj", "sparse")
    ORIGINAL.update(dense=dense, sparse=sparse)
    _PATCHES.setattr(cls, "_attention", new_dense)
    _PATCHES.setattr(cls, "_qsa_attention", new_sparse)


def uninstall() -> None:
    """Put back the forward class's own attention methods."""
    _PATCHES.restore()
    ORIGINAL.clear()


install_registry.register(
    "arch.qwen4.kernels.qwen4_attn_epilogue", uninstall, patches=_PATCHES
)
