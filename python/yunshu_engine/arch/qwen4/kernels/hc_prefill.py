# Patches upstream (MIT): mlx-vlm qwen4_exp Qwen4ExpModel.__call__ (tracked in vendor.json; Blaizzy/mlx-vlm). The tensor-unit
# kernels are copied from jundot/omlx (Apache-2.0), see kernels/omlx_q4/hc_prefill_nax.py; the deferred residual write across
# layers is derived from omlx's Qwen4ExpDecoderLayer / Qwen4ExpModel (qwen4_exp/language.py).
"""Qwen4 prefill layer loop on three-dispatch hyper-connections.

Upstream's prefill runs each of the 80 hyper-connection calls of a layer stack as a chain of elementwise kernels
(float32 stream norm, bf16 down projection, SiLU, up projection written as [rows, 4 * D], sigmoid gates, stream mean, inject
projection), with the previous block's residual write as one more elementwise pass over [rows, 4 * D].  Here each call is
three dispatches on the tensor units (``norm_inject`` with the pending residual write folded in, ``down_silu`` where MLX's
quantized matmul would be the unsplit NAX kernel, ``up_tail`` writing only [rows, D]); the residual write of a block is
carried to the next hyper-connection's norm instead of being a pass of its own.

Used for single-row prompt spans above ``MIN_ROWS`` rows on NAX devices whose hyper-connection projections are 4/5/6/8-bit
affine, group size 64, bfloat16.  Everything else (short tails, other devices, media rows with position ids the layers
cannot take here, batched rows, layer-index captures) runs upstream's loop unchanged.
"""

from __future__ import annotations

import logging
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine import engagement

MIN_ROWS = 65  # MLX's quantized matmul is the unsplit NAX kernel only above 64 rows (hc_prefill_nax.plain_qmm_nax)
_BITS = (4, 5, 6, 8)
logger = logging.getLogger(__name__)

_STATE: dict[str, Any] = {
    "original": None,
    "installed": False,
    "ok": {},
    "eps": {},
    "validated": set(),
    "broken": False,
}


def _pack_factor(bits: int) -> int:
    return 8 if bits == 5 else (4 if bits == 6 else 32 // bits)


def _hc_write(hyper_input: mx.array, branch: mx.array, weights: mx.array) -> mx.array:
    injection = branch[..., None, :] * weights[..., None]
    return hyper_input + injection.reshape(*hyper_input.shape)


def _module_ok(module: Any, dtype: Any) -> bool:
    """Whether one HyperConnection module (with inject weights) has the layout the kernels read."""
    from yunshu_engine.kernels.omlx_q4 import hc_prefill_nax as nax

    key = id(module)
    found = _STATE["ok"].get(key)
    if found is not None:
        return bool(found)
    ok = False
    try:
        down, up = module.input_mix_weight_down, module.input_mix_weight_up
        inject = module.block_inject_weight if "block_inject_weight" in module else None
        projections = [down, up] + ([inject] if inject is not None else [])
        ok = (
            inject is not None
            and all(
                isinstance(p, nn.QuantizedLinear)
                and p.bits in _BITS
                and p.group_size == nax.GROUP_SIZE
                and getattr(p, "mode", "affine") == "affine"
                and "bias" not in p
                and p.weight.dtype == mx.uint32
                and p.scales.dtype == dtype
                and p.biases.dtype == dtype
                for p in projections
            )
            and module.hc_norm.weight.dtype == dtype
            and module.hidden_size % nax.UP_COLS == 0
            and (module.hc_count * module.hidden_size)
            % (256 * _pack_factor(inject.bits))
            == 0
        )
    except Exception:  # noqa: BLE001 - an odd pack keeps upstream's loop
        ok = False
    _STATE["ok"][key] = ok
    return ok


def _eps(module: Any) -> mx.array:
    key = id(module)
    eps = _STATE["eps"].get(key)
    if eps is None:
        eps = mx.array([float(module.hc_norm.eps)], dtype=mx.float32)
        mx.eval(eps)
        _STATE["eps"][key] = eps
    return eps


def forward(module: Any, hyper_input: mx.array, write: tuple | None = None) -> tuple:
    """``(mixed [B, T, D], passthrough [B, T, 4 * D], injection [B, T, 4])`` of one hyper-connection.

    ``write`` is the previous block's pending ``(branch [B, T, D], gate [B, T, 4])`` residual write onto ``hyper_input``;
    the passthrough is the written residual."""
    from yunshu_engine.kernels.omlx_q4 import hc_prefill_nax as nax

    hc, hidden = module.hc_count, module.hidden_size
    width = hc * hidden
    lead = hyper_input.shape[:-1]
    rows = 1
    for n in lead:
        rows *= n
    dtype = hyper_input.dtype
    flat = hyper_input.reshape(rows, width)
    pending = None
    if write is not None:
        branch, gate = write
        pending = (branch.reshape(rows, hidden), gate.reshape(rows, hc))
    down, up, inject = (
        module.input_mix_weight_down,
        module.input_mix_weight_up,
        module.block_inject_weight,
    )
    written, normed, inj_part = nax.norm_inject(
        module, flat, pending, rows, hc, hidden, dtype, _eps(module), inject
    )
    if nax.plain_qmm_nax(rows, down.weight.shape[0]):
        act = nax.down_silu(normed, down, rows, hc)
    else:
        act = nn.silu(
            down(normed) / hc
        )  # MLX / the fixed-tile projection splits K here
    mixed, injection = nax.up_tail(act, up, normed, inj_part, rows, hc, hidden)
    passthrough = hyper_input if written is None else written.reshape(hyper_input.shape)
    return (
        mixed.reshape(*lead, hidden),
        passthrough,
        injection.reshape(*lead, hc),
    )


def _reference(module: Any, hyper_input: mx.array, write: tuple | None) -> tuple:
    if write is not None:
        hyper_input = _hc_write(hyper_input, *write)
    mixed, passthrough, injection = module(hyper_input)
    return mixed, passthrough, injection


def _validate(
    module: Any, hyper_input: mx.array, write: tuple | None, out: tuple
) -> tuple[bool, str]:
    """First call of each shape class: the fused result against upstream's chain, to the last bf16 bit of a mixed input
    (about 1% of the maximum). A kernel that disagrees more (a changed MLX, a layout this port misreads) is dropped for good."""
    key = (
        hyper_input.dtype,
        module.input_mix_weight_down.weight.shape[0],
        module.input_mix_weight_up.bits,
    )
    if key in _STATE["validated"]:
        return True, ""
    ref = _reference(module, hyper_input, write)
    mx.eval(out, ref)
    worst = 0.0
    for name, got, want in zip(
        ("mixed", "passthrough", "injection"), out, ref, strict=True
    ):
        a = got.astype(mx.float32)
        b = want.astype(mx.float32)
        err = float(mx.max(mx.abs(a - b)))
        top = float(mx.max(mx.abs(b)))
        rel = err / top if top > 0 else err
        worst = max(worst, rel)
        if not err <= 0.02 * top + 1e-6:
            return (
                False,
                f"{name} differs by {err:.4g} ({rel:.2%} of max {top:.4g}; limit 2%)",
            )
    _STATE["validated"].add(key)
    _STATE["worst_rel"] = max(_STATE.get("worst_rel", 0.0), worst)
    return True, f"worst relative difference {worst:.3%}"


def _eligible(model: Any, hidden: mx.array) -> bool:
    if _STATE["broken"] or hidden.dtype != mx.bfloat16:
        return False
    if mx.default_device() != mx.gpu:
        return False
    from yunshu_engine.kernels import gpu_probe, nax_prefill

    caps = gpu_probe.caps()
    if not (nax_prefill.mlx_supported() and caps.nax and caps.m5_fragments):
        return False
    key = ("model", id(model))
    found = _STATE["ok"].get(key)
    if found is None:
        found = all(
            _module_ok(getattr(layer, name), hidden.dtype)
            for layer in model.layers
            for name in ("attn_hyper_connection", "mlp_hyper_connection")
        )
        _STATE["ok"][key] = found
    return bool(found)


def _call(
    self,
    inputs,
    inputs_embeds=None,
    mask=None,
    cache=None,
    position_ids=None,
    capture_layer_ids=None,
    hidden_sink=None,
    **kwargs,
):
    original = _STATE["original"]
    hidden = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
    rows = int(hidden.shape[0]) * int(hidden.shape[1])
    if (
        hidden.shape[0] != 1
        or rows < MIN_ROWS
        or capture_layer_ids
        or kwargs.get("gdn_sink") is not None
        or cache is None
        or not _eligible(self, hidden)
        or any(getattr(c, "_speculation", None) is not None for c in cache)
        or isinstance(getattr(cache[self.fa_idx], "offset", None), mx.array)
        and cache[self.fa_idx].offset.ndim > 0
    ):
        return original(
            self,
            inputs,
            inputs_embeds,
            mask,
            cache,
            position_ids,
            capture_layer_ids,
            hidden_sink,
            **kwargs,
        )
    return _prefill(self, inputs, hidden, mask, cache, position_ids, hidden_sink)


def _prefill(self, inputs, hidden, mask, cache, position_ids, hidden_sink):
    from yunshu_engine.arch.qwen4 import dflash as qwen4_dflash
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    ql = qwen4_first_module("language")
    engagement.count("qwen4_hc_prefill")
    hidden = mx.tile(hidden, (1, 1, self.args.hc_count))
    fa_mask = ql._create_qwen4_exp_attention_mask(hidden, cache[self.fa_idx])
    ssm_mask = ql._create_qwen3_5_ssm_mask(hidden, cache[self.ssm_idx])
    if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
        ssm_mask = mask
    active = qwen4_dflash._PREFILL_CAPTURE.get()
    write = None  # the pending (branch, gate) residual write onto ``hidden``
    inflight: tuple = ()
    for layer, layer_cache in zip(self.layers, cache, strict=True):
        layer_mask = ssm_mask if layer.is_linear else fa_mask
        if "ple" in layer:
            if write is not None:
                hidden = _hc_write(hidden, *write)
                write = None
            hidden = hidden + layer.ple(hidden, inputs, layer_cache, layer_mask)
        out = _checked(layer.attn_hyper_connection, hidden, write)
        mixed, hyper_input, injection = out
        if layer.is_linear:
            branch = layer.linear_attn(mixed, mask=layer_mask, cache=layer_cache)
        else:
            branch = layer.self_attn(
                mixed, mask=layer_mask, cache=layer_cache, position_ids=position_ids
            )
        mixed, hyper_input, injection2 = _checked(
            layer.mlp_hyper_connection, hyper_input, (branch, injection)
        )
        hidden, write = hyper_input, (layer.mlp(mixed), injection2)
        if active is not None and id(layer) in active[0]:
            selected, captured, streams, width = active
            hidden = _hc_write(hidden, *write)
            write = None
            following = selected[id(layer)]
            captured.append(
                qwen4_dflash.stream_mean(hidden, streams, width)
                if following is None
                else qwen4_dflash.next_layer_mix(following, hidden)
            )
        # Two layers in flight at most: MLX holds a submitted op's buffers until its command buffer completes, and the GPU is
        # slower than the host encodes, so submitting all 40 layers at once held every layer's intermediates (22 GiB per
        # 2048-token span; one layer's are about 0.5 GiB). Waiting for the previous layer while this one runs costs no GPU time.
        current = (hidden, *(write or ()))
        mx.async_eval(*current)
        if inflight:
            mx.eval(*inflight)
        inflight = current
    if write is not None:
        hidden = _hc_write(hidden, *write)
    if hidden_sink is not None:
        hidden_sink.append(hidden)
    return self.hyper_connection_mixer(hidden)


def _checked(module: Any, hyper_input: mx.array, write: tuple | None) -> tuple:
    from yunshu_engine import fallbacks

    if _STATE["broken"]:
        return _reference(module, hyper_input, write)
    try:
        out = forward(module, hyper_input, write)
        ok, detail = _validate(module, hyper_input, write, out)
        if detail and ok:
            logger.info("Qwen4 fused HC prefill checked against upstream: %s", detail)
        if ok:
            engagement.count("qwen4_hc_prefill_fused")
            return out
        why = (
            f"fused prefill disagrees with upstream, dropped for this process: {detail}"
        )
    except Exception as exc:  # noqa: BLE001 - a kernel that fails to build or run: upstream's chain for good
        why = f"{type(exc).__name__}: {exc}"
    _STATE["broken"] = True
    fallbacks.record("qwen4_hc_prefill", why)
    return _reference(module, hyper_input, write)


def install() -> bool:
    """Patch ``Qwen4ExpModel.__call__`` (idempotent); False without a Qwen4 module in mlx-vlm."""
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    language = qwen4_first_module("language")
    if language is None or not hasattr(language, "Qwen4ExpModel"):
        return False
    if _STATE["installed"]:
        return True
    cls = language.Qwen4ExpModel
    _STATE["original"] = cls.__call__
    cls.__call__ = _call
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    language = qwen4_first_module("language")
    assert language is not None
    language.Qwen4ExpModel.__call__ = _STATE["original"]
    _STATE["installed"] = False
    _STATE["ok"].clear()
    _STATE["eps"].clear()
    _STATE["validated"].clear()
    _STATE.pop("worst_rel", None)
    _STATE["broken"] = False
