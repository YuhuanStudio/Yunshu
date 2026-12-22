# Patches upstream (MIT): mlx-vlm qwen4_exp Qwen4ExpBatchInvariantForward._model (tracked in vendor.json;
# Blaizzy/mlx-vlm). The kernels it calls are derived from ashhart/TensorFold (Apache-2.0), see
# kernels/tf_flash_next/.
"""Qwen4-Exp layer loop on TensorFold's fused hyper-connection kernels.

Upstream runs each of the 97 hyper-connection (HC) calls of a decode step as about 14 small kernels
(inject, norm, down projection, SiLU, up projection, sigmoid mix, inject gates).  TensorFold's chain does
the same work as three: ``hc_norm`` (write the previous block's branch back into the four residual streams
and take per-stream sums of squares), ``hc_project`` (down projection, SiLU, up projection, sigmoid mix and
the inject gates, split over the matrix units).  On the real oQ4e weights a chain of 97 dependent calls took
7.95 ms with the upstream path and 2.79 ms with these kernels (flashnext80-hcbench).

Each row's result is independent of the other rows and of how many rows are in flight (TensorFold's row and
tile paths are bit-equal), so a single decode step, a verify window, a prefill chunk and a batched step all
agree with each other; they differ from the upstream HC arithmetic in the last bf16 bit of the mixed input
(about 1% of the maximum), which is the reason this path is an A/B-gated option.

Everything else in the layer (attention, gated delta net, MoE, PLE) is upstream's code, called unchanged.
"""

from __future__ import annotations

import contextlib
from typing import Any

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.arch.qwen4.kernels.tf_flash_next.base import MAX_ROWS

# Per-call telemetry of the GDN fused wrappers (~31/step on the packed decode path): engagement's
# unlocked cell pattern (the name is a path_matrix feature; snapshot semantics identical to count()).
_GDN_FUSED_CELL = engagement.cheap("qwen4_gdn_fused")

# qwen4_exp had no _gated_delta of its own before GDNWindowRecurrence.install(cache_replay=True)
_INHERITED = object()

_STATE: dict[str, Any] = {
    "original": None,
    "installed": False,
    "modules": {},
    "moe": True,
    "gdn_original": None,
}


def _note_model_fallback(hidden: Any, model: Any) -> None:
    """Counted: a fused-HC forward on an installed pack that takes the upstream layer loop."""
    from yunshu_engine import fallbacks

    fallbacks.record(
        "tf_hc_forward_model",
        lambda: (
            f"hidden={hidden.dtype} layers={len(model.layers)}: upstream layer loop"
        ),
    )


def _note_fallback(kind: str, module: Any, exc: BaseException) -> None:
    from yunshu_engine import fallbacks

    shapes = {
        k: tuple(v.shape)
        for k, v in (
            module.parameters() if hasattr(module, "parameters") else {}
        ).items()
        if hasattr(v, "shape")
    }
    fallbacks.record(
        kind, f"{type(module).__name__} {type(exc).__name__}: {exc} (params {shapes})"
    )


def _plan(module: Any) -> Any:
    """Cached kernel inputs of one HyperConnection module, or None when its weights are not affine."""
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next.base import (
        AFFINE_BITS,
        QWeights,
    )
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next.inputs import floats

    key = id(module)
    plan = _STATE["modules"].get(key)
    if plan is not None:
        return plan if plan != "ineligible" else None
    try:
        linears = [module.input_mix_weight_down, module.input_mix_weight_up]
        inject = (
            getattr(module, "block_inject_weight", None)
            if "block_inject_weight" in module
            else None
        )
        for lin in linears + ([inject] if inject is not None else []):
            if (
                getattr(lin, "mode", "affine") != "affine"
                or lin.bits not in AFFINE_BITS
            ):
                raise ValueError("not affine")
        down = QWeights.of(
            *([linears[0], inject] if inject is not None else [linears[0]])
        )
        up = QWeights.of(linears[1])
        norm_scale = (1.0 + module.hc_norm.weight.astype(mx.float32)).reshape(-1)
        plan = {
            "down": down,
            "up": up,
            "scale": norm_scale,
            "eps": floats([module.hc_norm.eps]),
            "low": int(linears[0].weight.shape[0]),
            "streams": int(module.hc_count),
        }
        mx.eval(
            down.weight,
            down.scales,
            down.biases,
            up.weight,
            up.scales,
            up.biases,
            norm_scale,
        )
    except Exception as exc:  # noqa: BLE001 - any odd pack keeps the upstream path
        _note_fallback("tf_hc_plan", module, exc)
        _STATE["modules"][key] = "ineligible"
        return None
    _STATE["modules"][key] = plan
    return plan


def _dense_rows(linear: Any) -> Any:
    """A router linear's rows in bf16 (a quantized one dequantized): one matvec takes them all."""
    if hasattr(linear, "scales"):
        return mx.dequantize(
            linear.weight,
            linear.scales,
            linear.biases,
            group_size=linear.group_size,
            bits=linear.bits,
        ).astype(mx.bfloat16)
    return linear.weight.astype(mx.bfloat16)


def _moe_plan(mlp: Any) -> Any:
    """Router rows (experts + shared gate) and projections for the fused MoE kernels, or None."""
    key = ("moe", id(mlp))
    plan = _STATE["modules"].get(key)
    if plan is not None:
        return plan if plan != "ineligible" else None
    try:
        from yunshu_engine.arch.qwen4.kernels.tf_flash_next.experts import _format

        sw, se = (
            getattr(mlp.switch_mlp, "inner", mlp.switch_mlp),
            mlp.shared_expert,
        )  # a streamed switch: its arena projections
        _format(sw.gate_proj, sw.up_proj)
        _format(sw.down_proj)
        _format(se.gate_proj, se.up_proj)
        _format(se.down_proj)
        router_rows = mx.concatenate(
            [_dense_rows(mlp.gate), _dense_rows(mlp.shared_expert_gate)]
        )
        mx.eval(router_rows)
        # expert_gateup's K tile; raising here keeps the upstream MoE for this layer
        if router_rows.shape[-1] % 512:
            raise ValueError(f"hidden {router_rows.shape[-1]} is not a multiple of 512")
        plan = {
            "router": router_rows,
            "top_k": int(mlp.top_k),
            "experts": int(mlp.num_experts),
            "sw": sw,
            "se": se,
        }
    except Exception as exc:  # noqa: BLE001 - any odd format keeps the upstream MoE for that layer
        _note_fallback("tf_moe_plan", mlp, exc)
        _STATE["modules"][key] = "ineligible"
        return None
    _STATE["modules"][key] = plan
    return plan


def chunked_window_moe(mlp: Any, x2d: Any) -> Any:
    """The routed MoE of a verify pack of 2..HC_MAX_ROWS rows on the oMLX kernels, or None (a decline, counted inside). The window kernels take 8
    rows, so a wider pack runs in chunks of 8 (a lone trailing row is a one-token decode): every chunk takes the same fused router (the routing
    runs inside the gate+up launch, one-token arithmetic per row), so a row's output does not depend on how many rows share the pack
    (tests/unit/test_qwen4_omlx_moe_bits.py: 2/8/9/12/16 rows bit-equal to per-row decode)."""
    from yunshu_engine.arch.qwen4.kernels import omlx_decode

    parts: Any = []
    for lo in range(0, x2d.shape[0], 8):
        part = x2d[lo : lo + 8]
        if part.shape[0] == 1:
            got = omlx_decode.decode_moe(mlp, part.reshape(1, 1, -1))
        else:
            got = omlx_decode.verify_moe(mlp, part)
        if got is None:
            return None
        parts.append(got.reshape(part.shape))
    y = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
    return y.reshape(x2d.shape)


def _moe(mlp: Any, x2d: Any) -> Any:
    """Fused router + experts for <= MAX_ROWS rows: ("grouped", (Y, weights, logits)) for the next hc_norm."""
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import experts

    plan = _moe_plan(mlp)
    if not _STATE["moe"] or plan is None:
        return None
    if x2d.shape[0] > MAX_ROWS:
        # a decode/verify batch past the kernel's row cap (not a prefill chunk) is a perf cliff
        if x2d.shape[0] <= 256:
            from yunshu_engine import fallbacks

            fallbacks.record(
                "tf_moe_rows", lambda: f"{x2d.shape[0]} rows > MAX_ROWS {MAX_ROWS}"
            )
        return None
    # one decode token (decode_moe) on the oMLX routed kernels (windows only when MOE_WINDOW_MAX_ROWS allows);
    # a decline (None, counted inside) keeps the current path below
    from yunshu_engine.arch.qwen4.kernels import omlx_decode

    if omlx_decode.enabled():
        if x2d.shape[0] == 1:
            y = omlx_decode.decode_moe(mlp, x2d.reshape(1, 1, -1))
            if y is not None:
                return "plain", (y.reshape(1, x2d.shape[-1]),)
        elif x2d.shape[0] <= omlx_decode.HC_MAX_ROWS:
            y = chunked_window_moe(mlp, x2d)
            if y is not None:
                return "plain", (y,)
    logits = experts.router(x2d, plan["router"])
    sw, se = plan["sw"], plan["se"]
    arena = getattr(mlp.switch_mlp, "arena", None)
    if arena is None:
        return "grouped", _grouped(experts, plan, sw, se, x2d, logits, None)
    # Experts served from a slot arena: the same kernels, reading by slot. Rows go in chunks whose experts fit the
    # arena (rows are independent in every kernel, so each row's bits do not depend on the chunking).
    host = experts.picks(logits, plan["top_k"], plan["experts"])
    parts = []
    for lo, hi in arena.chunks(host):
        parts.append(
            _grouped(experts, plan, sw, se, x2d[lo:hi], logits[lo:hi], arena.map)
        )
        arena.reads(
            parts[-1][0], parts[-1][1]
        )  # the next chunk's experts load in place over slots this one still reads
    y = (
        parts[0][0]
        if len(parts) == 1
        else mx.concatenate([p[0] for p in parts], axis=0)
    )
    weights = (
        parts[0][1]
        if len(parts) == 1
        else mx.concatenate([p[1] for p in parts], axis=0)
    )
    return "grouped", (y, weights, logits)


def _grouped(
    experts: Any, plan: Any, sw: Any, se: Any, x2d: Any, logits: Any, slots: Any
) -> Any:
    act, picks, weights = experts.expert_gateup(
        x2d,
        logits,
        plan["top_k"],
        plan["experts"],
        sw.gate_proj,
        sw.up_proj,
        shared=(se.gate_proj, se.up_proj),
        slots=slots,
    )
    y = experts.expert_down_y(act, picks, sw.down_proj, se.down_proj)
    return y, weights, logits


def _point_gated_delta() -> bool:
    """The verify half of ``blocks.gdn_window.GDNWindowRecurrence.install(cache_replay=True)``: Gated DeltaNet verify rows run on the oMLX Qwen4 fused plan (see kernels/qwen4_gdn.py) on
    both qwen4_exp layer loops: the fused-HC one above and the upstream one a pack whose HC weights
    are not affine keeps (TensorFold 2-bit). The block adds the ArraysCache deferred-rollback record.
    Lossless, so always on (fngdn-1029c/1030long: 0 identity mismatches at 1K-128K, decode +2-8%).
    Idempotent; only the qwen4_exp class is patched (Qwen3.5 keeps its own)."""
    try:
        from yunshu_engine.arch.qwen4.family import qwen4_first_module

        language = qwen4_first_module("language")
    except Exception:  # noqa: BLE001 - mlx_vlm without a Qwen4 module
        return False
    if language is None:
        return False
    from yunshu_engine.arch.qwen4.kernels import qwen4_gdn

    cls = language.Qwen4ExpBatchInvariantForward
    if _STATE["gdn_original"] is None:
        # The composed layer is resolved per call through the MRO, as before: the oMLX prework later
        # replaces Qwen3_5BatchInvariantForward._gated_delta, and that is the one a fallback must run.
        _STATE["gdn_original"] = cls.__dict__.get("_gated_delta", _INHERITED)

        def original(v, lyr, x, m, c):
            return super(cls, v)._gated_delta(lyr, x, m, c)

        def _gated_delta(self, layer, mixed, mask, cache):
            _GDN_FUSED_CELL[0] += 1
            return qwen4_gdn.gated_delta(
                self,
                layer,
                mixed,
                mask,
                cache,
                original,
            )

        def _gated_delta_rows(self, layer, mixed, spans, masks, caches):
            _GDN_FUSED_CELL[0] += 1
            return qwen4_gdn.gated_delta_rows(
                self, layer, mixed, spans, masks, caches, original
            )

        cls._gated_delta = _gated_delta
        cls._gated_delta_rows = _gated_delta_rows
    return True


def eligible(model: Any) -> bool:
    """Every layer's two HC modules have affine weights the kernels read (decided once per model)."""
    key = ("model", id(model))
    found = _STATE["modules"].get(key)
    if found is None:
        found = all(
            _plan(getattr(layer, name)) is not None
            for layer in model.layers
            for name in ("attn_hyper_connection", "mlp_hyper_connection")
        )
        _STATE["modules"][key] = found
    return bool(found)


def _tf_model(
    self,
    model,
    inputs,
    cache,
    inputs_embeds,
    position_ids,
    *,
    capture_layer_ids=(),
    hidden_sink=None,
):
    from yunshu_engine.arch.qwen4 import dflash as qwen4_dflash
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    engagement.count("qwen4_fused_hc")  # once per forward step
    ql = qwen4_first_module("language")

    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import hc as tf_hc

    hidden = model.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
    if hidden.dtype != mx.bfloat16 or not eligible(model):
        if _STATE["installed"]:
            _note_model_fallback(hidden, model)
        if hidden_sink is None:
            return _STATE["original"](
                self, model, inputs, cache, inputs_embeds, position_ids
            )
        # The upstream loop has no capture argument. Retain its arithmetic for
        # packs whose HC weights cannot use the fused kernels.
        hidden = mx.tile(hidden, (1, 1, model.args.hc_count))
        cache = cache if cache is not None else [None] * len(model.layers)
        fa_mask = ql._create_qwen3_5_attention_mask(hidden, cache[model.fa_idx])
        ssm_mask = ql._create_qwen3_5_ssm_mask(hidden, cache[model.ssm_idx])
        mix = qwen4_dflash.reduction_of(model) == "next_layer_mix"
        for index, (layer, entry) in enumerate(zip(model.layers, cache, strict=True)):
            hidden = self._layer(
                layer,
                hidden,
                inputs,
                ssm_mask if layer.is_linear else fa_mask,
                entry,
                position_ids,
            )
            if index in capture_layer_ids:
                hidden_sink.append(
                    qwen4_dflash.next_layer_mix(model.layers[index + 1], hidden)
                    if mix
                    else hidden.reshape(
                        *hidden.shape[:-1], model.args.hc_count, model.args.hidden_size
                    ).mean(axis=-2)
                )
            mx.async_eval(hidden)
        return hidden
    hidden = mx.tile(hidden, (1, 1, model.args.hc_count))
    if cache is None:
        cache = [None] * len(model.layers)
    fa_mask = ql._create_qwen3_5_attention_mask(hidden, cache[model.fa_idx])
    ssm_mask = ql._create_qwen3_5_ssm_mask(hidden, cache[model.ssm_idx])
    batch, length, width = hidden.shape
    rows = batch * length
    dims = width // model.args.hc_count
    streams = model.args.hc_count

    def norm(h, pending=None):
        if pending is None:
            return tf_hc.hc_norm(h, streams=streams, write_back="none")
        kind, branch, inject = pending
        return tf_hc.hc_norm(
            h, streams=streams, write_back=kind, branch=branch, inject=inject
        )

    def project(hn, ssp, module):
        plan = _plan(module)
        return tf_hc.hc_project(
            hn,
            ssp,
            plan["down"],
            plan["up"],
            plan["scale"],
            eps=plan["eps"],
            streams=plan["streams"],
            low=plan["low"],
        )

    h = hidden.reshape(rows, width)
    pending = (
        None  # (branch [rows, dims], inject gates) of the previous layer's MoE block
    )
    mix = (
        hidden_sink is not None and qwen4_dflash.reduction_of(model) == "next_layer_mix"
    )
    for index, (layer, layer_cache) in enumerate(zip(model.layers, cache, strict=True)):
        layer_mask = ssm_mask if layer.is_linear else fa_mask
        hn, ssp = norm(h, pending)
        if "ple" in layer:
            stream = hn.reshape(batch, length, width)
            stream = stream + self._ple(
                layer.ple, stream, inputs, layer_cache, layer_mask
            )
            hn = stream.reshape(rows, width)
            _, ssp = norm(hn)
        mixed, inject = project(hn, ssp, layer.attn_hyper_connection)
        mixed = mixed.reshape(batch, length, dims)
        if mix and (index - 1) in capture_layer_ids:
            # the mix this layer's mixer reads from the previous layer's output
            hidden_sink.append(mixed)
        if layer.is_linear:
            branch = self._gated_delta(
                layer.linear_attn, mixed, layer_mask, layer_cache
            )
        else:
            branch = self._qsa_attention(
                layer.self_attn, mixed, layer_cache, position_ids, layer_mask
            )
        hn2, ssp2 = norm(hn, ("plain", (branch.reshape(rows, dims),), inject))
        mixed, inject2 = project(hn2, ssp2, layer.mlp_hyper_connection)
        fused = _moe(layer.mlp, mixed)
        if fused is None:
            branch2 = self._feed_forward(layer.mlp, mixed.reshape(batch, length, dims))
            fused = ("plain", (branch2.reshape(rows, dims),))
        h = hn2
        pending = (fused[0], fused[1], inject2)
        if hidden_sink is not None and not mix and index in capture_layer_ids:
            committed, _ = norm(h, pending)
            hidden_sink.append(
                committed.reshape(batch, length, streams, dims).mean(axis=-2)
            )
        mx.async_eval(h, *fused[1])
    hn, _ = norm(h, pending)
    return hn.reshape(batch, length, width)


def set_moe(enabled: bool) -> None:
    """Route the MoE blocks through the fused router + expert kernels (default) or keep upstream's."""
    _STATE["moe"] = bool(enabled)


def install() -> bool:
    """Run the qwen4_exp layer loop on the fused HC kernels (idempotent)."""
    try:
        from yunshu_engine.arch.qwen4.family import qwen4_first_module

        language = qwen4_first_module("language")
    except Exception:  # noqa: BLE001 - mlx_vlm without a Qwen4 module
        return False
    if language is None:
        return False
    cls = language.Qwen4ExpBatchInvariantForward
    if _STATE["installed"]:
        return True
    _STATE["original"] = cls._model
    cls._model = _tf_model
    _STATE["installed"] = True
    return True


def forget(model) -> None:
    """Drop the plans of one model's modules (they hold its weights) when its engine stops.

    Plans are keyed by ``id()``, so a stale entry could also alias a later module at the same
    address.
    """
    plans = _STATE["modules"]
    if not plans or model is None:
        return
    ids = {id(model)}
    with contextlib.suppress(Exception):
        ids.update(id(m) for m in model.modules())
    for key in list(plans):
        if (key[1] if isinstance(key, tuple) else key) in ids:
            del plans[key]


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    language = qwen4_first_module("language")
    assert language is not None
    language.Qwen4ExpBatchInvariantForward._model = _STATE["original"]
    saved = _STATE["gdn_original"]
    if "_gated_delta_rows" in language.Qwen4ExpBatchInvariantForward.__dict__:
        del language.Qwen4ExpBatchInvariantForward._gated_delta_rows
    if saved is _INHERITED:
        del language.Qwen4ExpBatchInvariantForward._gated_delta
    elif saved is not None:
        language.Qwen4ExpBatchInvariantForward._gated_delta = saved
    _STATE["gdn_original"] = None
    _STATE["installed"] = False
    _STATE["modules"].clear()
