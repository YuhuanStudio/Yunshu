# SPDX-License-Identifier: Apache-2.0
#
# Kernel adapted from mlx-serve (src/transformer.zig, GDN_PREWORK_SOURCE),
# itself a port of the mlxfast-challenge qwen35_packed_gdn_prework kernel.
"""Fused GDN prework for Qwen3.5/3.6 verify and selected decode paths.

The composed target-verify prework in mlx-vlm's ``Qwen3_5GatedDeltaNet`` —
conv-state concat + depthwise conv1d + SiLU + q/k/v split + reshapes + two
ones-weight RMS norms + two scalar scales + the next conv-state slice — is
~10 small dispatches per GDN layer per verify cycle. On the 27B that is 48
layers x ~0.29 ms (measured sync-mode at S=4 on M3 Ultra), the largest
remaining verify-cycle cost after the attention split.

One Metal launch replaces the whole chain. Numerics notes carried from the
donor kernel: the in-kernel sigmoid uses MLX's own unary formula
(exp-of-abs), which the challenge swept bit-exact over all finite bf16
inputs; the RMS applies the ones-weight rounding then the separate scalar
multiply's rounding — the composed chain's two casts.

For S=2, the next conv state retains one row from the old conv state.
Longer verify windows fill the entire next state from the new qkv rows.
This kernel also runs automatically for compatible FP16/BF16 B1/T1 decode
through Qwen3_5GatedDeltaNet on Metal. Gates,
recurrence, final norm and projections remain unchanged. Other Qwen3.5
decode shapes and prefill keep the stock path. Qwen3.8-Flash-Next (qwen4) has its own tree, ``omlx_q4``.
"""

from __future__ import annotations

import logging

import mlx.core as mx

from yunshu_engine.kernels import gdn_qk_eps, install_registry
from yunshu_engine.kernels.omlx import gdn_verify_fused
from yunshu_engine.kernels.patching import PatchSet

logger = logging.getLogger(__name__)

_PATCHED = False
_PATCHES = PatchSet()
_ENGAGED_LOGGED = False
_KERNEL = None
_VERIFY_REJECT_DIAG = 0
_QWEN35_DECODE_ENGAGED_LOGGED = False
# Widest verify window the fused prework + recurrence take (rows share one lane
# group's shuffle of the per-row decay, so <= 32); every row has the same
# arithmetic whatever the window width.
VERIFY_MAX_ROWS = 32

_SOURCE = """
    uint lane = thread_position_in_threadgroup.x;
    uint batch_idx = threadgroup_position_in_grid.y / uint(S);
    uint row = threadgroup_position_in_grid.y % uint(S);
    uint logical_head = threadgroup_position_in_grid.z;
    constexpr uint q_heads = uint(HK);
    constexpr uint k_head_base = uint(HK);
    constexpr uint v_head_base = 2 * uint(HK);
    bool is_q = logical_head < q_heads;
    bool is_k = logical_head >= k_head_base && logical_head < v_head_base;
    uint head = is_q ? logical_head
               : (is_k ? logical_head - k_head_base : logical_head - v_head_base);
    uint channel_base = is_q ? head * uint(DK)
                       : (is_k ? uint(HK) * uint(DK) + head * uint(DK)
                               : 2 * uint(HK) * uint(DK) + head * uint(DV));
    T activated[4];
    float sumsq = 0.0f;
    T l2acc = T(0);
    for (uint i = 0; i < 4; ++i) {
        uint channel = channel_base + lane * 4 + i;
        float acc = 0.0f;
        for (uint tap = 0; tap < 4; ++tap) {
            uint input_row = row + tap;
            const T xv = input_row < uint(NKEEP)
                ? conv_state[(batch_idx * uint(NKEEP) + input_row) * uint(C) + channel]
                : qkv[(batch_idx * uint(S) + input_row - uint(NKEEP)) * uint(C) + channel];
            acc += float(xv) * float(conv_w[channel * 4 + tap]);
        }
        const T conv = T(acc);
        T sy = T(1) / (T(1) + metal::exp(metal::abs(conv)));
        const T act = conv * ((conv < T(0)) ? sy : T(1) - sy);
        activated[i] = act;
        if (L2) {
            const T sqv = T(float(act) * float(act));
            l2acc = T(float(l2acc) + float(sqv));
        } else {
            float value = float(act);
            sumsq += value * value;
        }
    }
    if (is_q || is_k) {
        uint out_base = ((batch_idx * uint(S) + row) * uint(HK) + head) * uint(DK) + lane * 4;
        if (L2) {
            // Stock Qwen4 L2 chain: x * rsqrt(sum(square(x), -1) + 1e-6),
            // with dk^-0.5 applied to q only.  mx.square rounds per
            // element; mx.sum accumulates each lane's four contiguous
            // bf16 values sequentially, reduces with an fp32 xor tree and
            // rounds once.  Mirror every rounding site exactly.
            float tv = float(l2acc);
            tv += simd_shuffle_xor(tv, short(16));
            tv += simd_shuffle_xor(tv, short(8));
            tv += simd_shuffle_xor(tv, short(4));
            tv += simd_shuffle_xor(tv, short(2));
            tv += simd_shuffle_xor(tv, short(1));
            const T eps = T(float(T(tv)) + float(T(1e-6f)));
            const T inv = T(metal::precise::rsqrt(float(eps)));
            for (uint i = 0; i < 4; ++i) {
                const T l2 = T(float(activated[i]) * float(inv));
                const T value = is_q ? T(float(l2) * float(q_scale)) : l2;
                if (is_q) {
                    q_out[out_base + i] = value;
                } else {
                    k_out[out_base + i] = value;
                }
            }
        } else {
            sumsq = simd_sum(sumsq);
            float inv = metal::precise::rsqrt(sumsq / float(DK) + __QK_RMS_EPS__);
            const T scale = is_q ? q_scale : k_scale;
            for (uint i = 0; i < 4; ++i) {
                const T rms = T(1) * T(float(activated[i]) * inv);
                const T value = scale * rms;
                if (is_q) {
                    q_out[out_base + i] = value;
                } else {
                    k_out[out_base + i] = value;
                }
            }
        }
    } else {
        uint out_base = ((batch_idx * uint(S) + row) * uint(HV) + head) * uint(DV) + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            v_out[out_base + i] = activated[i];
        }
    }
    if (S < NKEEP && row == 0) {
        for (uint old_row = 0; old_row < uint(NKEEP - S); ++old_row) {
            uint dst = (batch_idx * uint(NKEEP) + old_row) * uint(C)
                       + channel_base + lane * 4;
            uint src = (batch_idx * uint(NKEEP) + old_row + uint(S)) * uint(C)
                       + channel_base + lane * 4;
            for (uint i = 0; i < 4; ++i) {
                conv_out[dst + i] = conv_state[src + i];
            }
        }
    }
    if (row + uint(NKEEP) >= uint(S)) {
        uint state_row = row + uint(NKEEP) - uint(S);
        uint raw_base = (batch_idx * uint(S) + row) * uint(C) + channel_base + lane * 4;
        uint state_base = (batch_idx * uint(NKEEP) + state_row) * uint(C) + channel_base + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            conv_out[state_base + i] = qkv[raw_base + i];
        }
    }
"""


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="omlx_qwen35_gdn_prework",
            input_names=["qkv", "conv_state", "conv_w", "q_scale", "k_scale"],
            output_names=["q_out", "k_out", "v_out", "conv_out"],
            source=gdn_qk_eps.render(_SOURCE, "float(DK)"),
        )
    return _KERNEL


def gdn_prework_fused(qkv, conv_state, conv_w, q_scale, k_scale, hk, hv, dk, dv):
    """One fused dispatch. qkv [B,S,C], conv_state [B,3,C], conv_w [C,4,1].

    The Qwen3.5 RMS scaling; the kernel source keeps its L2 branch (template L2=0 here) because the source text is
    pinned byte for byte by the parity fixture.
    """
    batch_size = qkv.shape[0]
    s_len = qkv.shape[1]
    c_dim = qkv.shape[2]
    outs = _kernel()(
        inputs=[qkv, conv_state, conv_w, q_scale, k_scale],
        template=[
            ("T", qkv.dtype),
            ("HK", hk),
            ("HV", hv),
            ("DK", dk),
            ("DV", dv),
            ("NKEEP", 3),
            ("C", c_dim),
            ("S", s_len),
            ("L2", 0),
        ],
        grid=(32, batch_size * s_len, 2 * hk + hv),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (batch_size, s_len, hk, dk),
            (batch_size, s_len, hk, dk),
            (batch_size, s_len, hv, dv),
            (batch_size, 3, c_dim),
        ],
        output_dtypes=[qkv.dtype] * 4,
    )
    return outs


def _qwen35_decode_eligible(module, inputs, mask, cache) -> bool:
    """Check the fused kernel shape, precision and cache requirements."""
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet

    from yunshu_engine.blocks.owned import base_class

    if (
        base_class(type(module))
        is not Qwen3_5GatedDeltaNet  # an owned subclass counts as the model's own class
        or module.training
        or not isinstance(inputs, mx.array)
        or inputs.shape != (1, 1, module.hidden_size)
        or inputs.dtype not in (mx.float16, mx.bfloat16)
        or mx.default_device() != mx.gpu
        or mask is not None
        or type(cache) is not ArraysCache
        or len(cache.cache) != 2
        or cache.is_speculating
        or cache.lengths is not None
        or cache.left_padding is not None
        or module.head_k_dim != 128
        or module.head_v_dim != 128
        or module.conv_kernel_size != 4
        or module.conv1d.weight.shape != (module.conv_dim, 4, 1)
        or module.conv1d.weight.dtype != inputs.dtype
        or getattr(module.conv1d, "bias", None) is not None
    ):
        return False
    return (
        isinstance(cache[0], mx.array)
        and cache[0].shape == (1, 3, module.conv_dim)
        and cache[0].dtype == inputs.dtype
        and isinstance(cache[1], mx.array)
        and cache[1].shape == (1, module.num_v_heads, 128, 128)
        and cache[1].dtype == mx.float32
    )


def apply_qwen35_gdn_prework_patch() -> bool:
    """Install fused prework at ordinary decode and speculative entry points."""
    global _PATCHED
    if _PATCHED:
        return True
    if not mx.metal.is_available():
        return False

    from mlx_vlm.models.qwen3_5 import language as q35
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    cls = q35.Qwen3_5GatedDeltaNet
    original = cls.__call__
    original_verify = Qwen3_5BatchInvariantForward._gated_delta
    scales = {
        dtype: (mx.array(128**-1, dtype=dtype), mx.array(128**-0.5, dtype=dtype))
        for dtype in (mx.float16, mx.bfloat16)
    }

    def decode(self, inputs, mask=None, cache=None, **kwargs):
        from yunshu_engine.kernels import gdn_prefill

        if gdn_prefill.split_projection():
            return original(self, inputs, mask=mask, cache=cache, **kwargs)
        # Runtime extensions (for example capture/verification keywords)
        # must keep their original implementation and cache semantics.
        if kwargs:
            return original(self, inputs, mask=mask, cache=cache, **kwargs)
        if _qwen35_decode_eligible(self, inputs, mask, cache):
            mixed_qkv = self.in_proj_qkv(inputs)
            # The kernel reads projections, convolution weights and state as one dtype.
            if mixed_qkv.dtype != inputs.dtype or mixed_qkv.shape != (
                1,
                1,
                self.conv_dim,
            ):
                return original(self, inputs, mask=mask, cache=cache)
            z = self.in_proj_z(inputs).reshape(1, 1, self.num_v_heads, self.head_v_dim)
            b, a = self._project_gates(inputs)
            q_scale, k_scale = scales[inputs.dtype]
            q, k, v, conv_state = gdn_prework_fused(
                mixed_qkv,
                cache[0],
                self.conv1d.weight,
                q_scale,
                k_scale,
                self.num_k_heads,
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
            )
            # An ordinary ArraysCache has no speculative history to record.
            # Compute both next states first, then commit them together;
            # never retry stock code against a partially advanced cache.
            out, state = q35.gated_delta_update(
                q,
                k,
                v,
                a,
                b,
                self.A_log,
                self.dt_bias,
                state=cache[1],
                use_kernel=True,
            )
            out = self.norm(out, z)
            result = self.out_proj(out.reshape(1, 1, -1))
            cache[0], cache[1] = conv_state, state
            cache.advance(1)
            q35._qwen3_5_advance_lengths_info(cache, 1)
            global _QWEN35_DECODE_ENGAGED_LOGGED
            if not _QWEN35_DECODE_ENGAGED_LOGGED:
                _QWEN35_DECODE_ENGAGED_LOGGED = True
                logger.info("Qwen B1/T1 fused GDN prework engaged")
            return result

        return original(self, inputs, mask=mask, cache=cache)

    def verify(verifier, layer, inputs, mask, cache):
        length = inputs.shape[1]
        # The fused prework emits the stock Qwen3.5 RMS scaling, bit-exact to the verifier's normalize.
        compatible_norm = (
            type(verifier)._normalize_gated_delta_qk
            is Qwen3_5BatchInvariantForward._normalize_gated_delta_qk
        )
        min_length = 2
        if not (
            compatible_norm
            and cache is not None
            and cache.is_speculating
            and min_length <= length <= VERIFY_MAX_ROWS
            and mask is None
            and inputs.dtype in (mx.bfloat16, mx.float16)
            and layer.conv_kernel_size == 4
            and layer.head_k_dim == 128
            and layer.head_v_dim == 128
            and cache.lengths is None
            and cache[0] is not None
            and cache[0].shape[0] == inputs.shape[0]
            and cache[0].dtype == inputs.dtype
            and layer.conv1d.weight.dtype == inputs.dtype
            and getattr(layer.conv1d, "bias", None) is None
        ):
            global _VERIFY_REJECT_DIAG
            # Only verify-width calls can engage; skip S=1 decode probes.
            if cache is not None and length >= min_length and _VERIFY_REJECT_DIAG < 3:
                _VERIFY_REJECT_DIAG += 1
                failed = [
                    name
                    for name, ok in (
                        ("norm", compatible_norm),
                        ("speculating", cache.is_speculating),
                        ("length", min_length <= length <= VERIFY_MAX_ROWS),
                        ("mask", mask is None),
                        ("inputs_dtype", inputs.dtype in (mx.bfloat16, mx.float16)),
                        ("conv_kernel", layer.conv_kernel_size == 4),
                        ("dk128", layer.head_k_dim == 128),
                        ("dv128", layer.head_v_dim == 128),
                        ("lengths", cache.lengths is None),
                        (
                            "c0",
                            cache[0] is not None
                            and cache[0].shape[0] == inputs.shape[0]
                            and cache[0].dtype == inputs.dtype,
                        ),
                        (
                            "conv_w",
                            layer.conv1d.weight.dtype == inputs.dtype
                            and getattr(layer.conv1d, "bias", None) is None,
                        ),
                    )
                    if not ok
                ]
                logger.info(
                    "[gdn-prework] verify gate reject: %s (verifier=%s S=%d)",
                    failed,
                    type(verifier).__name__,
                    length,
                )
            return original_verify(verifier, layer, inputs, mask, cache)
        mixed_qkv, z, b, a = verifier._linears(
            (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a),
            inputs,
        )
        inv = layer.head_k_dim**-0.5
        q_scale = mx.array(inv * inv, dtype=inputs.dtype)
        k_scale = mx.array(inv, dtype=inputs.dtype)
        q, k, v, conv_state = gdn_prework_fused(
            mixed_qkv,
            cache[0],
            layer.conv1d.weight,
            q_scale,
            k_scale,
            layer.num_k_heads,
            layer.num_v_heads,
            layer.head_k_dim,
            layer.head_v_dim,
        )
        fused = gdn_verify_fused.fused_eligible(layer, q, cache, length)
        if fused and 0 not in cache._speculation["records"]:
            gdn_verify_fused.record_window(
                cache, 0, cache[0], mixed_qkv, layer.conv_kernel_size - 1
            )
        else:
            conv_input = mx.concatenate([cache[0], mixed_qkv], axis=1)
            cache.record_speculative_window(0, conv_input, layer.conv_kernel_size - 1)
        cache[0] = conv_state
        if fused:
            out = gdn_verify_fused.verify_block(layer, cache, q, k, v, a, b, z)
        else:
            out, _ = q35.gated_delta_update(
                q,
                k,
                v,
                a,
                b,
                layer.A_log,
                layer.dt_bias,
                cache=cache,
                use_kernel=not layer.training,
            )
        if hasattr(cache, "advance"):
            cache.advance(length)
            q35._qwen3_5_advance_lengths_info(cache, length)
        if not fused:
            out = layer.norm(
                out, z.reshape(inputs.shape[0], length, -1, layer.head_v_dim)
            ).reshape(inputs.shape[0], length, -1)
        result = verifier._linear(layer.out_proj, out)
        global _ENGAGED_LOGGED
        if not _ENGAGED_LOGGED:
            _ENGAGED_LOGGED = True
            logger.info(
                "[gdn-prework] fused verify prework engaged (S=%d)",
                length,
            )
        return result

    _PATCHES.setattr(cls, "__call__", decode)
    _PATCHES.setattr(cls, "_omlx_gdn_prework_patched", True)
    _PATCHES.setattr(Qwen3_5BatchInvariantForward, "_gated_delta", verify)
    gdn_verify_fused.apply_arrays_cache_replay_patch()
    _PATCHED = True
    logger.info("Qwen fused GDN prework patch applied")
    return True


def uninstall_qwen35_gdn_prework_patch() -> None:
    """Put back the GatedDeltaNet call and the verifier's ``_gated_delta``."""
    global _PATCHED
    _PATCHES.restore()
    _PATCHED = False


install_registry.register(
    "kernels.omlx.gdn_prework", uninstall_qwen35_gdn_prework_patch, patches=_PATCHES
)
