"""MSL fragments shared by the Qwen4 (Flash-Next) fused GDN kernels of ``omlx_q4/gdn_prework``.

The decode prework, the B1/T1 decode step and the S-row verify step run the same arithmetic in three launch shapes: the
activation of a conv channel, the L2 butterfly store of q/k/v, the beta and g gates, the delta-rule recurrence and the norm
gate. Each is written once here, as a fragment with ``@NAME@`` slots for what a launch shape changes (the threadgroup-memory
row offset ``t * DK + ``, the step index, the gate sources); the three templates place the fragments at their own
indentation, and ``render`` produces the kernel source. The rendered sources are byte-identical to the three hand-written
copies they replaced (the hashes in tests/unit/fixtures/gdn_prework_kernels.json pin them), so every kernel is the same
kernel; a change to one of the shared lines now changes all launch shapes together.
"""

from __future__ import annotations

import re

_ACT = """\
const T conv = T(acc);
const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
activated[i] = act;
const T sqv = T(float(act) * float(act));
l2acc = T(float(l2acc) + float(sqv));"""

_L2_STORE = """\
if (is_q || is_k) {
    float tv_sum = float(l2acc);
    tv_sum += simd_shuffle_xor(tv_sum, short(16));
    tv_sum += simd_shuffle_xor(tv_sum, short(8));
    tv_sum += simd_shuffle_xor(tv_sum, short(4));
    tv_sum += simd_shuffle_xor(tv_sum, short(2));
    tv_sum += simd_shuffle_xor(tv_sum, short(1));
    const T eps_l2 = T(float(T(tv_sum)) + float(T(1e-6f)));
    const T inv = T(metal::precise::rsqrt(float(eps_l2)));
    for (uint i = 0; i < 4; ++i) {
        const T l2 = T(float(activated[i]) * float(inv));
        if (is_q) {
            tq[@T@lane * 4 + i] = T(float(l2) * float(q_scale));
        } else {
            tk[@T@lane * 4 + i] = l2;
        }
    }
} else {
    for (uint i = 0; i < 4; ++i) {
        tv[@TV@lane * 4 + i] = activated[i];
    }
}"""

_BETA = """\
// MLX's Sigmoid functor, rounded to T once.
const auto by = 1 / (1 + metal::precise::exp(metal::abs(bv)));
@BETA@ = T((bv < T(0)) ? by : 1 - by);"""

_G_GATE = """\
const T apd = T(float(@A@) + float(dt_bias[head]));
const T neg_abs = -metal::abs(apd);
const T exp_term = T(metal::precise::exp(float(neg_abs)));
const T log_term = T(omlx_log1p(float(exp_term)));
const T positive = metal::max(apd, T(0));
const T sp = T(float(positive) + float(log_term));
float ea = metal::precise::exp(float(A_log[head]));
@G@ = metal::precise::exp(-(ea * float(sp)));"""

_RECURRENCE = """\
float gt = static_cast<float>(tg_g[@S@]);
const threadgroup T* q_ = tq + @TQ@lane_in_row * values_per_lane;
const threadgroup T* k_ = tk + @TQ@lane_in_row * values_per_lane;

float part[partials_per_lane];
for (int pb = 0; pb < partials_per_lane; ++pb) {
  float acc = 0.0f;
  for (int i = 0; i < 4; ++i) {
    int e = pb * 4 + i;
    state[e] = state[e] * gt;
    acc += state[e] * static_cast<float>(k_[e]);
  }
  part[pb] = acc;
}
float kv_mem =
    ((part[0] + part[1]) + (part[2] + part[3])) +
    ((part[4] + part[5]) + (part[6] + part[7]));
kv_mem += simd_shuffle_xor(kv_mem, 1);
kv_mem += simd_shuffle_xor(kv_mem, 2);

auto delta =
    (static_cast<float>(tv[@TV@dv_idx]) - kv_mem) *
    static_cast<float>(tg_beta[@S@]);

for (int pb = 0; pb < partials_per_lane; ++pb) {
  float acc = 0.0f;
  for (int i = 0; i < 4; ++i) {
    int e = pb * 4 + i;
    state[e] = state[e] + static_cast<float>(k_[e]) * delta;
    acc += state[e] * static_cast<float>(q_[e]);
  }
  part[pb] = acc;
}
float row_out =
    ((part[0] + part[1]) + (part[2] + part[3])) +
    ((part[4] + part[5]) + (part[6] + part[7]));
row_out += simd_shuffle_xor(row_out, 1);
row_out += simd_shuffle_xor(row_out, 2);
if (lane_in_row == 0) {
  ty[@TV@dv_idx] = static_cast<T>(row_out);
}"""

_NORM_GATE = """\
float xs[4];
float sumsq = 0.0f;
for (uint i = 0; i < 4; ++i) {
    xs[i] = float(@XS@);
    sumsq += xs[i] * xs[i];
}
sumsq = simd_sum(sumsq);
float inv = metal::precise::rsqrt(sumsq / float(DV) + float(eps));
for (uint i = 0; i < 4; ++i) {
    const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
    float zv = float(@ZV@);
    float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(zv)));
    float sig = zv < 0.0f ? sy : 1.0f - sy;
    out[base + i] = T(float(normed) * sig);
}"""

_DECODE_STEP = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / uint(HV / HK);
    threadgroup T tq[DK];
    threadgroup T tk[DK];
    threadgroup T tv[DV];
    threadgroup T ty[DV];
    threadgroup float tg_g[1];
    threadgroup T tg_beta[1];

    // Recurrence geometry (packed kernel): four lanes per value row.
    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = DK / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    const int lane_in_row = int(lane) & (lanes_per_row - 1);
    const int dv_idx = int(sg) * rows_per_simdgroup + int(lane) / lanes_per_row;
    auto i_state = state_in + (int(hv) * DV + dv_idx) * DK + lane_in_row * values_per_lane;
    auto o_state = state_out + (int(hv) * DV + dv_idx) * DK + lane_in_row * values_per_lane;

    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) {
      state[i] = static_cast<float>(i_state[i]);
    }

    if (sg < 3) {
        const bool is_q = sg == 0;
        const bool is_k = sg == 1;
        const uint head = (is_q || is_k) ? hk : hv;
        const uint channel_base = is_q ? head * uint(DK)
                           : (is_k ? uint(HK) * uint(DK) + head * uint(DK)
                                   : 2 * uint(HK) * uint(DK) + head * uint(DV));
        const bool write_conv = !(is_q || is_k) || (hv % uint(HV / HK)) == 0;

        T activated[4];
        T l2acc = T(0);
        for (uint i = 0; i < 4; ++i) {
            uint channel = channel_base + lane * 4 + i;
            float acc = 0.0f;
            for (uint tap = 0; tap < 3; ++tap) {
                acc += float(conv_state[tap * uint(C) + channel])
                     * float(conv_w[channel * 4 + tap]);
            }
            acc += float(qkv[channel]) * float(conv_w[channel * 4 + 3]);
            @ACT@
            if (write_conv) {
                conv_out[channel] = conv_state[uint(C) + channel];
                conv_out[uint(C) + channel] = conv_state[2 * uint(C) + channel];
                conv_out[2 * uint(C) + channel] = qkv[channel];
            }
        }

        @L2STORE@
    } else if (sg == 3 && lane == 0) {
        const uint head = hv;
        const T bv = b_in[head];
        @BETA@

        @GVAL@
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        @REC@

        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<float>(state[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        uint base = hv * uint(DV) + lane * 4;
        @NG@
    }
"""

_VERIFY_STEP = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / uint(HV / HK);
    constexpr uint simdgroups = uint(DV) / 8;
    constexpr uint z_off = uint(C);
    constexpr uint b_off = z_off + uint(HV) * uint(DV);
    constexpr uint a_off = b_off + uint(HV);
    constexpr uint P = a_off + uint(HV);
    threadgroup T tq[S * DK];
    threadgroup T tk[S * DK];
    threadgroup T tv[S * DV];
    threadgroup T ty[S * DV];
    threadgroup float tg_g[S];
    threadgroup T tg_beta[S];

    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = DK / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    const int lane_in_row = int(lane) & (lanes_per_row - 1);
    const int dv_idx = int(sg) * rows_per_simdgroup + int(lane) / lanes_per_row;
    const int state_offset =
        (int(hv) * DV + dv_idx) * DK + lane_in_row * values_per_lane;

    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) {
      state[i] = static_cast<float>(state_in[state_offset + i]);
    }

    for (uint task = sg; task < 3 * uint(S); task += simdgroups) {
        const uint t = task / 3;
        const bool is_q = task % 3 == 0;
        const bool is_k = task % 3 == 1;
        const uint head = (is_q || is_k) ? hk : hv;
        const uint channel_base = is_q ? head * uint(DK)
                           : (is_k ? uint(HK) * uint(DK) + head * uint(DK)
                                   : 2 * uint(HK) * uint(DK) + head * uint(DV));
        const bool write_conv = !(is_q || is_k) || (hv % uint(HV / HK)) == 0;

        T activated[4];
        T l2acc = T(0);
        for (uint i = 0; i < 4; ++i) {
            uint channel = channel_base + lane * 4 + i;
            float acc = 0.0f;
            for (uint tap = 0; tap < 3; ++tap) {
                const uint src = t + tap;
                const T xv = src < 3 ? conv_state[src * uint(C) + channel]
                                     : proj[(src - 3) * P + channel];
                acc += float(xv) * float(conv_w[channel * 4 + tap]);
            }
            const T x_t = proj[t * P + channel];
            acc += float(x_t) * float(conv_w[channel * 4 + 3]);
            @ACT@
            if (write_conv) {
                window[(3 + t) * uint(C) + channel] = x_t;
                if (t == 0) {
                    for (uint row = 0; row < 3; ++row) {
                        window[row * uint(C) + channel] = conv_state[row * uint(C) + channel];
                        const uint src = uint(S) + row;
                        conv_out[row * uint(C) + channel] = src < 3
                            ? conv_state[src * uint(C) + channel]
                            : proj[(src - 3) * P + channel];
                    }
                }
            }
        }

        @L2STORE@
    }
    if (sg == simdgroups - 1 && lane < uint(S)) {
        const uint t = lane;
        const uint head = hv;
        const T bv = proj[t * P + b_off + head];
        @BETA@

        @GVAL@
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < uint(S); ++t) {
        @REC@
__STATES__
    }
    for (int i = 0; i < values_per_lane; ++i) {
      state_out[state_offset + i] = static_cast<float>(state[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < uint(S)) {
        const uint t = sg;
        uint base = (t * uint(HV) + hv) * uint(DV) + lane * 4;
        uint z_base = t * P + z_off + hv * uint(DV) + lane * 4;
        @NG@
    }
"""

_DECODE_PREWORK = """
    uint lane = thread_position_in_threadgroup.x;
    uint logical_head = threadgroup_position_in_grid.z;
    constexpr uint q_heads = uint(HK);
    constexpr uint k_head_base = uint(HK);
    constexpr uint v_head_base = 2 * uint(HK);
    bool is_q = logical_head < q_heads;
    bool is_k = logical_head >= k_head_base && logical_head < v_head_base;
    uint head = is_q ? logical_head
               : (is_k ? logical_head - k_head_base
                       : logical_head - v_head_base);
    uint channel_base = is_q ? head * uint(DK)
                       : (is_k ? uint(HK) * uint(DK) + head * uint(DK)
                               : 2 * uint(HK) * uint(DK) + head * uint(DV));

    T activated[4];
    T l2acc = T(0);
    for (uint i = 0; i < 4; ++i) {
        uint channel = channel_base + lane * 4 + i;
        float acc = 0.0f;
        for (uint tap = 0; tap < 3; ++tap) {
            acc += float(conv_state[tap * uint(C) + channel])
                 * float(conv_w[channel * 4 + tap]);
        }
        acc += float(qkv[channel]) * float(conv_w[channel * 4 + 3]);
        @ACT@

        // T=1: [old0, old1, old2, qkv] -> [old1, old2, qkv].  Each
        // channel is owned by exactly one thread, so no synchronization is
        // needed between these three stores.
        conv_out[channel] = conv_state[uint(C) + channel];
        conv_out[uint(C) + channel] = conv_state[2 * uint(C) + channel];
        conv_out[2 * uint(C) + channel] = qkv[channel];
    }

    if (is_q || is_k) {
        // Stock Qwen4 L2 chain, rounding for rounding as the verify kernel's
        // L2 arm: x * rsqrt(sum(square(x), -1) + 1e-6), dk^-0.5 on q only.
        float tv = float(l2acc);
        tv += simd_shuffle_xor(tv, short(16));
        tv += simd_shuffle_xor(tv, short(8));
        tv += simd_shuffle_xor(tv, short(4));
        tv += simd_shuffle_xor(tv, short(2));
        tv += simd_shuffle_xor(tv, short(1));
        const T eps = T(float(T(tv)) + float(T(1e-6f)));
        const T inv = T(metal::precise::rsqrt(float(eps)));
        uint out_base = head * uint(DK) + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            const T l2 = T(float(activated[i]) * float(inv));
            if (is_q) {
                q_out[out_base + i] = T(float(l2) * float(q_scale));
            } else {
                k_out[out_base + i] = l2;
            }
        }
    } else {
        uint out_base = head * uint(DV) + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            v_out[out_base + i] = activated[i];
        }
        if (lane == 0) {
            const T bv = b_in[head];
            @BETA@

            // compute_g casts A_log to FP32 but keeps softplus(a+dt_bias)
            // in BF16 before the FP32 multiply and outer exp.
            @GVAL@
        }
    }
"""

_FRAGMENTS = {
    "ACT": _ACT,
    "L2STORE": _L2_STORE,
    "BETA": _BETA,
    "GVAL": _G_GATE,
    "REC": _RECURRENCE,
    "NG": _NORM_GATE,
}
_SLOT = re.compile(r"( *)@([A-Z0-9_]+)@")


def render(template: str, **slots: dict | str) -> str:
    """``template`` with each ``@NAME@`` line replaced by that fragment, indented as the slot is, after the fragment's own
    ``@PARAM@`` slots are filled from ``slots[NAME]`` (a string slot is the text itself)."""
    out = []
    for line in template.split("\n"):
        m = _SLOT.fullmatch(line)
        if m is None:
            out.append(line)
            continue
        slot = slots.get(m.group(2), {})
        if isinstance(slot, str):  # the caller's own text for this slot
            text = slot
        else:
            text = _FRAGMENTS[m.group(2)]
            for key, value in slot.items():
                text = text.replace(f"@{key}@", value)
        out.extend((m.group(1) + part) if part else "" for part in text.split("\n"))
    return "\n".join(out)


def decode_step_source() -> str:
    """The B1/T1 decode step: one threadgroup per value head, step index 0, rows at offset 0."""
    return render(
        _DECODE_STEP,
        L2STORE={"T": "", "TV": ""},
        BETA={"BETA": "tg_beta[0]"},
        GVAL={"A": "a_in[head]", "G": "tg_g[0]"},
        REC={"S": "0", "TQ": "", "TV": ""},
        NG={"XS": "ty[lane * 4 + i]", "ZV": "z[base + i]"},
    )


def verify_step_source() -> str:
    """The S-row verify step (``__STATES__`` is the per-step state history write, filled by the caller): step ``t`` of S."""
    return render(
        _VERIFY_STEP,
        L2STORE={"T": "t * DK + ", "TV": "t * DV + "},
        BETA={"BETA": "tg_beta[t]"},
        GVAL={"A": "proj[t * P + a_off + head]", "G": "tg_g[t]"},
        REC={"S": "t", "TQ": "t * DK + ", "TV": "t * DV + "},
        NG={"XS": "ty[t * DV + lane * 4 + i]", "ZV": "proj[z_base + i]"},
    )


def decode_prework_source() -> str:
    """The decode prework: q/k/v activation, and beta / g from one lane."""
    return render(
        _DECODE_PREWORK,
        BETA={"BETA": "beta_out[head]"},
        GVAL={"A": "a_in[head]", "G": "g_out[head]"},
    )


_PREWORK = """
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
        @SILU@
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
            @RMS_INV@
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

_PREWORK_SILU_FIXED = """\
const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
const T act = conv * T((conv < T(0)) ? sy : 1 - sy);"""
_PREWORK_SILU_SLOT = """\
T sy = T(1) / (T(1) + metal::exp(metal::abs(conv)));
const T act = conv * ((conv < T(0)) ? sy : T(1) - sy);"""
_PREWORK_RMS_FIXED = """\
// normalize_qk: the l2norm eps 1e-6 lands on sum(x^2), so the
// RMS form uses 1e-6 / DK.
float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f / float(DK));"""
_PREWORK_RMS_SLOT = """\
float inv = metal::precise::rsqrt(sumsq / float(DK) + __QK_RMS_EPS__);"""


def prework_source(fixed_eps: bool) -> str:
    """The fused prework (conv + SiLU + q/k/v split + q/k norm). ``fixed_eps`` False: the stock SiLU and the q/k RMS epsilon left
    as ``__QK_RMS_EPS__`` for ``gdn_qk_eps.render`` (the oMLX tree). True: the precise-exp SiLU and the fixed 1e-6 / DK epsilon
    (the Flash-Next tree)."""

    def pick(slot, fixed):
        return fixed if fixed_eps else slot

    return render(
        _PREWORK,
        SILU=pick(_PREWORK_SILU_SLOT, _PREWORK_SILU_FIXED),
        RMS_INV=pick(_PREWORK_RMS_SLOT, _PREWORK_RMS_FIXED),
    )


def launch_prework(
    kernel, qkv, conv_state, conv_w, q_scale, k_scale, hk, hv, dk, dv, l2=False
):
    """One dispatch of a ``prework_source`` kernel. qkv [B,S,C], conv_state [B,3,C], conv_w [C,4,1].

    l2=True selects the L2 q/k normalization (q_scale carries the dk^-0.5 query scale); otherwise the RMS scaling.
    Returns q, k [B,S,HK,DK], v [B,S,HV,DV] and the next conv state [B,3,C].
    """
    batch_size, s_len, c_dim = qkv.shape
    return kernel(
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
            ("L2", 1 if l2 else 0),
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
