# SPDX-License-Identifier: Apache-2.0
# Upstream (derived): jundot/omlx (Apache-2.0), omlx/patches/qwen35_moe_routed_decode.py, qwen35_moe_router.py, moe_verify_gather.py and mlx_vlm_qwen4_exp_compat qwen4_exp hc_fused.py, hc_projection.py @ per-file commits (vendor.json)
"""Qwen4 plain-decode kernels: the oMLX decode stack (HC v2 two-launch decode and the
routed one-token MoE decode), derived from jundot/omlx (Apache-2.0).

Derived from jundot/omlx (https://github.com/jundot/omlx, Apache-2.0). Upstream files
(path @ last commit touching the file in reference/omlx, clone HEAD 8b153658):

- omlx/patches/qwen35_moe_routed_decode.py @ 8b153658 (routed decode, gate+up/down launches)
- omlx/patches/qwen35_moe_router.py @ 09d7e2d9 (router gemv, top-k header, eligibility)
- omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/hc_fused.py @ 8b153658
  (v2 decode: norm+down and up+mix launches, decode_hc_eligible; dense bf16 v2 path)
- omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/hc_projection.py @ e3d241c7
  (_HEADER, the HC projection Metal header)
- omlx/patches/moe_verify_gather.py @ 07437222 (_BITS, _GROUP_SIZES, _HEADER, qmv_fast_layout)

Previous base: 1c94c39d (the blocks were first extracted there; 8b153658 is the reviewed base now).
Per-block change table: see the commit message of the sync commit.

Local changes (see vendor.json): verbatim Metal sources and wrappers for the HC v2 path and
the one-token routed decode; the NAX prefill, the prefill HC, the multi-row routed verify
window, the non-v2 three-launch HC kernels and every environment read are not copied. Wrapper
functions decode_hc / decode_moe / enabled are Yunshu's. The gate+up launches bind the split gate_proj
and up_proj tensors directly (second weight/scales/biases triple, same row offset), so there is no
restack and no second copy of the expert weights. Gate: _BITS stays (4, 5, 6, 8) (upstream moe_verify_gather widened it to 2/3 bit;
the qmv header now carries those branches, dead for our gate). Affine only: upstream's
mxfp8 / dense expert and shared-expert formats (routed _MXFP8_ROWS, _DENSE_ROWS, _mxfp8_ok,
_dense_linear_ok) are not copied. The dense bf16 HC v2 path (_dense_decode_v2,
_kernel_dense_down/_kernel_dense_up_mix, dense_compatible) is copied but unused unless the HC
projections are dense; dense_forward is not copied. YUNSHU_QWEN4_OMLX_DECODE (default on, opt-out):
one packed row only.
"""

from __future__ import annotations

import logging
from functools import cache
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from yunshu_engine import engagement, fallbacks, settings
from yunshu_engine.arch.qwen4.kernels.omlx_counters import COUNTERS
from yunshu_engine.kernels.omlx.module_cache import cached_per_module

logger = logging.getLogger(__name__)

_DISABLED = (
    False  # set when a routed-decode launch fails; the caller then takes its own path
)


# ---- constants -------------------------------------------------------------

_DECODE_V2 = (
    True  # hc_fused.py: the two-launch decode is on (gated by decode_hc_eligible)
)
_V2_MAX_ROWS = 16


# Packed rows one forward may hand the oMLX HC and routed-MoE kernels (decode rows or verify-window positions); more
# keep the engine's own kernels. The window MoE kernels take 8 rows, wider packs run in chunks of 8.
HC_MAX_ROWS = _V2_MAX_ROWS
MOE_WINDOW_MAX_ROWS = 8


def hc_rows_eligible(total: int) -> bool:
    """True when ``total`` packed rows (decode or verify window) may take the two-launch HC."""
    return 1 <= total <= HC_MAX_ROWS


_V2_UP_THREADS = 320
_TG_MEMORY_BYTES = 32768
_HC_SUPPORTED_BITS = (4, 5, 6, 8)
_HC_GROUP_SIZES = (32, 64)
_KERNELS: dict[str, object] = {}
_VALIDATED: set[tuple] = set()
_FAILURE_LOGGED = False
_ENABLED: bool | None = None
_LAST_BLOCKER = (
    ""  # the precondition the last _build_plan refusal failed (decline detail)
)


_BLOCKERS: dict[
    int, str
] = {}  # id(block) -> why its plan was refused (strings only: no reference to the block)


def _no(reason: str) -> _Plan | None:
    global _LAST_BLOCKER
    _LAST_BLOCKER = reason
    return None


def blocker_of(block) -> str:
    """Why ``block``'s plan was refused. ``_LAST_BLOCKER`` alone is whatever the last ``_build_plan`` of ANY block set, so after the
    plans are cached it named another block's reason (Flash-Next logged 'top_k or no switch_mlp' for blocks that were refused on 2-bit)."""
    return _BLOCKERS.get(id(block)) or _LAST_BLOCKER


# ---- HC projection header (hc_projection._HEADER) --------------------------

_HC_HEADER = r"""
using namespace metal;

template <int bits>
inline constexpr short hc_pack_factor() {
    return bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
}

template <int bits>
inline constexpr short hc_bytes_per_pack() {
    constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
    return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
}

template <typename T, int N, int bits>
inline float hc_load_vector(const device T* x, thread float* xt) {
    float sum = 0.0f;
    if (bits == 4) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 16.0f;
            xt[i + 2] = x[i + 2] / 256.0f;
            xt[i + 3] = x[i + 3] / 4096.0f;
        }
    } else if (bits == 5) {
        for (int i = 0; i < N; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3])
                + float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 32.0f;
            xt[i + 2] = x[i + 2] / 4.0f;
            xt[i + 3] = x[i + 3] / 128.0f;
            xt[i + 4] = x[i + 4] / 16.0f;
            xt[i + 5] = x[i + 5] / 2.0f;
            xt[i + 6] = x[i + 6] / 64.0f;
            xt[i + 7] = x[i + 7] / 8.0f;
        }
    } else if (bits == 6) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 64.0f;
            xt[i + 2] = x[i + 2] / 16.0f;
            xt[i + 3] = x[i + 3] / 4.0f;
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) {
            sum += x[i];
            xt[i] = x[i];
        }
    }
    return sum;
}

template <int N, int bits>
inline float hc_qdot(
    const device uint8_t* w,
    const thread float* xt,
    float scale,
    float bias,
    float sum) {
    float accum = 0.0f;
    if (bits == 4) {
        const device uint16_t* ws = (const device uint16_t*)w;
        for (int i = 0; i < N / 4; ++i) {
            accum +=
                (xt[4 * i] * (ws[i] & 0x000f)
                 + xt[4 * i + 1] * (ws[i] & 0x00f0)
                 + xt[4 * i + 2] * (ws[i] & 0x0f00)
                 + xt[4 * i + 3] * (ws[i] & 0xf000));
        }
    } else if (bits == 5) {
        for (int i = 0; i < N / 8; ++i) {
            xt += 8 * i;
            w += 5 * i;
            accum += (w[0] & 0x1f) * xt[0];
            accum += (w[0] & 0xe0) * xt[1];
            accum += (w[1] & 0x3) * (xt[1] * 256.0f);
            accum += (w[1] & 0x7c) * xt[2];
            accum += (w[1] & 0x80) * xt[3];
            accum += (w[2] & 0xf) * (xt[3] * 256.0f);
            accum += (w[2] & 0xf0) * xt[4];
            accum += (w[3] & 0x1) * (xt[4] * 256.0f);
            accum += (w[3] & 0x3e) * xt[5];
            accum += (w[3] & 0xc0) * xt[6];
            accum += (w[4] & 0x7) * (xt[6] * 256.0f);
            accum += (w[4] & 0xf8) * xt[7];
        }
    } else if (bits == 6) {
        for (int i = 0; i < N / 4; ++i) {
            xt += 4 * i;
            w += 3 * i;
            accum += (w[0] & 0x3f) * xt[0];
            accum += (w[0] & 0xc0) * xt[1];
            accum += (w[1] & 0x0f) * (xt[1] * 256.0f);
            accum += (w[1] & 0xf0) * xt[2];
            accum += (w[2] & 0x03) * (xt[2] * 256.0f);
            accum += (w[2] & 0xfc) * xt[3];
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
    }
    return scale * accum + sum * bias;
}

"""


# ---- HC v2 decode (hc_fused) -----------------------------------------------


def _hc_blocker(projection, dtype) -> str:
    """'' when the projection's arrays are the hc_fused.py layout (affine, no bias, 4/5/6/8 bit, group 32/64,
    scales and biases in the activation dtype); else the first failed check. Duck-typed on the arrays: the
    kernels read only those, so a wrapper class over the same arrays passes (hc_fused checks the class)."""
    name = type(projection).__name__
    weight = projection.get("weight") if hasattr(projection, "get") else None
    scales = projection.get("scales") if hasattr(projection, "get") else None
    biases = projection.get("biases") if hasattr(projection, "get") else None
    bits = getattr(projection, "bits", None)
    group = getattr(projection, "group_size", None)
    mode = getattr(projection, "mode", "affine")
    if not isinstance(weight, mx.array):
        return f"{name}: no weight array"
    if mode != "affine":
        return f"{name}: mode {mode}"
    if bits not in _HC_SUPPORTED_BITS:
        return f"{name}: bits {bits} not in {_HC_SUPPORTED_BITS}"
    if group not in _HC_GROUP_SIZES:
        return f"{name}: group {group} not in {_HC_GROUP_SIZES}"
    if "bias" in projection:
        return f"{name}: has a bias term"
    if not (isinstance(scales, mx.array) and isinstance(biases, mx.array)):
        return f"{name}: scales/biases arrays absent (biases={'biases' in projection})"
    if weight.dtype != mx.uint32:
        return f"{name}: weight dtype {weight.dtype}"
    if scales.dtype != dtype or biases.dtype != dtype:
        return f"{name}: scales {scales.dtype} / biases {biases.dtype} vs activation {dtype}"
    return ""


def _hc_quantized_ok(projection, dtype) -> bool:
    return _hc_blocker(projection, dtype) == ""


_DTYPES = (mx.bfloat16, mx.float16)


# hc_load_vector for a threadgroup-staged vector; same arithmetic as the device form.
_TG_HEADER = r"""
template <typename T, int N, int bits>
inline float hc_load_vector_tg(const threadgroup T* x, thread float* xt) {
    float sum = 0.0f;
    if (bits == 4) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 16.0f;
            xt[i + 2] = x[i + 2] / 256.0f;
            xt[i + 3] = x[i + 3] / 4096.0f;
        }
    } else if (bits == 5) {
        for (int i = 0; i < N; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3])
                + float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 32.0f;
            xt[i + 2] = x[i + 2] / 4.0f;
            xt[i + 3] = x[i + 3] / 128.0f;
            xt[i + 4] = x[i + 4] / 16.0f;
            xt[i + 5] = x[i + 5] / 2.0f;
            xt[i + 6] = x[i + 6] / 64.0f;
            xt[i + 7] = x[i + 7] / 8.0f;
        }
    } else if (bits == 6) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 64.0f;
            xt[i + 2] = x[i + 2] / 16.0f;
            xt[i + 3] = x[i + 3] / 4.0f;
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) {
            sum += x[i];
            xt[i] = x[i];
        }
    }
    return sum;
}
"""


_HC_V2_HEADER = _HC_HEADER + _TG_HEADER


# Two-launch decode, bit-identical to _N_SOURCE/_WND_SOURCE -> _D_SOURCE -> _U_SOURCE.
# A dependent launch costs ~2 us of GPU time on its own, and the three-launch
# kernels ran on 4, 41 and 40 threadgroups of an 80-core GPU. With four streams
# the down projection's K slice ks is stream ks, so the stream norm folds into
# the down launch: one 256-thread threadgroup per (row group g, slice ks)
# normalizes only its own stream. Device stores come last in both kernels: a
# device load after a store the compiler cannot prove disjoint waits for it.
#
# _NDN_SOURCE: threadgroup (g, ks) normalizes stream ks (and applies the pending
# write) exactly like the norm kernels (element k = t + i * 256, simd_sum, then
# the eight partials in order) into threadgroup memory. Simdgroup sg then runs the
# _D_SOURCE lanes, block order and simd_sum of down rows g * 8 * RPS + sg * RPS + r
# over slice ks (RPS only sets how many rows share one pass over x); the extra row
# group g = R / (8 * RPS) runs the inject rows. Each simd_sum goes to
# parts[row][ks][out], and threadgroup (g, ks) stores strip i = g of stream ks.
_NDN_SOURCE_TEMPLATE = r"""
    const uint gy = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint s = gy & 3;
    const uint g = gy >> 2;
    constexpr int PER = (H + 255) / 256;
    constexpr int KS = 4;
    constexpr int SLICE = K / KS;
    constexpr int GROUPS = K / GS_D;
    constexpr int GROUPS_I = K / GS_I;
    constexpr int PR = R + HC;
    constexpr int ROWS_TG = 8 * RPS;
    constexpr int NDG = R / ROWS_TG;
    static_assert(HC == 4 && K == 4 * H && R % ROWS_TG == 0, "down K slice ks is stream ks");
    static_assert(PER <= NDG + INJ, "one stored strip per threadgroup");
    threadgroup T xs[H];
    threadgroup float npart[8];
    float v[PER];
    T y_mine = T(0.0f);
    T n_mine = T(0.0f);
    const size_t base = (size_t)row * K + (size_t)s * H;
    // The norm weights do not depend on the sum of squares: load them with x.
    const device T* wp = w + (size_t)s * H;
    float wv[PER];
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        wv[i] = (k < H) ? float(wp[k]) : 0.0f;
    }
    const float e = eps[0];
    float ss = 0.0f;
    // LOAD
    ss = simd_sum(ss);
    if (lane == 0) npart[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += npart[i];
    const float inv = metal::rsqrt(tot / float(H) + e);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        if (k < H) {
            const T y = T(v[i] * inv * (1.0f + wv[i]));
            xs[k] = y;
            if (i == int(g)) n_mine = y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool down_tg = g < NDG;
    const int ks = int(s);
    device float* pp = parts + ((size_t)row * KS + ks) * PR;
    if (down_tg) {
        constexpr int PF = hc_pack_factor<BITS_D>();
        constexpr int BP = hc_bytes_per_pack<BITS_D>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_D / VPT;
        const int out_row = int(g) * ROWS_TG + int(sg) * RPS;
        const device uint8_t* wq = (const device uint8_t*)down_w
            + out_row * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * PPT * BP;
        const device T* sp = down_s + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const device T* bp = down_b + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result[RPS] = {0.0f};
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < RPS; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wq + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_D;
            bp += BLOCK / GS_D;
            xp += BLOCK;
        }
        // Load only lanes inside the tail; all lanes must join simd_sum.
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < RPS; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wq + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
        }
        for (int r = 0; r < RPS; ++r) {
            float v = simd_sum(result[r]);
            if (lane == 0) pp[out_row + r] = v;
        }
    } else if (INJ != 0 && int(sg) < HC) {
        constexpr int PF = hc_pack_factor<BITS_I>();
        constexpr int BP = hc_bytes_per_pack<BITS_I>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int VPT = PF;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_I / VPT;
        const int r = int(sg);
        const device uint8_t* wq = (const device uint8_t*)inject_w
            + r * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * BP;
        const device T* sp = inject_s + r * GROUPS_I + ks * (SLICE / GS_I)
            + int(lane) / SCALE_STEP;
        const device T* bp = inject_b + r * GROUPS_I + ks * (SLICE / GS_I)
            + int(lane) / SCALE_STEP;
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result = 0.0f;
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
            result += hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_I;
            bp += BLOCK / GS_I;
            xp += BLOCK;
        }
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
            result += hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
        }
        float v = simd_sum(result);
        if (lane == 0) pp[R + r] = v;
    }
    if (int(g) < PER && int(t) + int(g) * 256 < H) {
        const size_t at = base + int(t) + int(g) * 256;
        xn[at] = n_mine;
        // WRITE
    }
"""


_NDN_LOAD = r"""
    const device T* xp = x + base;
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = (k < H) ? float(xp[k]) : 0.0f;
        ss += v[i] * v[i];
    }
"""


_NDN_WRITE_LOAD = r"""
    const device T* bq = branch + (size_t)row * H;
    const float g_s = float(gate[(size_t)row * HC + s]);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = 0.0f;
        if (k < H) {
            const T y = T(float(x[base + k]) + float(T(float(bq[k]) * g_s)));
            if (i == int(g)) y_mine = y;
            v[i] = float(y);
        }
        ss += v[i] * v[i];
    }
"""


def _ndn_source(load: str, write: bool) -> str:
    return _NDN_SOURCE_TEMPLATE.replace("    // LOAD\n", load).replace(
        "        // WRITE\n", "        y_out[at] = y_mine;\n" if write else ""
    )


_NDN_SOURCE = _ndn_source(_NDN_LOAD, write=False)


_NDNW_SOURCE = _ndn_source(_NDN_WRITE_LOAD, write=True)


# _U2_SOURCE: threadgroup y owns up rows j = s * HB + hh (n = s * H + y * HB + hh).
# Every threadgroup combines the slice sums as _D_SOURCE does (part[0] + part[1]
# + part[2] + part[3], then / HC and the BF16-rounded silu; 2 * sigmoid for the
# inject rows in threadgroup 0) into threadgroup memory. Thread t then owns chunk
# c = t % NC of rows j = t / NC, t / NC + TGS / NC, ... and stages each hc_qdot;
# one thread per output adds its NC chunks in chunk order from 0.0f, and the
# sigmoid gate / shuffle-down stream mix is _U_SOURCE's.
_U2_SOURCE = r"""
    constexpr int PF = hc_pack_factor<BITS_U>();
    constexpr int BP = hc_bytes_per_pack<BITS_U>();
    constexpr int ROW_BYTES = R * BP / PF;
    constexpr int GROUPS_R = R / GS_U;
    constexpr int CH = 2 * PF;
    constexpr int CPG = GS_U / CH;
    constexpr int NC = R / CH;
    constexpr int NCP = NC + 1;
    constexpr int HB = NO / HC;
    constexpr int JS = TGS / NC;
    constexpr int KS = 4;
    constexpr int PR = R + HC;
    static_assert(HC == 4 && NO % 32 == 0 && TGS % NC == 0 && JS > 0,
                  "up tiles: four streams, whole simdgroups, whole chunk rows");
    threadgroup T acts[R];
    threadgroup float q[NO * NCP];
    const uint t = thread_index_in_threadgroup;
    const int r = threadgroup_position_in_grid.z;
    const int h0 = int(threadgroup_position_in_grid.y) * HB;
    const int s = int(t & 3);
    const int h = h0 + int(t >> 2);
    const int n = s * H + h;
    // Epilogue threads fetch their normed element before the weights.
    const float xnv = int(t) < NO ? float(xn[(size_t)r * K + n]) : 0.0f;
    const device float* pp = parts + (size_t)r * KS * PR;
    for (int i = int(t); i < R; i += TGS) {
        float v = pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i];
        v = v / float(HC);
        acts[i] = T(v / (1.0f + metal::exp(-v)));
    }
    const bool inj_thread = INJ != 0 && threadgroup_position_in_grid.y == 0 && int(t) < HC;
    T injv = T(0.0f);
    if (inj_thread) {
        const int i = R + int(t);
        float v = pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i];
        v = v / float(HC);
        injv = T(2.0f / (1.0f + metal::exp(-v)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int c = int(t) % NC;
        const int gq = c / CPG;
        const int e = c * CH;
        float xv[CH];
        float sum = hc_load_vector_tg<T, CH, BITS_U>(acts + e, xv);
        for (int j = int(t) / NC; j < NO; j += JS) {
            const int nj = (j / HB) * H + h0 + j % HB;
            const device uint8_t* w = (const device uint8_t*)up_w + (size_t)nj * ROW_BYTES;
            const float sc = float(up_s[(size_t)nj * GROUPS_R + gq]);
            const float bi = float(up_b[(size_t)nj * GROUPS_R + gq]);
            q[j * NCP + c] = hc_qdot<CH, BITS_U>(w + e * BP / PF, xv, sc, bi, sum);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(t) >= NO) return;
    const threadgroup float* qp = q + (s * HB + int(t >> 2)) * NCP;
    float acc = 0.0f;
    for (int c = 0; c < NC; ++c) {
        acc += qp[c];
    }
    float gate = 1.0f / (1.0f + metal::exp(-acc));
    float v = gate * xnv;
    v += simd_shuffle_down(v, 1);
    v += simd_shuffle_down(v, 2);
    if (s == 0) mixed[(size_t)r * H + h] = T(v / float(HC));
    if (inj_thread) inj[(size_t)r * HC + int(t)] = injv;
"""


def _hc_kernel(
    name: str,
    input_names: list[str],
    output_names: list[str],
    source: str,
    header: str = "",
):
    kernel = _KERNELS.get(name)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=name,
            input_names=input_names,
            output_names=output_names,
            header=header,
            source=source,
            ensure_row_contiguous=True,
        )
        _KERNELS[name] = kernel
    return kernel


_EPS_ARRAYS: dict[float, mx.array] = {}


def _eps_array(module) -> mx.array:
    value = float(module.hc_norm.eps)
    eps = _EPS_ARRAYS.get(value)
    if eps is None:
        eps = mx.array([value], dtype=mx.float32)
        mx.eval(eps)
        _EPS_ARRAYS[value] = eps
    return eps


def _rows_of(hyper_input) -> int | None:
    if not (
        isinstance(hyper_input, mx.array)
        and hyper_input.ndim == 3
        and hyper_input.dtype in _DTYPES
    ):
        return None
    return hyper_input.shape[0] * hyper_input.shape[1]


def _write_operands(hyper_input, write, hidden, hc):
    """Flattened (branch, gate) for the write-norm kernels, or None if they cannot take it.

    Mixed dtypes would promote the eager write, so only same-dtype operands qualify.
    """
    branch, gate = write
    lead = hyper_input.shape[:-1]
    dtype = hyper_input.dtype
    if not (
        isinstance(branch, mx.array)
        and isinstance(gate, mx.array)
        and branch.shape == (*lead, hidden)
        and gate.shape == (*lead, hc)
        and branch.dtype == dtype
        and gate.dtype == dtype
    ):
        return None
    rows = _rows_of(hyper_input)
    return branch.reshape(rows, hidden), gate.reshape(rows, hc)


def _pack_factor(bits: int) -> int:
    return 8 if bits == 5 else (4 if bits == 6 else 32 // bits)


@cache
def _gpu_class() -> str:
    try:
        from yunshu_engine.kernels import gpu_probe

        return str(gpu_probe.caps().suffix)
    except Exception:
        return ""


def _up_chunks(bits: int, lowrank: int) -> int:
    return lowrank // (2 * _pack_factor(bits))


def _down_rps(rows: int) -> int:
    if _gpu_class() == "s":
        return 1 if rows == 1 else (2 if rows < 4 else 4)
    return 1 if rows <= 2 else 2


def _up_outputs(rows: int) -> int:
    return 128 if rows > 1 and _gpu_class() == "s" else 32


def _down_row_groups(lowrank: int, inject: bool, rps: int) -> int:
    return lowrank // (8 * rps) + int(inject)


def decode_hc_eligible(
    rows: int, hc: int, hidden: int, lowrank: int, up_bits: int, inject: bool
) -> bool:
    """Whether the two-launch decode kernels apply: four streams, one stored
    256-element strip per norm/down threadgroup, and each kernel's threadgroup
    arrays within threadgroup memory."""
    rps = _down_rps(rows)
    chunks = _up_chunks(up_bits, lowrank)
    return (
        _DECODE_V2
        and rows <= _V2_MAX_ROWS
        and hc == 4
        and lowrank % (8 * rps) == 0
        and -(-hidden // 256) <= _down_row_groups(lowrank, inject, rps)
        and hidden * 2 + 32 <= _TG_MEMORY_BYTES
        and lowrank * 2 + _up_outputs(rows) * (chunks + 1) * 4 <= _TG_MEMORY_BYTES
        and chunks <= _V2_UP_THREADS
    )


def _kernel_norm_down(
    module, flat, operands, rows, hc, hidden, lowrank, dtype, down, inject
):
    """(written or None, normed, parts): the stream norm (with the pending write)
    and the per-slice down/inject simd sums, parts[row][slice][R + HC], in one launch."""
    width = hc * hidden
    tensors = inject if inject is not None else down
    inputs = [
        module["hc_norm"]["weight"],
        _eps_array(module),
        down["weight"],
        down["scales"],
        down["biases"],
        tensors["weight"],
        tensors["scales"],
        tensors["biases"],
    ]
    names = [
        "w",
        "eps",
        "down_w",
        "down_s",
        "down_b",
        "inject_w",
        "inject_s",
        "inject_b",
    ]
    rps = _down_rps(rows)
    launch = dict(
        template=[
            ("T", dtype),
            ("BITS_D", down.bits),
            ("BITS_I", tensors.bits),
            ("GS_D", down.group_size),
            ("GS_I", tensors.group_size),
            ("K", width),
            ("H", hidden),
            ("R", lowrank),
            ("HC", hc),
            ("INJ", 1 if inject is not None else 0),
            ("RPS", rps),
        ],
        grid=(256, hc * _down_row_groups(lowrank, inject is not None, rps), rows),
        threadgroup=(256, 1, 1),
    )
    shapes = [(rows, width), (rows, hc, lowrank + hc)]
    types = [dtype, mx.float32]
    if operands is None:
        normed, parts = _hc_kernel(
            "omlx_qwen4_hc_decode_norm_down",
            ["x", *names],
            ["xn", "parts"],
            _NDN_SOURCE,
            header=_HC_V2_HEADER,
        )(inputs=[flat, *inputs], output_shapes=shapes, output_dtypes=types, **launch)
        return None, normed, parts
    written, normed, parts = _hc_kernel(
        "omlx_qwen4_hc_decode_write_norm_down",
        ["x", "branch", "gate", *names],
        ["y_out", "xn", "parts"],
        _NDNW_SOURCE,
        header=_HC_V2_HEADER,
    )(
        inputs=[flat, *operands, *inputs],
        output_shapes=[(rows, width), *shapes],
        output_dtypes=[dtype, *types],
        **launch,
    )
    return written, normed, parts


def _kernel_up_mix(normed, parts, rows, hc, hidden, lowrank, dtype, up, inject: bool):
    """(mixed, inj): slice-sum combine and activations, then the up projection and stream mix."""
    chunks = _up_chunks(up.bits, lowrank)
    threads = chunks * (_V2_UP_THREADS // chunks)
    outputs = _up_outputs(rows)
    return _hc_kernel(
        "omlx_qwen4_hc_decode_up",
        ["xn", "parts", "up_w", "up_s", "up_b"],
        ["mixed", "inj"],
        _U2_SOURCE,
        header=_HC_V2_HEADER,
    )(
        inputs=[normed, parts, up["weight"], up["scales"], up["biases"]],
        template=[
            ("T", dtype),
            ("BITS_U", up.bits),
            ("GS_U", up.group_size),
            ("K", hc * hidden),
            ("R", lowrank),
            ("HC", hc),
            ("H", hidden),
            ("INJ", int(inject)),
            ("NO", outputs),
            ("TGS", threads),
        ],
        grid=(threads, hc * hidden // outputs, rows),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, hidden), (rows, hc)],
        output_dtypes=[dtype, dtype],
    )


_DENSE_V2_MAX_ROWS = 16  # hc_fused.py MAX_ROWS at oMLX 8b153658

# ---- dense (unquantized bf16) HC decode: UNUSED unless the HC projections are dense
# nn.Linear. Copied from oMLX 8b153658 hc_fused.py. Qwen4 oQ4e HC modules are 8-bit
# quantized and take the quantized v2 path above. dense_forward (prefill, write path)
# is not copied.

_DENSE_UP_HPS = 2

_DENSE_DOWN_RPS = 4

_DENSE_V2_HEADER = r"""
inline half omlx_hc_sigmoid(half x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}

inline bfloat omlx_hc_sigmoid(bfloat x) {
    const float g = float(x);
    const bfloat e = bfloat(1.0f + float(bfloat(metal::precise::exp(metal::abs(g)))));
    const bfloat sy = bfloat(metal::precise::divide(1.0f, float(e)));
    return g < 0.0f ? sy : bfloat(1.0f - float(sy));
}
"""

_DENSE_DOWN_SOURCE = r"""
    const int row = int(threadgroup_position_in_grid.y);
    const int g = int(threadgroup_position_in_grid.z);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int NDG = R / RPS;
    constexpr int MAXR = RPS > HC ? RPS : HC;
    static_assert(K % 1024 == 0 && R % RPS == 0 && MAXR <= 32, "dense HC down geometry");
    threadgroup float tgp_res[8 * MAXR];
    const bool is_down = g < NDG;
    if (!is_down && INJ == 0) return;
    const int out_row = g * RPS;
    const device T* xrow = xn + (size_t)row * K;
    const device T* wbase = is_down ? (down_w + (size_t)out_row * K) : inject_w;
    const int nrows = is_down ? RPS : HC;
    float res[MAXR];
    for (int r = 0; r < MAXR; ++r) res[r] = 0.0f;
    for (int i = 0; i < K / 1024; ++i) {
        const int bn = i * 1024 + (int(sg) * 32 + int(lane)) * 4;
        float vc[4];
        for (int tn = 0; tn < 4; ++tn) vc[tn] = static_cast<float>(xrow[bn + tn]);
        for (int r = 0; r < nrows; ++r) {
            const device T* wl = wbase + (size_t)r * K + bn;
            T inter[4];
            for (int tn = 0; tn < 4; ++tn) inter[tn] = wl[tn];
            for (int tn = 0; tn < 4; ++tn) res[r] += inter[tn] * vc[tn];
        }
    }
    for (int r = 0; r < nrows; ++r) {
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
            res[r] += simd_shuffle_down(res[r], sn);
        }
    }
    if (lane == 0) {
        for (int r = 0; r < nrows; ++r) tgp_res[sg * MAXR + r] = res[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && int(lane) < nrows) {
        const int r = int(lane);
        float total = tgp_res[r];
        for (int sgn = 1; sgn < 8; ++sgn) total += tgp_res[sgn * MAXR + r];
        const T d = static_cast<T>(total);
        const T q = static_cast<T>(float(d) / float(HC));
        if (is_down) {
            act[(size_t)row * R + out_row + r] = q * omlx_hc_sigmoid(q);
        } else {
            inj[(size_t)row * HC + r] = static_cast<T>(2.0f * float(omlx_hc_sigmoid(q)));
        }
    }
"""

_DENSE_U2_SOURCE = r"""
    constexpr int NSG = 4;
    const int row = int(threadgroup_position_in_grid.y);
    const int hb = int(threadgroup_position_in_grid.z);
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup T acts[R];
    const device T* act_row = act + (size_t)row * R;
    for (int i = int(t); i < R; i += NSG * 32) {
        acts[i] = act_row[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int h0 = (hb * NSG + int(sg)) * HPS;
    float acc[HPS][HC];
    for (int j = 0; j < HPS; ++j) {
        for (int s = 0; s < HC; ++s) acc[j][s] = 0.0f;
    }
    for (int i = 0; i < R / 128; ++i) {
        const int bn = i * 128 + int(lane) * 4;
        float vc[4];
        for (int tn = 0; tn < 4; ++tn) vc[tn] = static_cast<float>(acts[bn + tn]);
        for (int j = 0; j < HPS; ++j) {
            const int h = h0 + j;
            for (int s = 0; s < HC; ++s) {
                const device T* wl = up_w + ((size_t)s * H + h) * R + bn;
                T inter[4];
                for (int tn = 0; tn < 4; ++tn) inter[tn] = wl[tn];
                for (int tn = 0; tn < 4; ++tn) acc[j][s] += inter[tn] * vc[tn];
            }
        }
    }
    if (R % 128 != 0) {
        const int bn = (R / 128) * 128 + int(lane) * 4;
        if (bn < R) {
            float vc[4];
            for (int tn = 0; tn < 4; ++tn) vc[tn] = static_cast<float>(acts[bn + tn]);
            for (int j = 0; j < HPS; ++j) {
                const int h = h0 + j;
                for (int s = 0; s < HC; ++s) {
                    const device T* wl = up_w + ((size_t)s * H + h) * R + bn;
                    T inter[4];
                    for (int tn = 0; tn < 4; ++tn) inter[tn] = wl[tn];
                    for (int tn = 0; tn < 4; ++tn) acc[j][s] += inter[tn] * vc[tn];
                }
            }
        }
    }
    for (int j = 0; j < HPS; ++j) {
        for (int s = 0; s < HC; ++s) {
            for (ushort sn = 16; sn >= 1; sn >>= 1) {
                acc[j][s] += simd_shuffle_down(acc[j][s], sn);
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < HPS; ++j) {
            const int h = h0 + j;
            const device T* xnr = xn + (size_t)row * K + h;
            T mix_acc = T(0.0f);
            for (int s = 0; s < HC; ++s) {
                const T g = omlx_hc_sigmoid(static_cast<T>(acc[j][s]));
                const T p = T(float(g) * float(xnr[(size_t)s * H]));
                mix_acc = (s == 0) ? p : T(float(mix_acc) + float(p));
            }
            mixed[(size_t)row * H + h] = T(float(mix_acc) * (1.0f / float(HC)));
        }
    }
"""


def _dense_ok(linear, dtype) -> bool:
    return (
        type(linear) is nn.Linear
        and isinstance(getattr(linear, "weight", None), mx.array)
        and linear.weight.dtype == dtype
        and "bias" not in linear
    )


def _check_dense_static_layout(module):
    hidden = getattr(module, "hidden_size", None)
    lowrank = getattr(module, "hc_lowrank", None)
    hc_count = getattr(module, "hc_count", None)
    if not (
        isinstance(hidden, int)
        and isinstance(lowrank, int)
        and isinstance(hc_count, int)
        and hidden > 0
        and lowrank > 0
        and hc_count > 0
        and hidden % 64 == 0
        and lowrank % 64 == 0
    ):
        return False
    norm = getattr(module, "hc_norm", None)
    if not (
        norm is not None
        and getattr(norm, "group_size", None) == hidden
        and isinstance(getattr(norm, "weight", None), mx.array)
        and norm.weight.dtype in _DTYPES
        and norm.weight.shape == (hc_count * hidden,)
    ):
        return False
    dtype = norm.weight.dtype
    if not (
        _dense_ok(getattr(module, "input_mix_weight_down", None), dtype)
        and _dense_ok(getattr(module, "input_mix_weight_up", None), dtype)
    ):
        return False
    if "block_inject_weight" in module and not _dense_ok(
        module.block_inject_weight, dtype
    ):
        return False
    return dtype


def dense_compatible(module, hyper_input: mx.array) -> bool:
    rows = _rows_of(hyper_input)
    if not enabled() or hyper_input.ndim != 3 or rows is None or rows <= 0:
        return False
    if mx.default_device() != mx.gpu:
        return False
    dtype = cached_per_module(
        module, "_omlx_hc_dense_layout", _check_dense_static_layout
    )
    return bool(
        hyper_input.dtype == dtype
        and hyper_input.shape[-1] == module.hc_count * module.hidden_size
    )


def _dense_decode_v2(rows: int, hc: int, hidden: int, lowrank: int) -> bool:
    width = hc * hidden
    return (
        _DECODE_V2
        and 1 <= rows <= _DENSE_V2_MAX_ROWS
        and hc == 4
        and width % 1024 == 0
        and width >= 16 * lowrank
        and lowrank % _DENSE_DOWN_RPS == 0
        and 64 < lowrank < 16 * width
        and lowrank % 4 == 0
        and lowrank * 2 <= _TG_MEMORY_BYTES
        and hidden % (4 * _DENSE_UP_HPS) == 0
    )


def _kernel_dense_down(normed, rows, hc, hidden, lowrank, dtype, down, inject):
    width = hc * hidden
    ndg = lowrank // _DENSE_DOWN_RPS
    inj_w = inject["weight"] if inject is not None else down["weight"]
    return _hc_kernel(
        "omlx_qwen4_hc_dense_decode_down",
        ["xn", "down_w", "inject_w"],
        ["act", "inj"],
        _DENSE_DOWN_SOURCE,
        header=_DENSE_V2_HEADER,
    )(
        inputs=[normed, down["weight"], inj_w],
        template=[
            ("T", dtype),
            ("K", width),
            ("R", lowrank),
            ("HC", hc),
            ("INJ", 1 if inject is not None else 0),
            ("RPS", _DENSE_DOWN_RPS),
        ],
        grid=(256, rows, ndg + int(inject is not None)),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, lowrank), (rows, hc)],
        output_dtypes=[dtype, dtype],
    )


def _kernel_dense_up_mix(normed, act, rows, hc, hidden, lowrank, dtype, up):
    return _hc_kernel(
        "omlx_qwen4_hc_dense_decode_up",
        ["xn", "act", "up_w"],
        ["mixed"],
        _DENSE_U2_SOURCE,
        header=_DENSE_V2_HEADER,
    )(
        inputs=[normed, act, up["weight"]],
        template=[
            ("T", dtype),
            ("K", hc * hidden),
            ("H", hidden),
            ("R", lowrank),
            ("HC", hc),
            ("HPS", _DENSE_UP_HPS),
        ],
        grid=(128, rows, hidden // (4 * _DENSE_UP_HPS)),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[dtype],
    )[0]


# ---- MoE QMV helpers (moe_verify_gather) -----------------------------------

_BITS = (2, 3, 4, 5, 6, 8)


_GROUP_SIZES = (32, 64, 128)


_QMV_HEADER = r"""
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int BITS = __BITS__;
constant constexpr int GS = __GS__;
constant constexpr int FAST = __FAST__;
constant constexpr int PACK_FACTOR =
    (BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS);
constant constexpr int BYTES_PER_PACK =
    ((BITS & (BITS - 1)) == 0) ? 4 : (BITS == 5 ? 5 : 3);
constant constexpr int PACKS_PER_THREAD = (FAST && BITS > 2) ? 2 : 1;
constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
constant constexpr int RESULTS_PER_SIMDGROUP = 4;
constant constexpr int BN = 8;

template <typename T>
inline float load_vector(const device T* x, thread float* x_thread) {
  float sum = 0;
  if (BITS == 2) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (BITS == 4) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  return sum;
}

template <typename T>
inline float load_vector_safe(const device T* x, thread float* x_thread, int N) {
  float sum = 0;
  if (BITS == 2) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (BITS == 4) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  for (int i = N; i < VALUES_PER_THREAD; i++) {
    x_thread[i] = 0;
  }
  return sum;
}

inline float qdot_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int N) {
  float accum = 0;
  if (BITS == 2) {
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  } else if (BITS == 3) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  } else if (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if (BITS == 5) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  } else if (BITS == 6) {
    for (int i = 0; i < (N / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * w[i];
    }
  }
  return scale * accum + sum * bias;
}
"""


def qmv_fast_layout(k: int, n: int, bits: int, *, gathered: bool = False) -> bool:
    """MLX 0.32.4's one-row affine dispatch: K must align to the kernel block
    (512 for 4/5-bit, 256 for 6/8-bit). Only gathered QMV still requires N
    to be a multiple of 8; ordinary QMV supports partial output tiles."""
    pack_factor = 8 if bits in (3, 5) else (4 if bits == 6 else 32 // bits)
    return (not gathered or n % 8 == 0) and k % (
        pack_factor * (1 if bits == 2 else 2) * 32
    ) == 0


# ---- MoE router (qwen35_moe_router) ----------------------------------------

_MAX_ROWS = 8


# MLX 0.32.2 block softmax (precise: float accumulation, 4 reads per thread)
# of one row of NE logits. MLX runs it on NE / 4 threads, NE / 128 simdgroups;
# lane l of this one simdgroup holds what thread l of each of those
# simdgroups s holds (elements (s * 32 + l) * 4 + i), so every simd_max /
# simd_sum sees the same lane values, then the per-simdgroup partials meet
# in lanes 0..S-1 as in MLX's threadgroup step (other lanes -inf / 0).
# vals[s * 4 + i] is the probability rounded to T, as a float.
_SOFTMAX_ROW_HEADER = """
template <typename T, int NE>
METAL_FUNC void omlx_router_softmax_row(
    const device T* logits, uint lane, thread float* vals) {
  constexpr int S = NE / 128;
  float ld[S][4];
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < 4; i++) {
      ld[s][i] = float(logits[(s * 32 + int(lane)) * 4 + i]);
    }
  }
  float lane_max = -metal::numeric_limits<float>::infinity();
  for (int s = 0; s < S; s++) {
    float m = -metal::numeric_limits<float>::max();
    for (int i = 0; i < 4; i++) {
      m = (m < ld[s][i]) ? ld[s][i] : m;
    }
    m = simd_max(m);
    lane_max = int(lane) == s ? m : lane_max;
  }
  const float maxval = simd_max(lane_max);
  float lane_sum = 0;
  for (int s = 0; s < S; s++) {
    float n = 0;
    for (int i = 0; i < 4; i++) {
      const float e = metal::fast::exp(ld[s][i] - maxval);
      ld[s][i] = e;
      n += e;
    }
    n = simd_sum(n);
    lane_sum = int(lane) == s ? n : lane_sum;
  }
  const float normalizer = 1 / simd_sum(lane_sum);
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < 4; i++) {
      vals[s * 4 + i] = float(static_cast<T>(ld[s][i] * normalizer));
    }
  }
}
"""


# fused_router_topk's selection and renormalization over those values, for
# lane ``lane`` of one simdgroup. Selection j is the j-th largest
# (probability, expert) pair: equal probabilities resolve to the highest
# index, as in the per-row launch. ``nth(logits, lane, n)`` is the expert of
# selection n alone (every lane returns it), ``write<K>`` stores the top K
# and their renormalized scores.
#
# The generic scan (the FP32 test instantiations) is the per-row launch's: a
# lane's values ascend in expert index, so ">=" keeps the highest index of
# equal values in the lane and simd_max(index) the highest across lanes. For
# bf16 the values are bf16 probabilities in [+0, 1] or NaN (never selected),
# so each packs into a unique key ((bf16 bits + 1) << 16) | expert, 0 for
# NaN, whose order is that selection order. Each lane keeps its three
# largest remaining keys, so a selection is one simd_max over the lanes'
# largest; the selected lane moves on and rescans its keys once its three
# are used. Key 0 stands for the per-row launch's -inf / NE when nothing is
# left.
_TOPK_SELECT_HEADER = (
    _SOFTMAX_ROW_HEADER
    + """
template <typename T, int NE>
struct omlx_router_topk {
  enum : uint { PER = uint(NE) / 32 };

  static METAL_FUNC void select(
      thread const float* vals, thread bool* taken, uint lane, thread float& p, thread uint& i) {
    float best = -INFINITY;
    uint best_i = uint(NE);
    uint best_k = 0;
    for (uint k = 0; k < PER; ++k) {
      if (!taken[k] && vals[k] >= best) {
        best = vals[k];
        best_i = ((k / 4) * 32 + lane) * 4 + (k % 4);
        best_k = k;
      }
    }
    float gbest = simd_max(best);
    uint cand = (best == gbest) ? best_i : 0u;
    uint gbest_i = simd_max(cand);
    if (best == gbest && best_i == gbest_i) {
      taken[best_k] = true;
    }
    p = gbest;
    i = gbest_i;
  }

  static METAL_FUNC uint nth(const device T* logits, uint lane, int n) {
    float vals[PER];
    omlx_router_softmax_row<T, NE>(logits, lane, vals);
    bool taken[PER];
    for (uint k = 0; k < PER; ++k) {
      taken[k] = false;
    }
    float p;
    uint i = uint(NE);
    for (int j = 0; j <= n; ++j) {
      select(vals, taken, lane, p, i);
    }
    return i;
  }

  template <int K>
  static METAL_FUNC void write(
      const device T* logits, uint lane, device uint32_t* indices, device T* scores) {
    float vals[PER];
    omlx_router_softmax_row<T, NE>(logits, lane, vals);
    bool taken[PER];
    for (uint k = 0; k < PER; ++k) {
      taken[k] = false;
    }
    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      select(vals, taken, lane, sel_p[j], sel_i[j]);
    }
    omlx_router_topk_store<T, K>(sel_p, sel_i, lane, indices, scores);
  }
};

template <int NE>
struct omlx_router_topk<bfloat16_t, NE> {
  enum : uint { PER = uint(NE) / 32 };

  static METAL_FUNC void keys(const device bfloat16_t* logits, uint lane, thread uint* key) {
    float vals[PER];
    omlx_router_softmax_row<bfloat16_t, NE>(logits, lane, vals);
    for (uint k = 0; k < PER; ++k) {
      const uint expert = ((k / 4) * 32 + lane) * 4 + (k % 4);
      key[k] = metal::isnan(vals[k])
          ? 0u
          : ((((as_type<uint>(vals[k]) >> 16) + 1u) << 16) | expert);
    }
  }

  // The lane's three largest keys below ``below`` in descending order (0:
  // none left).
  static METAL_FUNC void top3(thread const uint* key, uint below, thread uint* head) {
    uint a = 0u, b = 0u, c = 0u;
    for (uint k = 0; k < PER; ++k) {
      const uint v = key[k] < below ? key[k] : 0u;
      const bool ga = v > a, gb = v > b, gc = v > c;
      c = gb ? b : (gc ? v : c);
      b = ga ? a : (gb ? v : b);
      a = ga ? v : a;
    }
    head[0] = a;
    head[1] = b;
    head[2] = c;
  }

  // The next selection's key: the largest lane head. Its lane moves to its
  // next key, refilling its heads below the selection once all three are
  // taken.
  static METAL_FUNC uint step(thread const uint* key, thread uint* head, thread int& left) {
    const uint sel = simd_max(head[0]);
    if (sel != 0u && head[0] == sel) {
      head[0] = head[1];
      head[1] = head[2];
      head[2] = 0u;
      if (--left == 0) {
        top3(key, sel, head);
        left = 3;
      }
    }
    return sel;
  }

  static METAL_FUNC uint nth(const device bfloat16_t* logits, uint lane, int n) {
    uint key[PER];
    keys(logits, lane, key);
    uint head[3];
    top3(key, 0xffffffffu, head);
    int left = 3;
    uint sel = 0u;
    for (int j = 0; j <= n; ++j) {
      sel = step(key, head, left);
    }
    return sel == 0u ? uint(NE) : (sel & 0xffffu);
  }

  template <int K>
  static METAL_FUNC void write(
      const device bfloat16_t* logits, uint lane, device uint32_t* indices,
      device bfloat16_t* scores) {
    uint key[PER];
    keys(logits, lane, key);
    uint head[3];
    top3(key, 0xffffffffu, head);
    int left = 3;
    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      const uint sel = step(key, head, left);
      sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
      sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
    }
    omlx_router_topk_store<bfloat16_t, K>(sel_p, sel_i, lane, indices, scores);
  }
};
"""
)


# Lane 0 renormalizes the selection over its own sum and stores it.
_TOPK_STORE_HEADER = """
template <typename T, int K>
METAL_FUNC void omlx_router_topk_store(
    thread const float* sel_p, thread const uint* sel_i, uint lane,
    device uint32_t* indices, device T* scores) {
  if (lane == 0) {
    float total = 0.0f;
    for (uint j = 0; j < K; ++j) {
      total += sel_p[j];
    }
    float inv = 1.0f / total;
    for (uint j = 0; j < K; ++j) {
      indices[j] = sel_i[j];
      scores[j] = T(sel_p[j] * inv);
    }
  }
}
"""


# Headers for kernels selecting experts (qwen35_moe_routed_decode reuses it).
TOPK_HEADER = _TOPK_STORE_HEADER + _TOPK_SELECT_HEADER


_GEMV_KERNEL = None


_GEMV_SIMDGROUPS = 4


# MLX 0.32.2 gemv for ``x @ W.T`` with W [N, K] row-major (the kernel MLX
# picks for one row when 64 < K < 16 * N: BN 1, SM 1, SN 32, TN 4). Lane l
# accumulates columns l * 4 + 128 * i for i ascending, each product of the
# T weight and the float input added in tn order, then MLX's
# simd_shuffle_down tree leaves the row sum in lane 0. Rows are independent
# (MLX's TM rows per simdgroup only share the input loads), so any number
# of rows per simdgroup gives the same bits.
_GEMV_ROWS_HEADER = """
template <typename T, int K, int R>
METAL_FUNC void omlx_router_gemv_rows(
    const device T* mat, const device T* x, uint lane, thread float* result) {
  for (int r = 0; r < R; r++) {
    result[r] = 0;
  }
  for (int i = 0; i < K / 128; i++) {
    const int bn = int(lane) * 4 + i * 128;
    float v_coeff[4];
    for (int tn = 0; tn < 4; tn++) {
      v_coeff[tn] = static_cast<float>(x[bn + tn]);
    }
    for (int r = 0; r < R; r++) {
      T inter[4];
      for (int tn = 0; tn < 4; tn++) {
        inter[tn] = mat[r * K + bn + tn];
      }
      for (int tn = 0; tn < 4; tn++) {
        result[r] += inter[tn] * v_coeff[tn];
      }
    }
  }
  for (int r = 0; r < R; r++) {
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
      result[r] += simd_shuffle_down(result[r], sn);
    }
  }
}
"""


# One simdgroup per (expert, row): simdgroup s computes expert s / M of row
# s % M with the one-row arithmetic, so an M-row window (a verify window)
# has M times the simdgroups of one row and every row keeps its bits. The
# M simdgroups of one expert are adjacent and share its weight row through
# the cache.
_GEMV_SOURCE = """
    const uint lane = thread_index_in_simdgroup;
    const int s = int(threadgroup_position_in_grid.y) * NSG +
                  int(simdgroup_index_in_threadgroup);
    const int expert = s / M;
    const int m = s % M;
    float result[1];
    omlx_router_gemv_rows<T, K, 1>(w + size_t(expert) * K, x + m * K, lane, result);
    if (lane == 0) {
      y[m * N + expert] = static_cast<T>(result[0]);
    }
"""


def router_gemv(weight):
    """A launcher for ``x @ weight.T`` (a bias-free bf16 or fp16 ``nn.Linear``)
    on rows of the weight dtype and width K, or None outside the layout it
    reproduces.

    It runs MLX's one-row gemv arithmetic with one simdgroup per row (MLX
    runs four rows per simdgroup on N / 16 threadgroups). The layout is
    that gemv's: 64 < K < 16 * N and K % 128 == 0 (no guarded tail).
    Several input rows (a verify window, at most ``_MAX_ROWS``) run in one
    launch, each row with that one-row arithmetic.
    """
    global _GEMV_KERNEL
    if weight.ndim != 2 or weight.dtype not in (mx.bfloat16, mx.float16):
        return None
    n, k = weight.shape
    if not 64 < k < 16 * n or k % 128 or n % _GEMV_SIMDGROUPS:
        return None
    if _GEMV_KERNEL is None:
        _GEMV_KERNEL = mx.fast.metal_kernel(
            name="omlx_qwen35_moe_router_gemv",
            input_names=["x", "w"],
            output_names=["y"],
            header=_GEMV_ROWS_HEADER,
            source=_GEMV_SOURCE,
        )
    kernel = _GEMV_KERNEL

    def launch(x):
        rows = x.size // k
        return kernel(
            inputs=[x, weight],
            template=[
                ("T", weight.dtype),
                ("K", k),
                ("N", n),
                ("M", rows),
                ("NSG", _GEMV_SIMDGROUPS),
            ],
            grid=(32, n * rows, 1),
            threadgroup=(32, _GEMV_SIMDGROUPS, 1),
            output_shapes=[(*x.shape[:-1], n)],
            output_dtypes=[weight.dtype],
        )[0]

    return launch


def softmax_topk_eligible(logits, max_rows: int = _MAX_ROWS) -> bool:
    """Whether ``softmax_topk_rows`` reproduces the routing of ``logits``
    ([..., NE], 1..``max_rows`` rows), so a launch may run its source:
    bf16 or fp16 rows of MLX's single-row block softmax with whole simdgroups
    (NE % 128 == 0, NE <= 4096)."""
    ne = logits.shape[-1]
    return (
        logits.size // ne <= max_rows
        and ne % 128 == 0
        and ne <= 4096
        and logits.dtype in (mx.bfloat16, mx.float16)
    )


# ---- MoE routed decode (qwen35_moe_routed_decode) --------------------------

# Top-k widths whose k-sum order in the combine matches MLX's reduction.
TOP_KS = (8, 10)


_GATE_UP_ROWS = 2  # gate rows (and as many up rows) per simdgroup


_GATE_UP_SIMDGROUPS = 2


_DOWN_ROWS = 4  # down rows per simdgroup unless tuned by window width


# Every gate+up simdgroup recomputes its row's selection, so the folded
# routing's ALU grows with the rows while the launch it saves does not: from
# four rows on the gate+up launch runs out of ALU headroom and the separate
# routing launch is as fast or faster (M5 Ultra, oQ5e shapes).
_TOPK_FOLD_MAX_ROWS = 3


def _down_rows(rows: int) -> int:
    """Down rows per simdgroup for a ``rows``-row launch. Every output row keeps
    its arithmetic under any grouping, so this only shapes the grid: one-token
    decode runs faster on more, smaller threadgroups (two rows); verify windows
    keep four, which served windows measured fastest on (M5 Ultra, oQ5e)."""
    return 2 if rows == 1 else _DOWN_ROWS


class _Format(NamedTuple):
    """One weight format: MLX's ``qmv_fast`` (fast) or ``qmv`` traversal."""

    bits: int
    group_size: int
    fast: bool
    mode: str = "affine"


# Rows of one mat-vec, per format namespace: MLX's qmv_fast (FAST) or qmv
# traversal (full K blocks, then the guarded tail) of one input vector. Rows
# [0, NA) are rows row_a.. of (wa, sa, ba), rows [NA, NA + NB) rows row_b..
# of (wb, sb, bb); result[row] ends as the row's simd_sum.
_ROWS = r"""
template <typename T, int K, int NA, int NB>
METAL_FUNC void qmv_rows(
    const device uint8_t* wa,
    const device T* sa,
    const device T* ba,
    size_t row_a,
    const device uint8_t* wb,
    const device T* sb,
    const device T* bb,
    size_t row_b,
    const device T* x,
    uint simd_lid,
    thread float* result) {
  constexpr int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
  constexpr int in_vec_size_g = K / GS;
  const int lane_w = int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const int lane_g = int(simd_lid) / SCALE_STEP_PER_THREAD;
  wa += row_a * in_vec_size_w + lane_w;
  sa += row_a * in_vec_size_g + lane_g;
  ba += row_a * in_vec_size_g + lane_g;
  wb += row_b * in_vec_size_w + lane_w;
  sb += row_b * in_vec_size_g + lane_g;
  bb += row_b * in_vec_size_g + lane_g;
  x += int(simd_lid) * VALUES_PER_THREAD;

  float x_thread[VALUES_PER_THREAD];
  for (int row = 0; row < NA + NB; row++) {
    result[row] = 0;
  }
  int k = 0;
  for (; k < (FAST ? K : K - BLOCK_SIZE); k += BLOCK_SIZE) {
    float sum = load_vector<T>(x, x_thread);
    for (int row = 0; row < NA + NB; row++) {
      const bool a = row < NA;
      const int r = a ? row : row - NA;
      const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
      float s = (a ? sa : sb)[r * in_vec_size_g];
      float b = (a ? ba : bb)[r * in_vec_size_g];
      result[row] += qdot_n(wl, x_thread, s, b, sum, VALUES_PER_THREAD);
    }
    wa += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    wb += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sa += BLOCK_SIZE / GS;
    ba += BLOCK_SIZE / GS;
    sb += BLOCK_SIZE / GS;
    bb += BLOCK_SIZE / GS;
    x += BLOCK_SIZE;
  }
  if (!FAST) {
    const int remaining = clamp(
        int(K - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
    if (remaining > 0) {
      float sum = load_vector_safe<T>(x, x_thread, remaining);
      for (int row = 0; row < NA + NB; row++) {
        const bool a = row < NA;
        const int r = a ? row : row - NA;
        const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
        float s = (a ? sa : sb)[r * in_vec_size_g];
        float b = (a ? ba : bb)[r * in_vec_size_g];
        result[row] += qdot_n(wl, x_thread, s, b, sum, remaining);
      }
    }
  }
  for (int row = 0; row < NA + NB; row++) {
    result[row] = simd_sum(result[row]);
  }
}
"""


_COMMON = r"""
using namespace metal;

// MLX 0.32.3 Sigmoid, evaluated in T as the compiled swiglu does.
template <typename U>
inline U omlx_mlx_sigmoid(U x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// swiglu(gate, up) of the compiled mlx-vlm activation: both rounded to T,
// silu(gate) = gate * sigmoid(gate), then times up, each op in T.
template <typename T, int RPS>
METAL_FUNC void swiglu_store(thread const float* result, device T* yp, uint simd_lid) {
  if (simd_lid == 0) {
    for (int row = 0; row < RPS; row++) {
      T g = static_cast<T>(result[row]);
      T u = static_cast<T>(result[row + RPS]);
      T t = g * omlx_mlx_sigmoid<T>(g);
      yp[row] = t * u;
    }
  }
}
"""


# One threadgroup of NSG simdgroups (each RPS gate + RPS up rows) per row
# block b = threadgroup y, blocks in order: [the shared-expert gate row, the
# NS / (NSG * RPS) shared-expert blocks,] then NI / (NSG * RPS) blocks per
# selected expert. Output y holds silu(gate) * up of the TOPK experts ([TOPK,
# NI]), then [those NS rows of the shared expert, then the gate row].
_GATE_UP_HEAD = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    int b = int(threadgroup_position_in_grid.y);
    float result[2 * RPS];
"""


_GATE_UP_SHARED = r"""
    if (b == 0) {
      // shared_expert_gate: MLX's qmv for its one output row. First in the
      // grid, so its serial K walk overlaps the expert blocks.
      if (simd_gid == 0) {
        gt::qmv_rows<T, K, 1, 0>(
            (const device uint8_t*)g_w, g_s, g_b, 0,
            (const device uint8_t*)g_w, g_s, g_b, 0,
            x, simd_lid, result);
        if (simd_lid == 0) {
          y[TOPK * NI + NS] = static_cast<T>(result[0]);
        }
      }
      return;
    }
    if (b <= NS / ROWS) {
      const int out_row = (b - 1) * ROWS + int(simd_gid) * RPS;
      st::qmv_rows<T, K, RPS, RPS>(
          (const device uint8_t*)sg_w, sg_s, sg_b, out_row,
          (const device uint8_t*)su_w, su_s, su_b, out_row,
          x, simd_lid, result);
      swiglu_store<T, RPS>(result, y + TOPK * NI + out_row, simd_lid);
      return;
    }
    b -= 1 + NS / ROWS;
"""


_GATE_UP_ROUTED = r"""
    const int slot = b / (NI / ROWS);
    const int out_row = (b % (NI / ROWS)) * ROWS + int(simd_gid) * RPS;
    const size_t expert = size_t(rhs[slot]);
    rt::qmv_rows<T, K, RPS, RPS>(
        (const device uint8_t*)w, scales, biases, expert * NI + out_row,
        (const device uint8_t*)uw, us, ub, expert * NI + out_row,
        x, simd_lid, result);
    swiglu_store<T, RPS>(result, y + size_t(slot) * NI + out_row, simd_lid);
"""


# Threadgroup (32, NPART): simdgroup j < TOPK computes RPS rows of selected
# expert j (simdgroup TOPK the shared expert's), then simdgroup 0 combines.
# Output is [N].
_DOWN_HEAD = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int out_row = int(tid.y) * RPS;
    const int slot = int(simd_gid);
    threadgroup T part[NPART * RPS];
    float result[RPS];
"""


_DOWN_SHARED_ROWS = r"""
    if (slot == TOPK) {
      sd::qmv_rows<T, KS, RPS, 0>(
          (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
          (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
          x + TOPK * K, simd_lid, result);
    } else
"""


_DOWN_TAIL = r"""
    {
      const size_t expert = size_t(rhs[slot]);
      rd::qmv_rows<T, K, RPS, 0>(
          (const device uint8_t*)w, scales, biases, expert * N + out_row,
          (const device uint8_t*)w, scales, biases, expert * N + out_row,
          x + slot * K, simd_lid, result);
    }
    if (simd_lid == 0) {
      for (int row = 0; row < RPS; row++) {
        part[slot * RPS + row] = static_cast<T>(result[row]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0 && int(simd_lid) < RPS) {
      // fused_moe_combine's arithmetic: each product and each add rounds to
      // T; the k-sum is MLX's one-row col_reduce_small (lane j % 8 folds
      // rows j, j + 8 onto +0, then lanes 1..7 add onto lane 0 in order).
      const int h = out_row + int(simd_lid);
      T lane[8];
      for (int l = 0; l < 8; ++l) {
        lane[l] = T(0.0f);
      }
      for (int j = 0; j < TOPK; ++j) {
        const T p = T(float(part[j * RPS + int(simd_lid)]) * float(scores[j]));
        lane[j % 8] = T(float(p) + float(lane[j % 8]));
      }
      T acc = lane[0];
      for (int l = 1; l < 8; ++l) {
        acc = T(float(lane[l]) + float(acc));
      }
      T sg;
      if constexpr (metal::is_same<T, half>::value) {
        sg = omlx_mlx_sigmoid<T>(GATE_VALUE);
      } else {
        const float g = float(GATE_VALUE);
        const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
        const T sy = T(metal::precise::divide(1.0f, float(e)));
        sg = g < 0.0f ? sy : T(1.0f - float(sy));
      }
      const T sh = T(float(sg) * float(SHARED_VALUE));
      y[h] = T(float(acc) + float(sh));
    }
"""


# Gate+up with the softmax + top-k folded in, for one-token decode (M = 1)
# and verify windows alike: threadgroup y = block * M + window_row serves row
# window_row with the blocks above, whose first block also selects that
# row's experts: its simdgroup 1 stores the TOPK experts and their scores
# from the row's router logits (softmax_topk_row's outputs, which the down
# launch reads). Every simdgroup of an expert block recomputes selection
# ``slot`` from the logits with the same arithmetic before streaming its
# rows, so no launch sits between the router gemv and the experts.
_GATE_UP_TOPK_HEAD = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    float result[2 * RPS];
    const auto x_row = x + window_row * K;
    const auto logits_row = logits + window_row * NE;
    const auto indices_row = indices + window_row * TOPK;
    const auto scores_row = scores + window_row * TOPK;
    const auto y_row = y + window_row * YW;
    {
    const auto x = x_row;
    const auto logits = logits_row;
    const auto indices = indices_row;
    const auto scores = scores_row;
    const auto y = y_row;
    if (b == 0 && simd_gid == 1) {
      omlx_router_topk<T, NE>::template write<TOPK>(logits, simd_lid, indices, scores);
      return;
    }
"""


# Without a folded shared expert the first block only selects.
_GATE_UP_TOPK_UNSHARED = r"""
    if (b == 0) {
      return;
    }
    b -= 1;
"""


_GATE_UP_TOPK_ROUTED = _GATE_UP_ROUTED.replace(
    "size_t(rhs[slot])", "size_t(omlx_router_topk<T, NE>::nth(logits, simd_lid, slot))"
)


def _format_header(namespace: str, fmt: _Format) -> str:
    header = (
        _QMV_HEADER.replace("__BITS__", str(fmt.bits))
        .replace("__GS__", str(fmt.group_size))
        .replace("__FAST__", "1" if fmt.fast else "0")
    )
    return (
        f"namespace {namespace} {{\n{header}\n{_ROWS}\n}}  // namespace {namespace}\n"
    )


def _name(fmt: _Format) -> str:
    return f"b{fmt.bits}g{fmt.group_size}{'f' if fmt.fast else 's'}"


@cache
def _gate_up_kernel(routed: _Format, shared: _Format | None, gate: _Format | None):
    """Gate+up/SwiGLU launch; with ``shared`` (and ``gate``) it also runs the
    shared expert's gate+up and the shared-expert gate row."""
    header = _COMMON + _format_header("rt", routed)
    inputs = ["x", "w", "scales", "biases", "uw", "us", "ub", "rhs"]
    source = _GATE_UP_HEAD
    name = f"omlx_qwen35_moe_gate_up_decode_{_name(routed)}"
    if shared is not None:
        assert gate is not None
        header += _format_header("st", shared) + _format_header("gt", gate)
        inputs += ["sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b", "g_w", "g_s", "g_b"]
        source += _GATE_UP_SHARED
        name += f"_shared_{_name(shared)}_gate_{_name(gate)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["y"],
        header=header,
        source=source + _GATE_UP_ROUTED,
    )


@cache
def _down_kernel(routed: _Format, shared: _Format | None):
    """Down/combine launch; with ``shared`` it also runs the shared expert's
    down rows, otherwise the shared expert's output is an input."""
    header = _COMMON + _format_header("rd", routed)
    name = f"omlx_qwen35_moe_down_combine_decode_{_name(routed)}"
    if shared is None:
        inputs = ["shared", "gate", "x", "w", "scales", "biases", "rhs", "scores"]
        source = _DOWN_HEAD + _DOWN_TAIL.replace("SHARED_VALUE", "shared[h]").replace(
            "GATE_VALUE", "gate[0]"
        )
    else:
        header += _format_header("sd", shared)
        # x is the gate+up output: expert rows, shared rows, gate row.
        inputs = ["x", "w", "scales", "biases", "sd_w", "sd_s", "sd_b", "rhs", "scores"]
        source = (
            _DOWN_HEAD
            + _DOWN_SHARED_ROWS
            + _DOWN_TAIL.replace(
                "SHARED_VALUE", "part[TOPK * RPS + int(simd_lid)]"
            ).replace("GATE_VALUE", "x[TOPK * K + KS]")
        )
        name += f"_shared_{_name(shared)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["y"],
        header=header,
        source=source,
    )


@cache
def _gate_up_topk_kernel(routed: _Format, shared: _Format | None, gate: _Format | None):
    """Gate+up/SwiGLU with the router softmax + top-k folded in, for M rows;
    with ``shared`` (and ``gate``) it also runs the shared expert's gate+up
    and the shared-expert gate row."""
    header = _COMMON + TOPK_HEADER + _format_header("rt", routed)
    inputs = ["x", "w", "scales", "biases", "uw", "us", "ub", "logits"]
    source = _GATE_UP_TOPK_HEAD
    name = f"omlx_qwen35_moe_gate_up_topk_{_name(routed)}"
    if shared is None:
        source += _GATE_UP_TOPK_UNSHARED
    else:
        assert gate is not None
        header += _format_header("st", shared) + _format_header("gt", gate)
        inputs += ["sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b", "g_w", "g_s", "g_b"]
        source += _GATE_UP_SHARED
        name += f"_shared_{_name(shared)}_gate_{_name(gate)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["y", "indices", "scores"],
        header=header,
        source=source + _GATE_UP_TOPK_ROUTED + "    }\n",
    )


def _is_expert_class(layer, cls) -> bool:
    """Exactly ``cls``: a subclass may compute differently from the bare quantized call, so it is not accepted."""
    return type(layer) is cls


def _quantized_ok(layer, cls) -> bool:
    # Exactly the class whose call is a bare quantized_matmul / gather_qmm;
    # subclasses and repacked layers may compute differently.
    return (
        _is_expert_class(layer, cls)
        and layer.bits in _BITS
        and layer.group_size in _GROUP_SIZES
        and layer.mode == "affine"
        and "biases" in layer
        and "bias" not in layer
        and layer["scales"].dtype in (mx.bfloat16, mx.float16)
        and layer["biases"].dtype == layer["scales"].dtype
    )


def _mlx_format(layer, k: int, n: int) -> _Format | None:
    """The format MLX's one-row mat-vec runs for ``layer`` ([n, k] weights),
    or None when the packed shape does not match."""
    if layer["weight"].shape[-2:] != (n, k * layer.bits // 32) or k % layer.group_size:
        return None
    if layer["scales"].shape[-2:] != (n, k // layer.group_size):
        return None
    return _Format(
        layer.bits,
        layer.group_size,
        qmv_fast_layout(k, n, layer.bits, gathered=layer["weight"].ndim == 3),
        layer.mode,
    )


def _address(a: mx.array) -> int:
    return np.frombuffer(memoryview(a), dtype=np.uint8).ctypes.data


def _expert_view(a: mx.array) -> mx.array:
    """``a[:1]`` when it shares ``a``'s buffer at offset 0, else ``a``.

    The kernels index every expert from the bound pointer, so a view that
    were copied (or offset) would read the wrong bytes; keep the whole array
    unless the first-expert slice provably aliases it."""
    view = a[:1]
    mx.eval(view)
    whole, first = memoryview(a), memoryview(view)
    if whole.c_contiguous and first.c_contiguous and _address(view) == _address(a):
        return view
    return a


class _Plan(NamedTuple):
    hidden: int
    dtype: mx.Dtype  # activations, outputs and quantization scales
    top_k: int
    fold: bool  # shared expert and its gate run inside the two launches
    gate_up_kernel: Any
    gate_up_operands: tuple
    gate_up_template: list
    gate_up_grid: tuple
    gate_up_output: tuple
    down_kernel: Any
    down_operands: tuple
    down_template: list
    down_threadgroup: tuple
    shared_gate_up_operands: tuple = ()  # gate_proj, up_proj, gate (fold)
    shared_down_operands: tuple = ()  # down_proj (fold)
    window_gate_up_kernel: Any = None  # verify-window launches (fold only)
    window_down_kernel: Any = None
    router_logits: Any = None  # qwen35_moe_router.router_gemv launcher
    topk_kernel: Any = None  # gate+up with the router top-k folded in
    topk_blocks: int = 0  # its blocks per row
    topk_width: int = 0  # its gate+up output per row


def _shared_formats(block, hidden: int, dtype: mx.Dtype):
    """(gate+up, down, gate) formats and operands of a foldable shared
    expert and gate, or None."""
    from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP

    from yunshu_engine.blocks.owned import base_class

    shared, gate = block.get("shared_expert"), block.get("shared_expert_gate")
    if base_class(type(shared)) is not Qwen3_5MLP:
        return None
    layers = (
        shared.get("gate_proj"),
        shared.get("up_proj"),
        shared.get("down_proj"),
        gate,
    )
    if not all(
        _quantized_ok(layer, nn.QuantizedLinear) and layer["scales"].dtype == dtype
        for layer in layers
    ):
        return None
    gate_proj, up_proj, down_proj, _ = layers
    width = gate_proj["weight"].shape[0]
    gu_fmt = _mlx_format(gate_proj, hidden, width)
    d_fmt = _mlx_format(down_proj, width, hidden)
    g_fmt = _mlx_format(gate, hidden, 1)
    if (
        gu_fmt is None
        or d_fmt is None
        or g_fmt is None
        or _mlx_format(up_proj, hidden, width) != gu_fmt
        or width % (_GATE_UP_ROWS * _GATE_UP_SIMDGROUPS)
    ):
        return None

    def operands(layer):
        return tuple(layer[k] for k in ("weight", "scales", "biases"))

    return (
        width,
        gu_fmt,
        d_fmt,
        g_fmt,
        operands(gate_proj) + operands(up_proj) + operands(gate),
        operands(down_proj),
    )


def _why_not_quantized(layer, cls) -> str:
    if not _is_expert_class(layer, cls):
        return f"class {type(layer).__name__} is not {cls.__name__}"
    if not (layer.bits in _BITS and layer.group_size in _GROUP_SIZES):
        return (
            f"bits/group {layer.bits}/{layer.group_size} outside {_BITS}/{_GROUP_SIZES}"
        )
    if layer.mode != "affine":
        return f"mode {layer.mode}"
    if "biases" not in layer or "bias" in layer:
        return "biases absent or bias present"
    return f"scales dtype {layer['scales'].dtype}"


def _fold_blockers(block) -> str:
    """Every failing precondition of the shared-expert fold and the plain router (names, not just classes)."""
    out = []
    shared = block.get("shared_expert")
    gate = block.get("shared_expert_gate")
    if type(shared).__name__ != "Qwen3_5MLP":
        out.append(f"shared_expert class {type(shared).__name__} is not Qwen3_5MLP")
    else:
        for name in ("gate_proj", "up_proj", "down_proj"):
            layer = shared.get(name)
            if layer is None or not _quantized_ok(layer, nn.QuantizedLinear):
                out.append(
                    f"shared_expert.{name}: "
                    + (
                        _why_not_quantized(layer, nn.QuantizedLinear)
                        if layer is not None
                        else "absent"
                    )
                )
    if gate is None or not _quantized_ok(gate, nn.QuantizedLinear):
        out.append(
            "shared_expert_gate: "
            + (
                _why_not_quantized(gate, nn.QuantizedLinear)
                if gate is not None
                else "absent"
            )
        )
    router = block.get("gate")
    if not _is_expert_class(router, nn.Linear):
        out.append(f"router gate class {type(router).__name__} is not nn.Linear")
    elif "bias" in router:
        out.append("router gate has a bias term")
    return (
        "; ".join(out)
        or "no blocker found in the fold checks (_shared_formats dtype / shape)"
    )


def _build_plan(block) -> _Plan | None:
    """Kernels and operands for one MoE block, or None outside the layout (the reason: ``blocker_of``)."""
    plan = _build_plan_unrecorded(block)
    if plan is None:
        _BLOCKERS[id(block)] = _LAST_BLOCKER
    else:
        _BLOCKERS.pop(id(block), None)
    return plan


def _build_plan_unrecorded(block) -> _Plan | None:
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwiGLU

    switch_mlp = block.get("switch_mlp")
    # Three distinct conditions, three reasons (one message used to name all three, so a decline could not be attributed).
    if block.training:
        return _no(
            f"block is in training mode (module.training=True; model.eval() was not called), {type(block).__name__}"
        )
    if switch_mlp is None:
        return _no(f"block has no switch_mlp, {type(block).__name__}")
    if block.top_k not in TOP_KS:
        return _no(f"top_k={block.top_k} not in {TOP_KS}")
    if type(switch_mlp.get("activation")) is not SwiGLU:
        return _no(f"activation {type(switch_mlp.get('activation')).__name__}")
    gate_proj, up_proj = switch_mlp.get("gate_proj"), switch_mlp.get("up_proj")
    down = switch_mlp.get("down_proj")
    if gate_proj is None or up_proj is None:
        return _no("switch_mlp.gate_proj / up_proj absent")
    for name, proj in (("gate_proj", gate_proj), ("up_proj", up_proj)):
        if not _quantized_ok(proj, QuantizedSwitchLinear):
            return _no(f"{name} {_why_not_quantized(proj, QuantizedSwitchLinear)}")
    if not _affine_pair_ok(gate_proj, up_proj):
        return _no("gate_proj / up_proj formats or shapes differ")
    if not _quantized_ok(down, QuantizedSwitchLinear):
        return _no(f"down_proj {_why_not_quantized(down, QuantizedSwitchLinear)}")
    hidden = down["weight"].shape[1]
    inter = down["weight"].shape[-1] * 32 // down.bits
    gu_fmt = _mlx_format(gate_proj, hidden, inter)
    d_fmt = _mlx_format(down, inter, hidden)
    if gu_fmt is None or d_fmt is None:
        return _no("packed shapes do not match the expert format (_mlx_format)")
    if not gu_fmt.fast:
        return _no("gate_up layout not qmv_fast_layout")
    if gate_proj["weight"].shape[0] != down["weight"].shape[0]:
        return _no("expert counts differ")
    if down["scales"].dtype != gate_proj["scales"].dtype:
        return _no("gate_up / down scale dtypes differ")
    dtype, top_k = gate_proj["scales"].dtype, block.top_k
    # the split tensors, read in place: gate rows and up rows of an expert are addressed by the same row offset
    gate_up_operands = tuple(
        _expert_view(proj[k])
        for proj in (gate_proj, up_proj)
        for k in ("weight", "scales", "biases")
    )
    down_operands = tuple(_expert_view(down[k]) for k in ("weight", "scales", "biases"))
    shared = _shared_formats(block, hidden, dtype)
    gate = block.get("gate")
    router_logits = None
    if (
        _is_expert_class(gate, nn.Linear)
        and "bias" not in gate
        and gate["weight"].shape[-1] == hidden
        and gate["weight"].dtype == dtype
    ):
        router_logits = router_gemv(gate["weight"])
    rows = _GATE_UP_ROWS * _GATE_UP_SIMDGROUPS
    gate_up_template = [
        ("T", dtype),
        ("K", hidden),
        ("NI", inter),
        ("RPS", _GATE_UP_ROWS),
        ("NSG", _GATE_UP_SIMDGROUPS),
        ("TOPK", top_k),
    ]
    down_template = [
        ("T", dtype),
        ("K", inter),
        ("N", hidden),
        ("TOPK", top_k),
    ]
    if shared is None:
        return _Plan(
            hidden=hidden,
            dtype=dtype,
            top_k=top_k,
            router_logits=router_logits,
            fold=False,
            gate_up_kernel=_gate_up_kernel(gu_fmt, None, None),
            gate_up_operands=gate_up_operands,
            gate_up_template=gate_up_template,
            gate_up_grid=(32, _GATE_UP_SIMDGROUPS * top_k * inter // rows, 1),
            gate_up_output=(top_k, inter),
            down_kernel=_down_kernel(d_fmt, None),
            down_operands=down_operands,
            down_template=down_template + [("NPART", top_k)],
            down_threadgroup=(32, top_k, 1),
            topk_kernel=_gate_up_topk_kernel(gu_fmt, None, None),
            topk_blocks=1 + top_k * inter // rows,
            topk_width=top_k * inter,
        )
    width, sgu_fmt, sd_fmt, g_fmt, shared_gate_up, shared_down = shared
    return _Plan(
        hidden=hidden,
        dtype=dtype,
        top_k=top_k,
        router_logits=router_logits,
        fold=True,
        gate_up_kernel=_gate_up_kernel(gu_fmt, sgu_fmt, g_fmt),
        gate_up_operands=gate_up_operands,
        gate_up_template=gate_up_template + [("NS", width)],
        gate_up_grid=(
            32,
            _GATE_UP_SIMDGROUPS * (1 + width // rows + top_k * inter // rows),
            1,
        ),
        gate_up_output=(top_k * inter + width + 1,),
        down_kernel=_down_kernel(d_fmt, sd_fmt),
        down_operands=down_operands,
        down_template=down_template + [("KS", width), ("NPART", top_k + 1)],
        down_threadgroup=(32, top_k + 1, 1),
        shared_gate_up_operands=shared_gate_up,
        shared_down_operands=shared_down,
        window_gate_up_kernel=_gate_up_window_kernel(gu_fmt, sgu_fmt, g_fmt),
        window_down_kernel=_down_window_kernel(d_fmt, sd_fmt),
        topk_kernel=_gate_up_topk_kernel(gu_fmt, sgu_fmt, g_fmt),
        topk_blocks=1 + width // rows + top_k * inter // rows,
        topk_width=top_k * inter + width + 1,
    )


def routed_decode_plan(block, x) -> _Plan | None:
    """The block's cached plan when ``x`` is one bf16 or fp16 token it can route."""
    if (
        _DISABLED
        or x.dtype not in (mx.bfloat16, mx.float16)
        or block.top_k not in TOP_KS
    ):
        return None
    hidden = x.shape[-1]
    if x.size != hidden:
        return None
    # Depth 2 keys the plan on the expert and shared-expert weight arrays.
    plan: _Plan | None = cached_per_module(
        block, "_omlx_routed_decode_plan", _build_plan, depth=2
    )
    if plan is None or plan.hidden != hidden or plan.dtype != x.dtype:
        return None
    return plan


def _down(plan: _Plan, h, indices, scores, shape, shared=None, gate=None):
    """The one-token down/combine launch over gate+up output ``h``."""
    if plan.fold:
        down_inputs = [
            h,
            *plan.down_operands,
            *plan.shared_down_operands,
            indices,
            scores,
        ]
    else:
        # The shared expert comes first in the inputs, so its launches are
        # encoded (and can run) before the router's.
        down_inputs = [shared, gate, h, *plan.down_operands, indices, scores]
    rps = _down_rows(1)
    return plan.down_kernel(
        inputs=down_inputs,
        template=plan.down_template + [("RPS", rps)],
        grid=(32, plan.down_threadgroup[1] * plan.hidden // rps, 1),
        threadgroup=plan.down_threadgroup,
        output_shapes=[shape],
        output_dtypes=[plan.dtype],
    )[0]


def _topk_folds(plan: _Plan, logits) -> bool:
    return (
        plan.topk_kernel is not None
        and logits.size // logits.shape[-1] <= _TOPK_FOLD_MAX_ROWS
        and softmax_topk_eligible(logits)
    )


def _gate_up_topk(plan: _Plan, x, logits):
    """Gate+up output, indices and scores of every row of ``x`` from its
    router ``logits`` (the rows' softmax + top-k run inside the launch)."""
    rows = x.size // plan.hidden
    return plan.topk_kernel(
        inputs=[x, *plan.gate_up_operands, logits, *plan.shared_gate_up_operands],
        template=plan.gate_up_template
        + [("NE", logits.shape[-1]), ("M", rows), ("YW", plan.topk_width)],
        grid=(32, _GATE_UP_SIMDGROUPS * plan.topk_blocks * rows, 1),
        threadgroup=(32, _GATE_UP_SIMDGROUPS, 1),
        output_shapes=[(rows, plan.topk_width), (rows, plan.top_k), (rows, plan.top_k)],
        output_dtypes=[plan.dtype, mx.uint32, plan.dtype],
    )


def routed_decode_logits(plan: _Plan, x, logits, shared=None, gate=None):
    """``routed_decode`` on the routing of one token's router ``logits``
    (``softmax_topk_row``'s), selected inside the gate+up launch."""
    h, indices, scores = _gate_up_topk(plan, x, logits)
    return _down(plan, h, indices, scores, x.shape, shared, gate)


# ---- verify window (rows 2..MAX_WINDOW_ROWS of a packed MTP/DFlash window): copied from oMLX
# qwen35_moe_routed_decode.py (8b153658), each row runs the one-token arithmetic on its own routing.

_GATE_UP_WINDOW_HEAD = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    float result[2 * RPS];
    const auto x_row = x + window_row * K;
    const auto rhs_row = rhs + window_row * TOPK;
    const auto y_row = y + window_row * (TOPK * NI + NS + 1);
    {
    const auto x = x_row;
    const auto rhs = rhs_row;
    const auto y = y_row;
"""

_DOWN_WINDOW_HEAD = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int window_row = int(tid.y) % M;
    const int out_row = int(tid.y) / M * RPS;
    const int slot = int(simd_gid);
    threadgroup T part[NPART * RPS];
    float result[RPS];
    const auto x_row = x + window_row * (TOPK * K + KS + 1);
    const auto rhs_row = rhs + window_row * TOPK;
    const auto scores_row = scores + window_row * TOPK;
    const auto y_row = y + window_row * N;
    {
    const auto x = x_row;
    const auto rhs = rhs_row;
    const auto scores = scores_row;
    const auto y = y_row;
"""


@cache
def _gate_up_window_kernel(routed: _Format, shared: _Format, gate: _Format):
    """The folded gate+up/SwiGLU launch for every row of a verify window."""
    header = (
        _COMMON
        + _format_header("rt", routed)
        + _format_header("st", shared)
        + _format_header("gt", gate)
    )
    return mx.fast.metal_kernel(
        name=(
            f"omlx_qwen35_moe_gate_up_window_{_name(routed)}"
            f"_shared_{_name(shared)}_gate_{_name(gate)}"
        ),
        input_names=[
            "x",
            "w",
            "scales",
            "biases",
            "uw",
            "us",
            "ub",
            "rhs",
            "sg_w",
            "sg_s",
            "sg_b",
            "su_w",
            "su_s",
            "su_b",
            "g_w",
            "g_s",
            "g_b",
        ],
        output_names=["y"],
        header=header,
        source=_GATE_UP_WINDOW_HEAD + _GATE_UP_SHARED + _GATE_UP_ROUTED + "    }\n",
    )


@cache
def _down_window_kernel(routed: _Format, shared: _Format):
    """The folded down/combine launch for every row of a verify window."""
    header = _COMMON + _format_header("rd", routed) + _format_header("sd", shared)
    tail = _DOWN_TAIL.replace(
        "SHARED_VALUE", "part[TOPK * RPS + int(simd_lid)]"
    ).replace("GATE_VALUE", "x[TOPK * K + KS]")
    return mx.fast.metal_kernel(
        name=f"omlx_qwen35_moe_down_combine_window_{_name(routed)}_shared_{_name(shared)}",
        input_names=[
            "x",
            "w",
            "scales",
            "biases",
            "sd_w",
            "sd_s",
            "sd_b",
            "rhs",
            "scores",
        ],
        output_names=["y"],
        header=header,
        source=_DOWN_WINDOW_HEAD + _DOWN_SHARED_ROWS + tail + "    }\n",
    )


def _window_down(plan: _Plan, h, indices, scores):
    rows = indices.shape[0]
    rps = _down_rows(rows)
    return plan.window_down_kernel(
        inputs=[h, *plan.down_operands, *plan.shared_down_operands, indices, scores],
        template=plan.down_template + [("RPS", rps), ("M", rows)],
        grid=(32, plan.down_threadgroup[1] * plan.hidden // rps * rows, 1),
        threadgroup=plan.down_threadgroup,
        output_shapes=[(rows, plan.hidden)],
        output_dtypes=[plan.dtype],
    )[0]


def routed_window(plan: _Plan, x, indices, scores):
    """``routed_decode`` for each row of ``x`` ([M, hidden], 2..M rows,
    ``indices`` / ``scores`` [M, top-k]) in the same two launches: row r
    runs the one-token arithmetic on its own routing. Needs a folded plan."""
    rows = x.shape[0]
    h = plan.window_gate_up_kernel(
        inputs=[x, *plan.gate_up_operands, indices, *plan.shared_gate_up_operands],
        template=plan.gate_up_template + [("M", rows)],
        grid=(32, plan.gate_up_grid[1] * rows, 1),
        threadgroup=(32, _GATE_UP_SIMDGROUPS, 1),
        output_shapes=[(rows, *plan.gate_up_output)],
        output_dtypes=[plan.dtype],
    )[0]
    return _window_down(plan, h, indices, scores)


def _window_routing(logits, top_k: int):
    """Top-k experts and renormalized scores of each row's router ``logits`` ([M, NE], bf16/fp16), with the
    one-token fused router's arithmetic (``omlx_router_topk``): MLX's precise softmax rounded to the logits dtype,
    the selection ordered by (rounded probability, expert index) so equal probabilities resolve to the highest
    index, and the selected probabilities summed in selection order in fp32 and renormalized."""
    ne = logits.shape[-1]
    probs = mx.softmax(logits, axis=-1, precise=True).astype(mx.float32)
    # a bf16/fp16 probability in [0, 1] orders like its fp32 bits shifted right by 13 (the low bits are zero);
    # (bits, expert) packed in one uint32 key is unique, so the sort is the per-row launch's selection order
    key = (mx.view(probs, mx.uint32) >> 13) * ne + mx.arange(ne, dtype=mx.uint32)
    order = mx.argsort(key, axis=-1)[..., ::-1][..., :top_k]
    picks = order.astype(mx.uint32)
    vals = mx.take_along_axis(probs, order, axis=-1)
    total = vals[..., 0]
    for j in range(1, top_k):
        total = total + vals[..., j]
    scores = vals * (1.0 / total)[..., None]
    return picks, scores.astype(logits.dtype)


def verify_window_plan(block, x) -> _Plan | None:
    """The block's folded plan when ``x`` is a verify window of 2..MOE_WINDOW_MAX_ROWS bf16/fp16 rows it can route."""
    if (
        _DISABLED
        or x.dtype not in (mx.bfloat16, mx.float16)
        or block.top_k not in TOP_KS
    ):
        return None
    hidden = x.shape[-1]
    rows = x.size // hidden
    if not 2 <= rows <= MOE_WINDOW_MAX_ROWS or x.size != rows * hidden:
        return None
    plan: _Plan | None = cached_per_module(
        block, "_omlx_routed_decode_plan", _build_plan, depth=2
    )
    if plan is None or plan.hidden != hidden or plan.dtype != x.dtype or not plan.fold:
        return None
    if plan.window_gate_up_kernel is None or plan.router_logits is None:
        return None
    return plan


def verify_moe(block, x):
    """The routed MoE output of a verify window ``x`` (rows 2..8, shape [rows, hidden]), shared expert and its
    gate folded in, in three launches: router gemv, window gate+up, window down/combine. Returns [rows, hidden]
    or None (fallback counted) when the block is outside the window layout. Reads the split gate/up tensors in place."""
    kind = "qwen4_omlx_moe_window"
    try:
        plan = verify_window_plan(block, x)
        if plan is None:
            return _decline(
                kind,
                "block or window outside the routed-window layout: "
                + blocker_of(block),
            )
        logits = plan.router_logits(x)
        if plan.topk_kernel is not None and softmax_topk_eligible(logits):
            # routing inside the gate+up launch: each row gets the one-token decode's routing arithmetic, so a row's
            # output does not depend on how many rows share the launch
            h, indices, scores = _gate_up_topk(plan, x, logits)
            y = _window_down(plan, h, indices, scores)
        else:
            indices, scores = _window_routing(logits, plan.top_k)
            y = routed_window(plan, x, indices, scores)
        engagement.count("qwen4_omlx_moe_window")
        COUNTERS.window_moe(int(x.size // x.shape[-1]))
        return y
    except Exception as exc:  # noqa: BLE001 - optional native path, fails closed
        _disable()
        return _decline(kind, f"window launch failed, disabled for the process: {exc}")


# ---------------------------------------------------------------- Yunshu wrappers


def enabled() -> bool:
    """Whether the oMLX decode path is requested (YUNSHU_QWEN4_OMLX_DECODE, on by default)."""
    value = _ENABLED
    if value is None:
        value = bool(settings.get("YUNSHU_QWEN4_OMLX_DECODE"))
    return value and not _DISABLED


def refresh_enabled() -> None:
    """Read the flag once for the forward pass about to run (enabled() is asked 40+ times a step, 4 us each)."""
    global _ENABLED
    _ENABLED = bool(settings.get("YUNSHU_QWEN4_OMLX_DECODE"))


def _decline(kind: str, detail: str):
    fallbacks.record(kind, detail)
    COUNTERS.decline(kind, detail)
    return None


class _HcPlan(NamedTuple):
    """Everything about one hyper-connection's decode launches that does not change between steps (per module,
    dtype, rows and whether a pending write is fused): the checked layout, kernels, static operands and
    launch geometry. Built once; a step only reshapes, gathers the write operands and launches."""

    hc: int
    hidden: int
    width: int
    rows: int
    inject: bool
    nd_kernel: Any
    nd_static: list
    nd_launch: dict
    nd_shapes: list
    nd_types: list
    up_kernel: Any
    up_static: list
    up_launch: dict
    signature: tuple


def _build_hc_plan(module, dtype, rows: int, has_write: bool):
    """(plan, None), or (None, decline reason) when the layout or rows are outside the v2 kernels."""
    hc = int(module.hc_count)
    hidden = int(module.hc_norm.weight.shape[0]) // hc
    lowrank = int(module["input_mix_weight_down"].weight.shape[0])
    width = hc * hidden
    down, up = module["input_mix_weight_down"], module["input_mix_weight_up"]
    inject = module.get("block_inject_weight")
    blocker = (
        _hc_blocker(down, dtype)
        or _hc_blocker(up, dtype)
        or ("" if inject is None else _hc_blocker(inject, dtype))
    )
    if blocker:
        return None, f"projection not in the hc_fused layout: {blocker}"
    if not decode_hc_eligible(rows, hc, hidden, lowrank, up.bits, inject is not None):
        return None, f"rows={rows} outside the v2 decode geometry"
    tensors = inject if inject is not None else down
    static = [
        module["hc_norm"]["weight"],
        _eps_array(module),
        down["weight"],
        down["scales"],
        down["biases"],
        tensors["weight"],
        tensors["scales"],
        tensors["biases"],
    ]
    names = [
        "w",
        "eps",
        "down_w",
        "down_s",
        "down_b",
        "inject_w",
        "inject_s",
        "inject_b",
    ]
    rps = _down_rps(rows)
    nd_launch = dict(
        template=[
            ("T", dtype),
            ("BITS_D", down.bits),
            ("BITS_I", tensors.bits),
            ("GS_D", down.group_size),
            ("GS_I", tensors.group_size),
            ("K", width),
            ("H", hidden),
            ("R", lowrank),
            ("HC", hc),
            ("INJ", 1 if inject is not None else 0),
            ("RPS", rps),
        ],
        grid=(256, hc * _down_row_groups(lowrank, inject is not None, rps), rows),
        threadgroup=(256, 1, 1),
    )
    shapes = [(rows, width), (rows, hc, lowrank + hc)]
    types = [dtype, mx.float32]
    if has_write:
        nd_kernel = _hc_kernel(
            "omlx_qwen4_hc_decode_write_norm_down",
            ["x", "branch", "gate", *names],
            ["y_out", "xn", "parts"],
            _NDNW_SOURCE,
            header=_HC_V2_HEADER,
        )
        shapes = [(rows, width), *shapes]
        types = [dtype, *types]
    else:
        nd_kernel = _hc_kernel(
            "omlx_qwen4_hc_decode_norm_down",
            ["x", *names],
            ["xn", "parts"],
            _NDN_SOURCE,
            header=_HC_V2_HEADER,
        )
    chunks = _up_chunks(up.bits, lowrank)
    threads = chunks * (_V2_UP_THREADS // chunks)
    outputs = _up_outputs(rows)
    up_launch = dict(
        template=[
            ("T", dtype),
            ("BITS_U", up.bits),
            ("GS_U", up.group_size),
            ("K", hc * hidden),
            ("R", lowrank),
            ("HC", hc),
            ("H", hidden),
            ("INJ", int(inject is not None)),
            ("NO", outputs),
            ("TGS", threads),
        ],
        grid=(threads, hc * hidden // outputs, rows),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, hidden), (rows, hc)],
        output_dtypes=[dtype, dtype],
    )
    up_kernel = _hc_kernel(
        "omlx_qwen4_hc_decode_up",
        ["xn", "parts", "up_w", "up_s", "up_b"],
        ["mixed", "inj"],
        _U2_SOURCE,
        header=_HC_V2_HEADER,
    )
    signature = (
        dtype,
        hc,
        hidden,
        lowrank,
        rows,
        down.bits,
        up.bits,
        inject.bits if inject is not None else None,
        down.group_size,
        up.group_size,
        inject.group_size if inject is not None else None,
        has_write,
    )
    return (
        _HcPlan(
            hc,
            hidden,
            width,
            rows,
            inject is not None,
            nd_kernel,
            static,
            nd_launch,
            shapes,
            types,
            up_kernel,
            [up["weight"], up["scales"], up["biases"]],
            up_launch,
            signature,
        ),
        None,
    )


def _hc_plan(module, dtype, rows: int, has_write: bool):
    """The module's cached ``_build_hc_plan`` result for (dtype, rows, has_write); the module's weights are fixed after load."""
    plans = module.__dict__.get("_omlx_hc_plans")
    if plans is None:
        plans = {}
        # nn.Module.__setattr__ would file a dict under the module's parameter tree (and never reach __dict__,
        # so every call rebuilt the plan: 79 rebuilds a step)
        module.__dict__["_omlx_hc_plans"] = plans
    key = (dtype, rows, has_write)
    got = plans.get(key)
    if got is None:
        got = _build_hc_plan(module, dtype, rows, has_write)
        plans[key] = got
    return got


def decode_hc(module, hyper_input, write=None, *, draft=False):
    """One Qwen4 hyper-connection on the two-launch decode kernels (hc_fused.fused_forward's
    v2 branch, nothing else).

    ``module`` is a Qwen4ExpGatedResidual-shaped object: ``hc_count``, ``hidden_size``,
    ``hc_lowrank``, ``hc_norm`` (weight, eps), and the quantized ``input_mix_weight_down`` /
    ``input_mix_weight_up`` and optional ``block_inject_weight``. ``hyper_input`` is
    [batch, seq, hc * hidden] bf16/fp16. ``write`` is an optional pending ``(branch, gate)``
    residual write applied inside the norm launch.

    Returns the same convention as hc_fused.fused_forward: ``mixed`` (batch, seq, hidden);
    ``(mixed, written_input)`` when ``write`` is given; ``(mixed, written_input, injection)``
    when the module has inject weights. Returns None, with a fallback counted, when the
    rows / dtype / layout / quantization are outside the v2 kernels or a launch fails.

    The layout checks, kernels, static operands and launch geometry are cached per module
    (``_hc_plan``); a call does only the shape check, the write operands and the two launches.
    """
    global _FAILURE_LOGGED
    kind = "qwen4_omlx_hc"
    try:
        dtype = hyper_input.dtype
        if not (
            isinstance(hyper_input, mx.array)
            and hyper_input.ndim == 3
            and dtype in _DTYPES
        ):
            return _decline(kind, "input is not a 3-D bf16/fp16 array")
        batch, seq, width_in = hyper_input.shape
        rows = batch * seq
        plan, why = _hc_plan(module, dtype, rows, write is not None)
        if plan is None:
            return _decline(kind, why)
        if width_in != plan.width:
            return _decline(kind, f"input width {width_in} != hc*hidden {plan.width}")
        flat = hyper_input.reshape(rows, plan.width)
        if write is None:
            normed, parts = plan.nd_kernel(
                inputs=[flat, *plan.nd_static],
                output_shapes=plan.nd_shapes,
                output_dtypes=plan.nd_types,
                **plan.nd_launch,
            )
            written = None
        else:
            operands = _write_operands(hyper_input, write, plan.hidden, plan.hc)
            if operands is None:
                return _decline(
                    kind, "pending write is not a same-dtype (branch, gate) pair"
                )
            written, normed, parts = plan.nd_kernel(
                inputs=[flat, *operands, *plan.nd_static],
                output_shapes=plan.nd_shapes,
                output_dtypes=plan.nd_types,
                **plan.nd_launch,
            )
        mixed, injection = plan.up_kernel(
            inputs=[normed, parts, *plan.up_static], **plan.up_launch
        )
        if written is not None:
            hyper_input = written.reshape(hyper_input.shape)
        if plan.signature not in _VALIDATED:
            # Metal compilation is lazy: validate each specialization once.
            if not plan.inject:
                mx.eval(mixed)
            else:
                mx.eval(mixed, injection)
            _VALIDATED.add(plan.signature)
        mixed = mixed.reshape(batch, seq, plan.hidden)
        engagement.count("qwen4_omlx_hc")
        if draft:
            COUNTERS.hc_draft_call()
        else:
            COUNTERS.hc(rows)
        if not plan.inject:
            return mixed if write is None else (mixed, hyper_input)
        return mixed, hyper_input, injection.reshape(batch, seq, plan.hc)
    except Exception as exc:  # noqa: BLE001 - optional native path, fails closed
        if not _FAILURE_LOGGED:
            _FAILURE_LOGGED = True
            logger.warning(
                "Qwen4 oMLX HC decode failed closed; using the canonical path: %s", exc
            )
        return _decline(kind, f"launch failed: {exc}")


def decode_moe(block, x):
    """The routed MoE output of one decode token (``x`` holds one hidden row), shared expert and
    its sigmoid gate folded in, in two launches after the router gemv: gate+up with the router
    softmax + top-k inside it, then the down/combine launch. Returns an array shaped like ``x``,
    or None (fallback counted) when the block is outside the oMLX layout: the gate+up/down
    quantization, top_k in (8, 10), a plain nn.Linear router, a foldable shared expert, or
    more than _TOPK_FOLD_MAX_ROWS routing rows.

    Reads the model's split ``gate_proj`` / ``up_proj`` in place (no restack, no extra memory).
    """
    kind = "qwen4_omlx_moe"
    try:
        plan = routed_decode_plan(block, x)
        if plan is None:
            return _decline(
                kind,
                "block or token outside the routed-decode layout: "
                f"{blocker_of(block) or 'dtype / top_k / hidden size gate (routed_decode_plan)'}",
            )
        if not plan.fold or plan.router_logits is None:
            return _decline(
                kind,
                "shared expert/gate not foldable or router not a plain Linear: "
                + _fold_blockers(block),
            )
        logits = plan.router_logits(x)
        if not _topk_folds(plan, logits):
            return _decline(kind, "router top-k not foldable for these rows")
        y = routed_decode_logits(plan, x, logits)
        engagement.count("qwen4_omlx_moe")
        COUNTERS.moe_one_row()
        return y
    except Exception as exc:  # noqa: BLE001 - optional native path, fails closed
        _disable()
        return _decline(kind, f"launch failed, disabled for the process: {exc}")


def _disable() -> None:
    global _DISABLED
    _DISABLED = True


def _affine_pair_ok(gate, up) -> bool:
    if not ("scales" in gate and "scales" in up):
        return False  # only quantized expert projections are fused
    if (
        getattr(gate, "group_size", None),
        getattr(gate, "bits", None),
        getattr(gate, "mode", "affine"),
    ) != (
        getattr(up, "group_size", None),
        getattr(up, "bits", None),
        getattr(up, "mode", "affine"),
    ):
        return False
    if ("biases" in gate) != ("biases" in up) or ("bias" in gate) != ("bias" in up):
        return False
    return bool(
        gate["weight"].shape == up["weight"].shape
        and gate["weight"].dtype == up["weight"].dtype
    )


__all__ = [
    "decode_hc",
    "decode_hc_eligible",
    "decode_moe",
    "enabled",
]
