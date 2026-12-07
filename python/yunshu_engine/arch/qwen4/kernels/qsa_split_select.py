"""Block selection of the QSA indexer for few query rows (decode, verify windows) on many threadgroups per row.

``qsa_fused_select.select_blocks`` runs one threadgroup per query row. A decode step has one row, so the whole selection
ran on one GPU core: about 85 elements per thread at 128K tokens, ten dependent device-load loops, latency bound and
proportional to the block count (0.4 ms per QSA layer at 87K blocks, the whole long-context decode growth). Here the
blocks of a row are split over ``NG`` threadgroups and the selection is five launches:

1. scores: each threadgroup scores its slice (sum over heads of relu, divided, ordered key) and histograms the top 11 bits;
2. every threadgroup adds the ``NG`` partial histograms, finds the cut bin (the first bin from the top whose cumulative count
   reaches the remaining need), and histograms the next 11 bits of the keys under the cut prefix;
3. the same for the next 11 bits; 4. the last 10 bits give the full cut key and each slice counts its keys above / equal to it;
5. each threadgroup turns the slice counts into its first output position and writes its picks in index order.

Same contract and result as ``select_blocks`` (same cut key, equal keys at the cut taken from the highest index down, output
ascending with -1 first): the picked set is determined by the scores alone, so the result is identical, not approximate.
"""

from __future__ import annotations

from typing import Any, cast

import mlx.core as mx

NG = 32  # threadgroups per row
TGS = 256  # threads per threadgroup
MAX_ROWS = 8  # more rows than this keep every row on its own threadgroup already: the one-threadgroup kernel serves them
MIN_BLOCKS = (
    4096  # below this the five launches cost more than one threadgroup's latency
)

_HEADER = """
#include <metal_simdgroup>
#include <metal_atomic>
using namespace metal;

inline int tg_scan8(int x, threadgroup int* sums, uint tid, thread int& total) {
  int local = simd_prefix_exclusive_sum(x);
  uint sg = tid / 32, lane = tid % 32;
  int sgtotal = simd_sum(x);
  if (lane == 0) sums[sg] = sgtotal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int base = 0;
  total = 0;
  for (uint i = 0; i < 8; i++) {
    int s = sums[i];
    if (i < sg) base += s;
    total += s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return base + local;
}

inline uint order_key(float v) {
  uint u = as_type<uint>(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
"""

# the slice of blocks a threadgroup owns, and the row
_PRE = """
  const uint tid = thread_position_in_threadgroup.x;
  const int g = int(threadgroup_position_in_grid.x);
  const int row = int(threadgroup_position_in_grid.y);
  const int NB = NBEXPR;
  const int chunk = (NB + NG - 1) / NG;
  const int lo = min(g * chunk, NB);
  const int hi = min(lo + chunk, NB);
  auto keys_row = KEYS + long(row) * NB;
  threadgroup atomic_uint hist[2048];
  threadgroup int sums[8];
  threadgroup uint sh_bin;
  threadgroup uint sh_need;
"""

# find the cut bin of the NG partial histograms HP (bins x NG) under the remaining need `need_in`
_CUT = """
  {
    uint cnt[BPT];
    uint tsum = 0;
    device const uint* hp = HP + long(row) * NG * NBINS;
    for (int bin = int(tid); bin < NBINS; bin += TGS) {
      uint c = 0;
      for (int q = 0; q < NG; q++) c += hp[q * NBINS + bin];
      atomic_store_explicit(&hist[bin], c, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < BPT; i++) {
      const int bin = NBINS - 1 - int(tid) * BPT - i;
      uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
      cnt[i] = c;
      tsum += c;
    }
    int tot;
    uint cum = uint(tg_scan8(int(tsum), sums, tid, tot));
    for (int i = 0; i < BPT; i++) {
      const int bin = NBINS - 1 - int(tid) * BPT - i;
      if (cum < need_in && cum + cnt[i] >= need_in) {
        sh_bin = uint(bin);
        sh_need = need_in - cum;
      }
      cum += cnt[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""

_SCORE = (
    _PRE
    + """
  const int HI = int(S_shape[1]);
  const int T = int(S_shape[2]);
  const int bi = row / T;
  const int ti = row - bi * T;
  const int comp = complete[row];
  const float inv = scale[0];
  for (int i = int(tid); i < 2048; i += TGS) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = lo + int(tid); j < hi; j += TGS) {
    float v = -INFINITY;
    if (j < comp) {
      float acc = 0.0f;
      for (int h = 0; h < HI; h++) {
        float s = S[((long(bi) * HI + h) * T + ti) * NB + j];
        acc += metal::max(s, 0.0f);
      }
      v = acc / inv;
      if (v == 0.0f) v = 0.0f;
    }
    const uint key = order_key(v);
    keys_row[j] = key;
    atomic_fetch_add_explicit(&hist[key >> 21], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(tid); i < 2048; i += TGS)
    H[(long(row) * NG + g) * 2048 + i] = atomic_load_explicit(&hist[i], memory_order_relaxed);
"""
)

# stage 2: cut the top 11 bits (need = min(TOPK, NB)), histogram bits 20..10
_STAGE2 = (
    _PRE
    + """
  const uint need_in = uint(min(TOPK, NB));
  device const uint* HP = H1;
  const int NBINS_ = 2048;
"""
    + _CUT.replace("NBINS", "2048").replace("BPT", "8")
    + """
  const uint prefix = sh_bin;
  if (g == 0 && tid == 0) { ST[row * 2] = prefix; ST[row * 2 + 1] = sh_need; }
  for (int i = int(tid); i < 2048; i += TGS) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = lo + int(tid); j < hi; j += TGS) {
    const uint key = keys_row[j];
    if ((key >> 21) == prefix) atomic_fetch_add_explicit(&hist[(key >> 10) & 2047u], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(tid); i < 2048; i += TGS)
    H[(long(row) * NG + g) * 2048 + i] = atomic_load_explicit(&hist[i], memory_order_relaxed);
"""
)

# stage 3: cut bits 20..10, histogram the low 10 bits
_STAGE3 = (
    _PRE
    + """
  const uint prev_prefix = STIN[row * 2];
  const uint need_in = STIN[row * 2 + 1];
  device const uint* HP = H2;
"""
    + _CUT.replace("NBINS", "2048").replace("BPT", "8")
    + """
  const uint prefix = (prev_prefix << 11) | sh_bin;
  if (g == 0 && tid == 0) { ST[row * 2] = prefix; ST[row * 2 + 1] = sh_need; }
  for (int i = int(tid); i < 2048; i += TGS) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = lo + int(tid); j < hi; j += TGS) {
    const uint key = keys_row[j];
    if ((key >> 10) == prefix) atomic_fetch_add_explicit(&hist[key & 1023u], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(tid); i < 1024; i += TGS)
    H[(long(row) * NG + g) * 1024 + i] = atomic_load_explicit(&hist[i], memory_order_relaxed);
"""
)

# stage 4: cut the low 10 bits, count the keys above / equal to the cut key in each slice
_STAGE4 = (
    _PRE
    + """
  const uint prev_prefix = STIN[row * 2];
  const uint need_in = STIN[row * 2 + 1];
  device const uint* HP = H3;
"""
    + _CUT.replace("NBINS", "1024").replace("BPT", "4")
    + """
  const uint prefix = (prev_prefix << 10) | sh_bin;
  if (g == 0 && tid == 0) { ST[row * 2] = prefix; ST[row * 2 + 1] = sh_need; }
  int cgt = 0, ceq = 0;
  for (int j = lo + int(tid); j < hi; j += TGS) {
    const uint key = keys_row[j];
    cgt += (key > prefix) ? 1 : 0;
    ceq += (key == prefix) ? 1 : 0;
  }
  int t1, t2;
  int sgt = simd_sum(cgt), seq = simd_sum(ceq);
  if (tid % 32 == 0) { sums[tid / 32] = sgt; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) { int s = 0; for (int i = 0; i < 8; i++) s += sums[i]; CNT[(row * NG + g) * 2] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid % 32 == 0) { sums[tid / 32] = seq; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) { int s = 0; for (int i = 0; i < 8; i++) s += sums[i]; CNT[(row * NG + g) * 2 + 1] = s; }
"""
)

# stage 5: ordered compaction
_STAGE5 = (
    _PRE
    + """
  const uint prefix = STIN[row * 2];
  const int need = int(STIN[row * 2 + 1]);
  const int comp = complete[row];
  threadgroup int sh_eq_above, sh_pos0, sh_m;
  if (tid == 0) {
    int run = 0;           // equal keys in the slices above
    int eq_above_me = 0, take_me = 0;
    int v_before = 0, v_total = 0;
    const bool finite = prefix != 0x007FFFFFu;  // a key of -inf is never a pick
    // slices from the top: equal keys are taken from the highest index down
    int eq_above[NG];
    for (int q = NG - 1; q >= 0; q--) {
      eq_above[q] = run;
      run += CNT[(row * NG + q) * 2 + 1];
    }
    for (int q = 0; q < NG; q++) {
      const int eq = CNT[(row * NG + q) * 2 + 1];
      const int take = min(max(need - eq_above[q], 0), eq);
      const int v = CNT[(row * NG + q) * 2] + (finite ? take : 0);
      if (q == g) { v_before = v_total; eq_above_me = eq_above[q]; take_me = take; }
      v_total += v;
    }
    sh_eq_above = eq_above_me;
    sh_m = TOPK - v_total;
    sh_pos0 = TOPK - v_total + v_before;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int m = sh_m;
  device int* o = out + long(row) * TOPK;
  for (int i = g * TGS + int(tid); i < m; i += NG * TGS) o[i] = -1;

  const int sub = (hi - lo + TGS - 1) / TGS;
  const int tlo = min(lo + int(tid) * sub, hi);
  const int thi = min(tlo + sub, hi);
  int ceq = 0;
  for (int j = tlo; j < thi; j++) ceq += (keys_row[j] == prefix) ? 1 : 0;
  int total_eq;
  int excl_eq = tg_scan8(ceq, sums, tid, total_eq);
  const int above_eq = sh_eq_above + total_eq - (excl_eq + ceq);
  int cvs = 0, seen = 0;
  for (int j = tlo; j < thi; j++) {
    const uint key = keys_row[j];
    bool take = key > prefix;
    if (key == prefix) {
      take = (above_eq + (ceq - seen - 1)) < need;
      seen++;
    }
    if (take && j < comp) cvs++;
  }
  int total_v;
  int excl_v = tg_scan8(cvs, sums, tid, total_v);
  int pos = sh_pos0 + excl_v;
  seen = 0;
  for (int j = tlo; j < thi; j++) {
    const uint key = keys_row[j];
    bool take = key > prefix;
    if (key == prefix) {
      take = (above_eq + (ceq - seen - 1)) < need;
      seen++;
    }
    if (take && j < comp) o[pos++] = j;
  }
"""
)

_KERNELS: dict[Any, Any] = {}


def _source(text: str, top_k: int, stage: str) -> str:
    # identifiers first, so NG / TGS / TOPK / NBV never clobber a longer name
    return (
        text.replace(
            "NBEXPR", "int(S_shape[3])" if stage == "score" else "int(KEYS_shape[1])"
        )
        .replace("TOPK", str(top_k))
        .replace("TGS", str(TGS))
        .replace("NG", str(NG))
    )


def _kernel(stage: str, top_k: int, blocks: int) -> Any:
    key = (stage, top_k, NG, TGS)
    kernel = _KERNELS.get(key)
    if kernel is None:
        text, inputs, outputs = {
            "score": (_SCORE, ["S", "complete", "scale"], ["KEYS", "H"]),
            "s2": (_STAGE2, ["KEYS", "H1"], ["ST", "H"]),
            "s3": (_STAGE3, ["KEYS", "H2", "STIN"], ["ST", "H"]),
            "s4": (_STAGE4, ["KEYS", "H3", "STIN"], ["ST", "CNT"]),
            "s5": (_STAGE5, ["KEYS", "CNT", "STIN", "complete"], ["out"]),
        }[stage]
        kernel = _KERNELS[key] = mx.fast.metal_kernel(
            name=f"yunshu_qsa_split_{stage}_k{top_k}_g{NG}",
            input_names=inputs,
            output_names=outputs,
            source=_source(text, top_k, stage),
            header=_HEADER.replace("NG", str(NG)),
        )
    return kernel


def few_rows(rows: int, blocks: int) -> bool:
    return rows <= MAX_ROWS and blocks >= MIN_BLOCKS


def select_blocks_split(
    raw: mx.array,
    complete: mx.array,
    scale: mx.array,
    top_k: int,
) -> mx.array:
    """The picks of ``qsa_fused_select.select_blocks`` (``[B, T, top_k]`` int32, ascending, -1 first) on ``NG``
    threadgroups per row; ``scale`` is the one-element fp32 divisor array."""
    batch, _, rows, blocks = (int(n) for n in raw.shape)
    n = batch * rows
    grid = (NG * TGS, n, 1)
    tg = (TGS, 1, 1)
    comp = mx.contiguous(complete.astype(mx.int32).reshape(-1))
    keys, h1 = _kernel("score", top_k, blocks)(
        inputs=[raw, comp, scale],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(n, blocks), (n * NG * 2048,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    st2, h2 = _kernel("s2", top_k, blocks)(
        inputs=[keys, h1],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(n * 2,), (n * NG * 2048,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    st3, h3 = _kernel("s3", top_k, blocks)(
        inputs=[keys, h2, st2],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(n * 2,), (n * NG * 1024,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    st4, cnt = _kernel("s4", top_k, blocks)(
        inputs=[keys, h3, st3],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(n * 2,), (n * NG * 2,)],
        output_dtypes=[mx.uint32, mx.int32],
    )
    out = _kernel("s5", top_k, blocks)(
        inputs=[keys, cnt, st4, comp],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(n * top_k,)],
        output_dtypes=[mx.int32],
    )[0]
    return cast(mx.array, out.reshape(batch, rows, top_k))
