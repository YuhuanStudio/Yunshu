"""Candidate rewrites of ``qsa_fused_select``'s block-selection kernel (research; see select_variants.py).

Same contract as ``select_blocks``: raw fp32 scores ``[B, heads, T, blocks]``, per-row complete counts ``[B, T]``; picks
``[B, T, top_k]`` int32 ascending with -1 first; among equal scores at the cut the higher block index wins.
"""

import mlx.core as mx

from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as fs

# vec4: the same single-threadgroup radix select, but the passes over the score vector read float4 (4x fewer dependent
# loads per thread) and the first phase issues four independent loads per head before using them.
_VEC4_SOURCE = """
  const uint tid = thread_position_in_threadgroup.x;
  const int row = int(threadgroup_position_in_grid.x);
  const int HI = int(S_shape[1]);
  const int T = int(S_shape[2]);
  const int nb = int(S_shape[3]);
  const int nbp = (nb + 3) & ~3;
  const int nb4 = nbp >> 2;
  const int bi = row / T;
  const int ti = row - bi * T;
  const int comp = complete[row];
  const float inv = scale[0];
  threadgroup atomic_uint hist[256];
  threadgroup int sums[32];
  threadgroup uint sh_bin;
  threadgroup uint sh_need;

  device float* vals = V + long(row) * nbp;
  device const float* Sbase = S + ((long(bi) * HI) * T + ti) * nb;
  const long hstride = long(T) * nb;
  for (int j0 = int(tid); j0 < nbp; j0 += 4096) {
    float v[4];
    for (int u = 0; u < 4; u++) {
      const int j = j0 + u * 1024;
      float acc = 0.0f;
      if (j < comp) {
        for (int h = 0; h < HI; h++) acc += metal::max(Sbase[h * hstride + j], 0.0f);
        acc = acc / inv;
        if (acc == 0.0f) acc = 0.0f;
        v[u] = acc;
      } else {
        v[u] = -INFINITY;
      }
    }
    for (int u = 0; u < 4; u++) {
      const int j = j0 + u * 1024;
      if (j < nbp) vals[j] = v[u];
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  device const float4* vals4 = (device const float4*)vals;

  uint need = uint(min(TOPK, nb));
  uint prefix = 0u, mask = 0u;
  for (int pass = 0; pass < 4; pass++) {
    const int shift = 24 - 8 * pass;
    if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = int(tid); q < nb4; q += 1024) {
      const float4 v4 = vals4[q];
      for (int c = 0; c < 4; c++) {
        const uint key = order_key(v4[c]);
        if ((key & mask) == prefix)
          atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint cum = 0;
      int b = 255;
      for (; b > 0; b--) {
        uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (cum + c >= need) break;
        cum += c;
      }
      sh_bin = uint(b);
      sh_need = need - cum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= (sh_bin << shift);
    mask |= (255u << shift);
    need = sh_need;
  }

  const int chunk = ((nb4 + 1023) / 1024) * 4;
  const int lo = min(int(tid) * chunk, nbp);
  const int hi = min(lo + chunk, nbp);
  int ceq = 0;
  for (int j = lo; j < hi; j += 4) {
    const float4 v4 = vals4[j >> 2];
    for (int c = 0; c < 4; c++) ceq += (order_key(v4[c]) == prefix && j + c < nb) ? 1 : 0;
  }
  int total_eq;
  int excl_eq = tg_exclusive_scan(ceq, sums, tid, total_eq);
  const int above_eq = total_eq - (excl_eq + ceq);

  int cvs = 0, seen = 0;
  for (int j = lo; j < hi; j += 4) {
    const float4 v4 = vals4[j >> 2];
    for (int c = 0; c < 4; c++) {
      if (j + c >= nb) break;
      const uint key = order_key(v4[c]);
      bool take = key > prefix;
      if (key == prefix) {
        take = uint(above_eq + (ceq - seen - 1)) < need;
        seen++;
      }
      if (take && j + c < comp) cvs++;
    }
  }
  int total_v;
  int excl_v = tg_exclusive_scan(cvs, sums, tid, total_v);
  const int m = TOPK - total_v;
  device int* o = out + long(row) * TOPK;
  for (int i = int(tid); i < m; i += 1024) o[i] = -1;
  int pos = m + excl_v;
  seen = 0;
  for (int j = lo; j < hi; j += 4) {
    const float4 v4 = vals4[j >> 2];
    for (int c = 0; c < 4; c++) {
      if (j + c >= nb) break;
      const uint key = order_key(v4[c]);
      bool take = key > prefix;
      if (key == prefix) {
        take = uint(above_eq + (ceq - seen - 1)) < need;
        seen++;
      }
      if (take && j + c < comp) o[pos++] = j + c;
    }
  }
"""

_KERNELS: dict = {}


def vec4(raw, complete, top_k, divisor):
    batch, heads, rows, blocks = (int(n) for n in raw.shape)
    kernel = _KERNELS.get(("vec4", top_k))
    if kernel is None:
        kernel = _KERNELS[("vec4", top_k)] = mx.fast.metal_kernel(
            name=f"qsa_select_vec4_k{top_k}",
            input_names=["S", "complete", "scale"],
            output_names=["out", "V"],
            source=_VEC4_SOURCE.replace("TOPK", str(int(top_k))),
            header=fs._HEADER,
        )
    padded = (blocks + 3) & ~3
    scale = mx.array([divisor], dtype=mx.float32)
    return kernel(
        inputs=[raw, mx.contiguous(complete.astype(mx.int32).reshape(-1)), scale],
        grid=(1024 * batch * rows, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(batch * rows * top_k,), (batch * rows * padded,)],
        output_dtypes=[mx.int32, mx.float32],
    )[0].reshape(batch, rows, top_k)


def split(raw, complete, top_k, divisor):
    from yunshu_engine.arch.qwen4.kernels import qsa_split_select as ss

    scale = mx.array([divisor], dtype=mx.float32)
    return ss.select_blocks_split(raw, complete, scale, top_k)


def _ng(n):
    def run(raw, complete, top_k, divisor):
        from yunshu_engine.arch.qwen4.kernels import qsa_split_select as ss

        ss.NG = n
        try:
            return split(raw, complete, top_k, divisor)
        finally:
            ss.NG = 32

    return run


VARIANTS = {"vec4": vec4, "split": split, "split16": _ng(16), "split64": _ng(64)}
