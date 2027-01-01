"""Independent exact GatedDeltaNet for the KLD reference arm (PM-KLDREF-INHERIT).

The reference arm used to run the base tree's own GDN (a chunked kernel whose g/beta were bf16): a base bug was inherited by the
reference, so a correct candidate looked wrong. This is the recurrence written out per token in fp32 from the model's raw gate
inputs (a, b, A_log, dt_bias), with no kernel and no chunking, so it depends on neither the base nor the candidate tree.
``xp`` is the array module (the MLX core in the server, numpy in the unit tests)."""

from __future__ import annotations

import sys


def exact_g_beta(xp, a, b, A_log, dt_bias):
    """g = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b), all in fp32."""
    f = xp.float32
    x = a.astype(f) + dt_bias.astype(f)
    softplus = xp.logaddexp(x, xp.zeros_like(x))
    g = xp.exp(-xp.exp(A_log.astype(f)) * softplus)
    return g, 1.0 / (1.0 + xp.exp(-b.astype(f)))


def exact_recurrence(xp, q, k, v, g, beta, state=None, mask=None, sync=None, every=64):
    """q, k [B,T,Hk,Dk]; v [B,T,Hv,Dv]; g [B,T,Hv] (or [B,T,Hv,Dk]); beta [B,T,Hv]; state [B,Hv,Dv,Dk].
    Returns (y fp32 [B,T,Hv,Dv], state fp32), one token at a time; ``sync(state)`` runs every ``every`` tokens so a lazy graph stays bounded."""
    f = xp.float32
    q, k, v, g, beta = (t.astype(f) for t in (q, k, v, g, beta))
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    if Hv // Hk > 1:
        q, k = xp.repeat(q, Hv // Hk, -2), xp.repeat(k, Hv // Hk, -2)
    state = xp.zeros((B, Hv, Dv, Dk), dtype=f) if state is None else state.astype(f)
    ys = []
    for t in range(T):
        decay = g[:, t][..., None, None] if g.ndim == 3 else g[:, t][..., None, :]
        s = state * decay
        kt, qt = k[:, t], q[:, t]
        delta = (v[:, t] - (s * kt[..., None, :]).sum(axis=-1)) * beta[:, t][..., None]
        s = s + kt[..., None, :] * delta[..., None]
        ys.append((s * qt[..., None, :]).sum(axis=-1))
        if mask is not None:
            s = xp.where(mask[:, t][:, None, None, None], s, state)
        state = s
        if sync is not None and (t + 1) % every == 0:
            sync(state)
    return xp.stack(ys, axis=1), state


def install(xp, modules, fast, sync, calls) -> int:
    """Route every GDN entry point of ``modules`` (mlx-vlm ``gated_delta`` modules) and ``fast`` (``mx.fast``) to the exact recurrence.
    Returns how many modules were patched (the caller fails closed on 0); ``calls[0]`` counts exact invocations."""

    def core(q, k, v, g, beta, state=None, mask=None, *a, **kw):
        calls[0] += 1
        y, st = exact_recurrence(xp, q, k, v, g, beta, state, mask, sync)
        return y.astype(q.dtype), st

    def g_beta(A_log, a, b, dt_bias):
        return exact_g_beta(xp, a, b, A_log, dt_bias)

    n = 0
    for m in modules:
        if not hasattr(m, "gated_delta_update"):
            continue
        for name in ("gated_delta_kernel", "gated_delta_chunked", "gated_delta_ops"):
            if hasattr(m, name):
                setattr(m, name, core)
        if hasattr(m, "_compute_g_beta"):
            m._compute_g_beta = g_beta
        n += 1
    if fast is not None and hasattr(fast, "gated_delta_update"):
        fast.gated_delta_update = core
    return n


def find_modules() -> list:
    return [
        m
        for name, m in list(sys.modules.items())
        if name.endswith(".gated_delta") and hasattr(m, "gated_delta_update")
    ]
