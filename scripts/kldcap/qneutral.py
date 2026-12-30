"""Precision-preserving calibration reductions, used only by capture arms.

All products, partial sums, normalization and weights stay fp32. Splitting the
feature reduction changes its order without changing the checkpoint or routing
attention through a different implementation. No serving setting is changed.
"""

from __future__ import annotations


def mean_square(x, split: int, *, xp):
    """Interleaved fp32 partial sums (including non-divisible feature widths)."""
    if split not in (2, 4, 8):
        raise ValueError("RMS reduction split must be 2, 4 or 8")
    y = x.astype(xp.float32)
    width = y.shape[-1]
    # Padding contributes exact zeros; the denominator is the original width.
    pad = (-width) % split
    if pad:
        y = xp.concatenate(
            [y, xp.zeros((*y.shape[:-1], pad), dtype=xp.float32)], axis=-1
        )
    y = y.reshape(*y.shape[:-1], -1, split)
    partial = xp.sum((y * y).swapaxes(-1, -2), axis=-1, keepdims=False)
    return xp.sum(partial, axis=-1, keepdims=True) / width


def rms_norm(x, weight, eps: float, split: int, *, xp):
    y = x.astype(xp.float32)
    y = y * (mean_square(x, split, xp=xp) + eps) ** -0.5
    if weight is not None:
        y = y * weight.astype(xp.float32)
    return y.astype(x.dtype)


def install(split: int, rec) -> None:
    """Replace the RMS reduction actually called by dense/GDN/QSA paths.

    MLX's fast RMS is used by the dense families and Qwen4's gated GDN norm.
    Qwen4 also has a grouped, zero-centered RMS factory; replace that factory
    rather than hoping a lane split reaches its fused projection kernels.
    Counters record calls and widths. Captured movement is still required by
    qrule: a CPU precision proof alone is never a model calibration.
    """
    import mlx.core as mx

    def fast(x, weight, eps, *, stream=None):
        rec.note(f"neutral_rms{split}_width{x.shape[-1]}")
        if stream is None:
            return rms_norm(x, weight, eps, split, xp=mx)
        with mx.stream(stream):
            return rms_norm(x, weight, eps, split, xp=mx)

    mx.fast.rms_norm = fast
    from yunshu_engine.arch.qwen4.family import qwen4_model_modules

    for language in qwen4_model_modules("language"):
        if not hasattr(language, "_qwen4_rms_norm"):
            continue

        def factory(group_size, eps):
            def normalize(x, weight):
                rec.note(f"neutral_rms{split}_width{group_size or x.shape[-1]}")
                y = x
                if group_size is not None:
                    y = x.reshape(*x.shape[:-1], -1, group_size)
                    weight = weight.reshape(-1, group_size)
                out = rms_norm(y, 1.0 + weight.astype(mx.float32), eps, split, xp=mx)
                return out.reshape(x.shape)

            return normalize

        language._qwen4_rms_norm = factory
