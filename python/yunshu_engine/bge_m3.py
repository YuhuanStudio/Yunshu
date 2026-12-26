"""Optional BGE-M3 projections; checkpoint files are data, never executable code."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

HEADS = {"token_classify": "sparse_linear", "token_embed": "colbert_linear"}


def load_head(path: Path, name: str, hidden_size: int):
    import mlx.core as mx

    safe = path / f"{name}.safetensors"
    pt = path / f"{name}.pt"
    if safe.is_file():
        weights = mx.load(str(safe))
    elif pt.is_file():
        try:
            import torch
        except ImportError:
            raise ValueError(
                f"{name}.pt requires torch for weights_only loading; install torch or supply {name}.safetensors"
            ) from None
        weights = {
            k: mx.array(v.detach().float().numpy())
            for k, v in torch.load(pt, map_location="cpu", weights_only=True).items()
        }
    else:
        return None
    if not isinstance(weights, dict):
        raise ValueError(f"{name} requires a tensor dictionary")
    weights = {k.removeprefix(f"{name}."): v for k, v in weights.items()}
    if set(weights) != {"weight", "bias"}:
        raise ValueError(f"{name} requires weight and bias tensors")
    w, b = weights["weight"], weights["bias"]
    if (
        w.ndim != 2
        or w.shape[1] != hidden_size
        or w.shape[0] < 1
        or b.shape != (w.shape[0],)
        or (name == "sparse_linear" and w.shape[0] != 1)
    ):
        raise ValueError(
            f"{name} has invalid weight/bias shapes for hidden_size={hidden_size}"
        )
    w, b = w.astype(mx.float32), b.astype(mx.float32)
    if not bool(mx.all(mx.isfinite(w))) or not bool(mx.all(mx.isfinite(b))):
        raise ValueError(f"{name} contains non-finite weights")
    return w, b


@contextmanager
def encoder_checkpoint(path: Path):
    """Exclude separate projection safetensors from upstream's encoder-wide glob.

    Keep strict encoder loading: relaxing it would also hide missing backbone weights.
    The view contains links, so no encoder weights are copied or checkpoint files changed.
    """
    excluded = {f"{name}.safetensors" for name in HEADS.values()}
    if not any((path / name).is_file() for name in excluded):
        yield path
        return
    with TemporaryDirectory(prefix="yunshu-encoder-") as directory:
        view = Path(directory)
        for entry in path.iterdir():
            if entry.name not in excluded:
                (view / entry.name).symlink_to(
                    entry.resolve(), target_is_directory=entry.is_dir()
                )
        yield view


def lexical_weights(token_ids, scores, special_ids) -> dict[int, float]:
    """FlagEmbedding sparse representation: positive maximum per non-special token ID."""
    out: dict[int, float] = {}
    for token, score in zip(token_ids, scores, strict=True):
        if token not in special_ids and score > 0:
            out[token] = max(out.get(token, 0.0), float(score))
    return out
