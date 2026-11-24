"""Starter models: checkpoints that passed the real-server receipt (load, chat, stream, tools) in
``docs/guides/MODEL_SUPPORT.md``, with the memory each needs, so a first-time user picks one that fits.

``weights_gb`` is the checkpoint's parameter count times its bits per weight (an estimate of the weights
on disk); ``min_ram_gb`` leaves room for the KV cache, the runner and macOS."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Starter:
    repo: str
    role: str
    weights_gb: float
    min_ram_gb: int
    receipt: str  # the MODEL_SUPPORT.md row that backs it


STARTERS: tuple[Starter, ...] = (
    Starter(
        "mlx-community/Qwen3.5-0.8B-MLX-bf16",
        "smoke test; vision capable",
        1.6,
        8,
        "Qwen3.5-0.8B-MLX-bf16",
    ),
    Starter(
        "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "small text model, fast",
        1.8,
        8,
        "Qwen2.5-3B-Instruct-4bit",
    ),
    Starter(
        "mlx-community/Qwen3.5-9B-MLX-4bit",
        "everyday chat, tools and vision",
        5.5,
        16,
        "Qwen3.5-9B-MLX-4bit",
    ),
)


def starters_for(ram_gb: float | None) -> list[dict]:
    """Every starter with ``fits`` set for a machine with ``ram_gb`` of unified memory (None: unknown)."""
    return [
        {**asdict(s), "fits": None if ram_gb is None else ram_gb >= s.min_ram_gb}
        for s in STARTERS
    ]
