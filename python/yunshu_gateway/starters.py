"""Starter models: checkpoints that passed the real-server receipt (load, chat, stream, tools) in
``frontend/docs/guides/model-support.mdx``, so a first-time user picks one that fits this Mac and is known to work.

``weights_gb`` is the checkpoint's parameter count times its bits per weight (an estimate of the weights
on disk). Whether it fits is the engine's memory plan (``model_fit.memory_verdict``)."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Starter:
    repo: str
    role: str
    weights_gb: float
    receipt: str  # the MODEL_SUPPORT.md row that backs it


STARTERS: tuple[Starter, ...] = (
    Starter(
        "mlx-community/Qwen3.5-0.8B-MLX-bf16",
        "smoke test; vision capable",
        1.6,
        "Qwen3.5-0.8B-MLX-bf16",
    ),
    Starter(
        "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "small text model, fast",
        1.8,
        "Qwen2.5-3B-Instruct-4bit",
    ),
    Starter(
        "mlx-community/Qwen3.5-9B-MLX-4bit",
        "everyday chat, tools and vision",
        5.5,
        "Qwen3.5-9B-MLX-4bit",
    ),
)


def starters_for(ram_gb: float | None = None) -> list[dict]:
    """Every starter with its memory ``verdict`` (``fits`` / ``tight`` / ``wont_fit``) on this Mac, or
    on a machine with ``ram_gb``; ``recommended`` marks the largest one that fits."""
    from yunshu_gateway.model_fit import memory_verdict

    size = (
        {}
        if ram_gb is None
        else {"total_bytes": int(ram_gb * 2**30), "working_set": int(ram_gb * 2**30)}
    )
    rows = []
    for s in STARTERS:
        found = memory_verdict(int(s.weights_gb * 1e9), {}, **size)
        rows.append(
            {
                **asdict(s),
                "verdict": found["verdict"],
                "fits": found["verdict"] != "wont_fit",
                "recommended": False,
            }
        )
    usable = [r for r in rows if r["verdict"] == "fits"] or [
        r for r in rows if r["fits"]
    ]
    if usable:
        max(usable, key=lambda r: r["weights_gb"])["recommended"] = True
    return rows


def recommended() -> dict | None:
    return next((r for r in starters_for() if r["recommended"]), None)
