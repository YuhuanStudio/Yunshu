"""Yunmo-Next (KDA / GQA hybrid with Attention Residual): an own model class served by the generic layer.

The checkpoint ships PyTorch remote code only; ``model.py`` is the MLX port. ``vlm.py`` wraps it in mlx-vlm's model contract and
``install_mlx_vlm_model`` registers that as ``mlx_vlm.models.yunmo_next`` (the engine's load calls it for every arch
that declares it). The round driver runs the model's own forward per row (generic layer), no drafter.
"""

import importlib
import sys

from ..generic import MANIFEST as _GENERIC
from ..manifest import Block as B
from ..manifest import Support, Traits, no

MANIFEST = dict(_GENERIC)

# the release ships no chat template: the protocol is rendered by yunmo_next_chat (README §Prompt format, chat.py)
TRAITS: dict[str, Traits] = {"yunmo_next": Traits(chat_encoder="yunmo_next_chat")}

BLOCKS: dict[B, Support] = {
    b: no("own forward: KDA recurrence, windowed GQA and depth routers") for b in B
}


def install_mlx_vlm_model() -> None:
    """Register the mlx-vlm wrapper (``vlm.py``) as ``mlx_vlm.models.yunmo_next`` (idempotent): Yunshu loads every model
    through mlx-vlm, which imports ``mlx_vlm.models.<model_type>``."""
    name = "mlx_vlm.models.yunmo_next"
    if name not in sys.modules:
        sys.modules[name] = importlib.import_module(f"{__name__}.vlm")
