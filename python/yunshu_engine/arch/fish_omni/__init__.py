"""Fish Realtime1-Mini-Thinker: a Qwen3.5-MoE text tower behind a causal audio encoder.

``vlm.py`` wraps the two in mlx-vlm's model contract and ``processor.py`` turns a clip into its audio slots;
``install_mlx_vlm_model`` registers both under ``fish_thinker`` (the converter's model_type). Text runs on the
Qwen3.5 layers as they are: every declaration below is the ``qwen35`` package's own.
"""

import importlib
import sys

from ..qwen35 import APC_CAPACITY, BLOCKS, LOAD_HOOKS, MANIFEST  # noqa: F401

MODEL_TYPE = "fish_thinker"


def install_mlx_vlm_model() -> None:
    """Register ``mlx_vlm.models.fish_thinker`` and its processor (idempotent)."""
    name = f"mlx_vlm.models.{MODEL_TYPE}"
    if name in sys.modules:
        return
    from mlx_vlm.models.base import install_auto_processor_patch

    from .processor import FishThinkerProcessor

    sys.modules[name] = importlib.import_module(f"{__name__}.vlm")
    install_auto_processor_patch(MODEL_TYPE, FishThinkerProcessor)
