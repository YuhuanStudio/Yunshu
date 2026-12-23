"""Fish Realtime1-Mini-Thinker: a Qwen3.5-MoE text tower behind a causal audio encoder.

Not an arch of its own: ``qwen35`` serves its model_type ``fish_thinker`` (the converter's) with every one of its
declarations. ``vlm.py`` wraps the two towers in mlx-vlm's model contract and ``processor.py`` turns a clip into
its audio slots; ``install`` registers both.
"""

import importlib
import sys


def install() -> None:
    """Register ``mlx_vlm.models.fish_thinker`` and its processor (idempotent)."""
    name = "mlx_vlm.models.fish_thinker"
    if name in sys.modules:
        return
    from mlx_vlm.models.base import install_auto_processor_patch

    from .processor import FishThinkerProcessor

    sys.modules[name] = importlib.import_module(f"{__name__}.vlm")
    install_auto_processor_patch("fish_thinker", FishThinkerProcessor)
