"""MiniCPM-o 5.5: a Qwen3.5-MoE text tower behind MiniCPM-V 4.7's eyes and a chunked Whisper encoder.

Not an arch of its own: ``qwen35`` serves its model_type ``minicpmo5_5`` (the converter's, ``scripts/convert_minicpm_o.py``)
with every one of its declarations. ``vlm.py`` joins mlx-vlm's MiniCPM-V 4.7 model and the encoder in mlx-vlm's model
contract, ``processor.py`` turns pictures and clips into their slots; ``install`` registers both. mlx-vlm's own ``minicpmo``
is MiniCPM-o 4.5 (Qwen3 text, resampler) and stays what it is.
"""

import importlib
import sys

MODEL_TYPE = "minicpmo5_5"


def install() -> None:
    """Register ``mlx_vlm.models.minicpmo5_5`` and its processor (idempotent)."""
    name = f"mlx_vlm.models.{MODEL_TYPE}"
    if name in sys.modules:
        return
    from mlx_vlm.models.base import install_auto_processor_patch

    from .processor import MiniCPMO55Processor

    sys.modules[name] = importlib.import_module(f"{__name__}.vlm")
    install_auto_processor_patch(MODEL_TYPE, MiniCPMO55Processor)
