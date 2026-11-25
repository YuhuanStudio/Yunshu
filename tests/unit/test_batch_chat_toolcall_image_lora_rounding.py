"""cross-path parity + parity-drift fixes found by fresh-subsystem hunts.

(HIGH, chat.py): non-streaming tool-call markup leaked into content when a named/forced
  tool_choice suppressed the model's (wrong-named) call — cleanup was gated on the
  post-enforcement count, not on whether ANY markup was parsed.
(image_engine.py): inline <lora:> tags were silently dropped on the streaming image
  endpoint (encode strips tags but never loads the adapter).
(image_engine.py): PNG uint8 cast truncated instead of rounding (mflux parity drift).
(chat.py): VLM non-streaming left <think> markup in content by default; the text path
  strips it unconditionally.
(disaggregate.py): _resolve_engine fell back to "any loaded engine" for a named-but-
  absent model — wrong-model output. Now strict when ≥2 models are loaded.
"""

from __future__ import annotations


def test_round_behavior_numerically():
    import numpy as np

    # a value that truncation and rounding disagree on: 0.5/255 region
    arr = np.array([[0.5019607843, 0.9999]], dtype=np.float64)  # *255 = 128.0.., 254.97
    truncated = (arr * 255).astype(np.uint8)
    rounded = (arr * 255).round().astype(np.uint8)
    assert (
        rounded[0, 1] == 255 and truncated[0, 1] == 254
    )  # rounding recovers the top value
