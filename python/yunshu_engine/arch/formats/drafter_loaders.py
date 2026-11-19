"""Where the round driver finds the family-owned drafter loaders and checkpoint heads (module path, name), so it names no family.

``assistant``: (module, function) of the assistant loader ``f(lm, model_path, assistant_dir)`` returning a handle with
``drafter()``. ``checkpoint_heads``: family-owned head modules in the order they are tried (the generic MTP head follows them); each provides ``detect(model_path)`` and
``load_head(model_path, lm, mtp_head, room_bytes)`` returning a head that has ``drafter()``.
"""

from __future__ import annotations

from typing import Any

TABLE: dict[str, Any] = {
    "assistant": ("yunshu_engine.arch.gemma.assistant", "load_assistant"),
    "checkpoint_heads": ("yunshu_engine.arch.deepseek.dspark",),
}
