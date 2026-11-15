from __future__ import annotations

"""Engine policy helpers VLMEngine reads at load time: the quantization override string and the
model's context window."""


def _parse_quant_config_env(s: str) -> dict | None:
    """Parse YUNSHU_QUANT_CONFIG into an mlx-lm quantization dict.

    Accepts JSON ({"group_size":64,"bits":4}), a bare int (bits, group_size=64), or a
    compact "bits" / "bits,group_size" / "bits:group_size" string. Returns None if it
    can't be parsed (caller ignores it with a warning rather than crashing the load).
    This is passed to mlx_lm.utils.load via `model_config={"quantization": <dict>}` — NOT
    as a bogus `quantization=` kwarg (which load() doesn't accept → TypeError → dead load).
    """
    if not s:
        return None
    s = s.strip()
    try:
        import json as _json

        parsed = _json.loads(s)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, bool):
            return None
        if isinstance(parsed, int):
            return {"bits": parsed, "group_size": 64}
    except Exception:
        pass
    parts = [p for p in s.replace(":", ",").split(",") if p.strip()]
    try:
        if len(parts) == 1:
            return {"bits": int(parts[0]), "group_size": 64}
        if len(parts) >= 2:
            return {"bits": int(parts[0]), "group_size": int(parts[1])}
    except ValueError:
        pass
    return None


def _resolve_model_max_ctx(model) -> int:
    """Resolve a model's context window. mlx-lm Model objects store
    config in `.args` (Qwen/Llama use max_position_embeddings), NOT `.config` /
    a bare max_seq_len — so the old single-attr lookups were dead for most
    models. Check the model, its .config, and its .args for the usual keys.
    Returns 0 when undeterminable (caller treats that as 'no clamp')."""
    for src in (model, getattr(model, "config", None), getattr(model, "args", None)):
        if src is None:
            continue
        for attr in ("max_position_embeddings", "max_seq_len", "n_positions"):
            v = getattr(src, attr, None)
            if isinstance(v, int) and v > 0:
                return v
    return 0
