"""Native-MTP checkpoint detection: does a checkpoint ship an indexed MTP head, and where (family-free).

Which families can run a native head is the registry's answer (``registry.has_native_mtp``); the loaders that
build the head live in the arch packages (``LoadHooks.load_draft_head``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# The flat head-key forms a checkpoint may store its native MTP head under.
# "language_model.model.mtp." is the Qwen4-35B-A3B MLX pack form: the
# ukisai/Swift -4bit/-6bit packs store their 31-tensor BF16 head there, and
# mlx-serve 3739c4113 recognizes the same form — before it, those packs were
# detected without MTP and served with draft=off.
MTP_TENSOR_PREFIXES = (
    "mtp.",
    "language_model.mtp.",
    "model.mtp.",
    "language_model.model.mtp.",
)
# staged head tensors under any module prefix: ``<prefix>mtp.<stage>.<rest>``
MTP_STAGE_KEY = re.compile(r"^(?P<prefix>(?:.*\.)?)mtp\.(?P<stage>\d+)\.(?P<rest>.+)$")


def is_mtp_key(key: str) -> bool:
    """The one definition of "this tensor belongs to an MTP head" (a known prefix or the staged form)."""
    return key.startswith(MTP_TENSOR_PREFIXES) or MTP_STAGE_KEY.match(key) is not None


def ships_mtp_tensors(model_path: str) -> bool:
    """The checkpoint carries MTP head tensors: in its weight index or as a standalone ``mtp-weights*`` file."""
    try:
        wm = json.loads((Path(model_path) / "model.safetensors.index.json").read_text())
        wm = wm.get("weight_map", wm)
        if any(is_mtp_key(k) for k in wm):
            return True
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return bool(standalone_mtp_map(model_path))


def standalone_mtp_map(model_path: str) -> dict[str, str]:
    """Tensor name -> file of the head a checkpoint ships beside its index (``mtp-weights*.safetensors``).

    Qwen3.5-9B-MLX-4bit and the 0.8B checkpoint keep the head in its own file and leave it out of
    ``model.safetensors.index.json``. The names come from the safetensors headers (no tensor is read); a file
    that is not a safetensors file, or lists no MTP-prefixed tensor, contributes nothing."""
    import struct

    out: dict[str, str] = {}
    for file in sorted(Path(model_path).glob("mtp-weights*.safetensors")):
        try:
            with file.open("rb") as f:
                (size,) = struct.unpack("<Q", f.read(8))
                f.seek(0, 2)
                if 8 + size > f.tell():
                    # a declared length past the end of the file must not trigger a huge read
                    # (the guard class of omlx 52252850)
                    raise ValueError("safetensors header runs past the end of the file")
                f.seek(8)
                header = json.loads(f.read(size))
        except (OSError, ValueError, struct.error):
            continue
        if not isinstance(header, dict):
            continue
        for key in header:
            if is_mtp_key(key):
                out[key] = file.name
    return out


def mtp_head_layers(model_path: str) -> int:
    """The checkpoint's MTP head layer count (``mtp_num_hidden_layers``), 0 when it has none or
    the config is unreadable."""
    try:
        cfg = json.loads((Path(model_path) / "config.json").read_text())
    except Exception:
        return 0
    tc = cfg.get("text_config") or cfg
    try:
        return max(0, int(tc.get("mtp_num_hidden_layers", 0) or 0))
    except (TypeError, ValueError):
        return 0


def mtp_head_problem(model_path: str) -> str | None:
    """None when a supported checkpoint has indexed native MTP weights, else why it has none."""
    cfg_path = Path(model_path) / "config.json"
    looked = (
        f"looked for config mtp_num_hidden_layers > 0 and index tensors prefixed "
        f"{', '.join(MTP_TENSOR_PREFIXES)} in {model_path}"
    )
    if not cfg_path.exists():
        return f"no config.json ({looked})"
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception:
        return f"unreadable config.json ({looked})"
    tc = cfg.get("text_config") or cfg
    if int(tc.get("mtp_num_hidden_layers", 0) or 0) <= 0:
        return f"mtp_num_hidden_layers is 0 or missing ({looked})"
    from yunshu_engine.arch import registry

    if not registry.has_native_mtp(cfg):
        return (
            f"model_type {cfg.get('model_type')!r} has no native MTP loader ({looked})"
        )
    # A config can advertise MTP even when the downloaded checkpoint omits
    # the head. Do not turn an unreadable/missing index into a positive match.
    try:
        idx = json.loads(
            (Path(model_path) / "model.safetensors.index.json").read_text()
        )
        wm = idx.get("weight_map", idx)
        if not isinstance(wm, dict):
            return f"index weight_map is not a mapping ({looked})"
        shards = {shard for key, shard in wm.items() if is_mtp_key(key)}
        if not shards:
            if standalone_mtp_map(model_path):
                return (
                    None  # the head ships as mtp-weights*.safetensors beside the index
                )
            return f"no indexed tensor with an MTP prefix ({looked})"
        if not all(
            isinstance(shard, str) and (Path(model_path) / shard).is_file()
            for shard in shards
        ):
            return f"an MTP shard listed in the index is missing on disk ({looked})"
        return None
    except (OSError, ValueError, TypeError, AttributeError):
        return f"model.safetensors.index.json missing or unreadable ({looked})"


def is_mtp_capable(model_path: str) -> bool:
    """True only when a supported checkpoint has indexed native MTP weights."""
    return mtp_head_problem(model_path) is None


def unindexed_mtp_warning(model_path: str) -> str | None:
    """Explain an ignored standalone head without claiming it is loadable."""
    heads = sorted(Path(model_path).glob("mtp-weights*.safetensors"))
    if not heads or is_mtp_capable(model_path):
        return None
    return (
        "MTP weights found outside a usable model.safetensors.index.json: "
        + ", ".join(p.name for p in heads)
        + "; native MTP is unavailable and may start with draft=off. "
        "Use a checkpoint whose index lists its mtp.* tensors."
    )
