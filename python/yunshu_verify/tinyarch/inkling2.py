"""Tiny checkpoint of Inkling-2-Mini (T1): the first layers of the real checkpoint under the real tensor names, no MLX needed to build it.

``tiny://inkling2`` keeps the real ``config.json`` fields except the depth and widths a structural check does not need: 12 layers
(core layers 6..11 run three passes: 24 layer applications, two global layers, the rest windowed), a 64-token window (so a prompt
of a few hundred tokens rolls every windowed cache; the real 1024 would need a 1K+ prompt), 16 experts, a two-layer vision tower, no MTP
head. Every tensor keeps its real key, dtype and rank (NVFP4 experts as U8 plus F8_E4M3 block scales, bf16 attention, f32 queries),
and holds the real checkpoint's own values for the slice that is kept (the first 16 experts, the first layers), so activations stay in
the real range: random weights of the right dtype overflow the softcapped logits. The engine's own ``sanitize`` and the native
quantization sidecar (``hf_quant_config.json``) run on it. The last four real layers hold MXFP8 experts; the tiny has none of them.
"""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import cast

import numpy as np

from .. import paths
from ..tinyckpt import check_against_real, read_headers, tiny_config

ARCH = "inkling2"


class Tiny:
    """What the tiny keeps of the real shapes."""

    layers = 12
    experts = 16
    window = 64
    vision_depth = 2
    core = (6, 12)  # the looped layers (real: 6..18)
    global_layers = (5, 11)  # the real global layers are 5, 11, 17, 23


PROFILE = {
    "source": str(paths.MODELS_PRIMARY) + "/thinkingmachines/Inkling-2-Mini",
    "hf_repo": "thinkingmachines/Inkling-2-Mini",
    "revision": "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
    "vision": {"num_hidden_layers": Tiny.vision_depth},
    "index_lists": ["local_layer_ids"],
    "text": {
        "num_hidden_layers": Tiny.layers,
        "n_routed_experts": Tiny.experts,
        "sliding_window_size": Tiny.window,
    },
}

_LAYER = re.compile(r"^model\.llm\.layers\.(\d+)\.")
_QUERY = re.compile(r"^model\.llm\.attn_res\.(attn|mlp)_queries\.(\d+)$")
_VISUAL = re.compile(r"^model\.visual\.backbone\.layers\.(\d+)\.")
_ITEMSIZE = {"BF16": 2, "F32": 4, "F16": 2, "U8": 1, "F8_E4M3": 1, "I32": 4, "I64": 8}


def keep(key: str) -> bool:
    """Whether the tiny has this real tensor: the first layers, their attention-residual queries, the first vision layers; the
    MTP head lives in its own file and is not read."""
    if m := _LAYER.match(key):
        return int(m.group(1)) < Tiny.layers
    if m := _QUERY.match(key):
        # attn queries sit between layers (one per layer from the second), mlp queries one per layer
        return int(m.group(2)) < (
            Tiny.layers - 1 if m.group(1) == "attn" else Tiny.layers
        )
    if m := _VISUAL.match(key):
        return int(m.group(1)) < Tiny.vision_depth
    return key.startswith("model.")


def tiny_shape(key: str, shape: list[int], real_experts: int) -> list[int]:
    """The shape a kept tensor has in the tiny: the expert axis and the router shrink, the cross-pass queries follow the core depth,
    a windowed layer's relative-logit table is as wide as the window."""
    if (
        real_experts
        and shape
        and shape[0] == real_experts
        and (".experts." in key or ".mlp.gate." in key)
    ):
        return [Tiny.experts, *shape[1:]]
    if "middle_cycle_cross_pass" in key:
        return [shape[0] * (Tiny.core[1] - Tiny.core[0]) // 12, *shape[1:]]
    if key.endswith(".attn.rel_logits_proj.proj"):
        layer = int(_LAYER.match(key).group(1))  # type: ignore[union-attr]
        return [shape[0], shape[1] if layer in Tiny.global_layers else Tiny.window]
    return list(shape)


def _read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def _slice(
    f, base: int, info: dict, key: str, shape: list[int], real_experts: int
) -> bytes:
    """The bytes of the tiny tensor: a prefix of the real one (leading-axis cuts), or a column / row cut of a small table."""
    begin, end = info["data_offsets"]
    real_shape = info["shape"]
    size = _ITEMSIZE[info["dtype"]]
    if key.endswith(".attn.rel_logits_proj.proj") and shape[1] != real_shape[1]:
        f.seek(base + begin)
        a = np.frombuffer(f.read(end - begin), dtype=np.uint8).reshape(
            real_shape[0], real_shape[1] * size
        )
        return a[:, : shape[1] * size].tobytes()
    n = size
    for d in shape:
        n *= d
    f.seek(base + begin)
    return cast(bytes, f.read(n))


def fetch_source(profile: dict, dest: Path) -> None:
    """Fetch metadata and only shards containing tensors retained by this builder."""
    from huggingface_hub import snapshot_download

    kwargs = {
        "repo_id": profile["hf_repo"],
        "revision": profile["revision"],
        "token": False,
        "local_dir": dest,
    }
    snapshot_download(
        **kwargs, allow_patterns=["*.json", "*.model", "*.txt", "*.jinja"]
    )
    index = json.loads((dest / "model.safetensors.index.json").read_text())
    shards = sorted({name for key, name in index["weight_map"].items() if keep(key)})
    if not shards:
        raise ValueError("Inkling source index has no retained tensors")
    snapshot_download(**kwargs, allow_patterns=shards)


def build(profile: dict, out: Path) -> dict:
    src = Path(profile["source"])
    if not (src / "config.json").is_file():
        scratch = paths.MODELS_SECONDARY.parent / "tmp" / "tiny-src"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="inkling2-", dir=scratch) as tmp:
            fetch_source(profile, Path(tmp))
            return build({**profile, "source": tmp}, out)
    real_cfg = json.loads((src / "config.json").read_text())
    cfg = tiny_config(real_cfg, profile)
    tc = cfg["text_config"]
    tc["loop_config"] = {
        **tc["loop_config"],
        "core_start": Tiny.core[0],
        "core_end": Tiny.core[1],
    }
    cfg.pop("mtp_config", None)
    # tiny_config rewrites a quantization table; the real file has only the ModelOpt marker and the sidecar, which the loader reads
    cfg.pop("quantization", None)
    cfg["quantization_config"] = real_cfg["quantization_config"]
    real_experts = int(real_cfg["text_config"]["n_routed_experts"])

    shards = sorted(src.glob("model*.safetensors"))
    entries: list[tuple[str, dict, Path, int]] = []
    for shard in shards:
        shard_header, base = _read_header(shard)
        for key, info in shard_header.items():
            if key != "__metadata__" and keep(key):
                entries.append((key, info, shard, base))
    entries.sort(key=lambda e: e[0])

    header: dict = {"__metadata__": {"format": "pt"}}
    chunks: list[tuple[int, Path, int, dict, str, list[int]]] = []
    offset = 0
    for key, info, shard, base in entries:
        shape = tiny_shape(key, info["shape"], real_experts)
        n = _ITEMSIZE[info["dtype"]]
        for d in shape:
            n *= d
        header[key] = {
            "dtype": info["dtype"],
            "shape": shape,
            "data_offsets": [offset, offset + n],
        }
        chunks.append((offset, shard, base, info, key, shape))
        offset += n
    out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(out / "model.safetensors", "wb") as w:
        w.write(struct.pack("<Q", len(blob)))
        w.write(blob)
        handles: dict[Path, object] = {}
        for _off, shard, base, info, key, shape in chunks:
            if shard not in handles:
                handles[shard] = open(shard, "rb")  # noqa: SIM115 - closed below, after the write loop
            f = handles[shard]
            w.write(_slice(f, base, info, key, shape, real_experts))
        for f in handles.values():
            f.close()  # type: ignore[attr-defined]
    (out / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    k: "model.safetensors" for k in header if k != "__metadata__"
                },
            }
        )
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    sidecar = json.loads((src / "hf_quant_config.json").read_text())
    sidecar.pop("mtp", None)
    present = set(header)
    for group in sidecar["model"]["parameter_groups"]:
        group["tensors"] = [t for t in group["tensors"] if t in present]
    sidecar["model"]["parameter_groups"] = [
        g for g in sidecar["model"]["parameter_groups"] if g["tensors"]
    ]
    (out / "hf_quant_config.json").write_text(json.dumps(sidecar))
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
        "processor_config.json",
    ):
        shutil.copy2(src / name, out / name)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    (out / "TINY.json").write_text(
        json.dumps(
            {
                "source_repo": profile.get("hf_repo"),
                "revision": profile.get("revision"),
                "weights": "real-weight slices",
                "layers": Tiny.layers,
                "experts": Tiny.experts,
                "vision_depth": Tiny.vision_depth,
                "builder_commit": commit,
                "weights_bytes": (out / "model.safetensors").stat().st_size,
                "revision_note": "Hub pin; a local source revision is not independently verified",
            },
            indent=2,
        )
        + "\n"
    )
    tiny = read_headers(out)
    real = {k: v for k, v in read_headers(src).items() if keep(k)}
    return {
        "tensors": len(tiny),
        "bytes": (out / "model.safetensors").stat().st_size,
        "diffs": check_against_real(tiny, real, Tiny.layers, Tiny.vision_depth),
    }
