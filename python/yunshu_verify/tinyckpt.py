"""Tiny random-weight checkpoints of the real architectures (verification tier T1): `python -m yunshu_verify.tinyckpt build ARCH`.

A tiny checkpoint is built from a real checkpoint's own ``config.json`` and its safetensors headers (the oracle): same model classes,
same layer types, same MTP head, same quantization format and per-module bit overrides, a few layers, a small hidden width and few
experts, random weights. Bit-identity and scheduling bugs (a prefill split, an APC restore, spec on != off) are structural, so real
weights are not needed; load time is seconds and a check is under a minute.

``check_against_real`` compares the tiny key set, dtypes and ranks with the real header (layers beyond the tiny depth and the extra
n-gram shards folded away): a tiny that does not have the real tensor layout would run a different code path and prove nothing.
The pure helpers (profile, header reading, comparison) need no MLX; ``build`` does.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import struct
import sys
from pathlib import Path

TINY_ROOT = Path("/Volumes/Micron/models/tiny")  # `tiny://<arch>` resolves to TINY_ROOT/<arch>
SEED = 20261117

# what each architecture keeps from the real config and what it shrinks. Anything not listed stays real: head counts and head dims
# stay (the fused kernels gate on them: head_dim 256, 12 query heads per key head, the GDN head dims).
PROFILES: dict[str, dict] = {
    "flashnext": {
        "source": "/Volumes/Micron/models/Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp",
        "drafter": "qwen4",
        "mtp_prefix": "mtp.",
        "logit_gain": 40.0,
        "vision": {"depth": 2},
        "text": {"num_hidden_layers": 8, "num_experts": 32, "ngram_vocab_size_base": 40000, "split_ngram_parts": 16},
    },
    # Qwen3.8-27B: dense, 3 GDN : 1 full attention, real hidden width 5120 (the packed kernels gate on the real head dims). 8 layers keep two
    # full-attention layers; the MTP head is one decoder layer stored as ``language_model.mtp.*``.
    "qwen35": {
        "source": "/Volumes/P5Plus/models/Jundot/Qwen3.8-27B-oQ4e-mtp",
        "drafter": "qwen3_5",
        "mtp_prefix": "language_model.mtp.",
        "logit_gain": 40.0,
        "vision": {"depth": 2},
        "text": {"num_hidden_layers": 8},
    },
}


def discovered() -> dict:
    """Architectures with a builder module under ``yunshu_verify.tinyarch`` (``ARCH``, ``PROFILE``, ``build``)."""
    import importlib
    import pkgutil

    from . import tinyarch

    out = {}
    for m in pkgutil.iter_modules(tinyarch.__path__):
        mod = importlib.import_module(f"{tinyarch.__name__}.{m.name}")
        if hasattr(mod, "ARCH") and hasattr(mod, "build"):
            out[mod.ARCH] = mod
    return out


def arch_names() -> list[str]:
    return sorted(set(PROFILES) | set(discovered()))


def read_header(path: Path) -> dict[str, tuple[str, list[int]]]:
    """``{tensor: (dtype, shape)}`` of one safetensors file, read from its header only."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return {k: (v["dtype"], v["shape"]) for k, v in h.items() if k != "__metadata__"}


def read_headers(model_dir: Path) -> dict[str, tuple[str, list[int]]]:
    out: dict[str, tuple[str, list[int]]] = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        out.update(read_header(f))
    return out


_LAYER = re.compile(r"\.layers\.(\d+)\.")
_BLOCK = re.compile(r"^vision_tower\.blocks\.(\d+)\.")
_SHARD = re.compile(r"\.shards\.\d+\.")


def normalize_key(key: str, layers: int, blocks: int = 10**9) -> str | None:
    """A key with its layer index kept when below ``layers`` (None when the layer is dropped) and the n-gram shard number folded."""
    m = _LAYER.search(key)
    if m and int(m.group(1)) >= layers and not key.startswith("mtp."):
        return None
    b = _BLOCK.search(key)
    if b and int(b.group(1)) >= blocks:
        return None
    return _SHARD.sub(".shards.*.", key)


def check_against_real(tiny: dict, real: dict, layers: int, blocks: int = 10**9) -> list[str]:
    """Differences between a tiny header and the real one: a key the real checkpoint lacks or the tiny lacks, a dtype or rank that differs."""
    want: dict[str, tuple[str, int]] = {}
    for k, (dt, sh) in real.items():
        nk = normalize_key(k, layers, blocks)
        if nk is not None:
            want[nk] = (dt, len(sh))
    have: dict[str, tuple[str, int]] = {}
    for k, (dt, sh) in tiny.items():
        nk = normalize_key(k, layers, blocks)
        if nk is not None:
            have[nk] = (dt, len(sh))
    diffs = [f"missing in tiny: {k}" for k in sorted(set(want) - set(have))][:200]
    diffs += [f"not in real: {k}" for k in sorted(set(have) - set(want))][:200]
    diffs += [f"{k}: tiny {have[k]} vs real {want[k]}" for k in sorted(set(want) & set(have)) if want[k] != have[k]][:200]
    return diffs


def tiny_config(real_config: dict, profile: dict) -> dict:
    """The shrunken ``config.json``: real fields except the profile's text overrides, the first layers' types, and the quantization
    table restricted to the modules the tiny model has."""
    cfg = copy.deepcopy(real_config)
    tc = cfg["text_config"]
    layers = int(profile["text"]["num_hidden_layers"])
    for k, v in profile["text"].items():
        tc[k] = v
    if profile.get("vision") and cfg.get("vision_config"):
        cfg["vision_config"].update(profile["vision"])
    if tc.get("layer_types"):
        tc["layer_types"] = list(real_config["text_config"]["layer_types"][:layers])
    if tc.get("ple_layer_ids"):
        tc["ple_layer_ids"] = [i for i in tc["ple_layer_ids"] if i <= layers]
    q = real_config.get("quantization") or {}
    keep = {}
    for k, v in q.items():
        m = _LAYER.search(k) if isinstance(v, dict) else None
        if m and int(m.group(1)) >= layers and not k.startswith(("mtp.", "language_model.mtp.")):
            continue
        keep[k] = v
    if q:
        cfg["quantization"] = keep
        cfg["quantization_config"] = keep
    return cfg


def _quant_for(path: str, q: dict) -> dict:
    for prefix in ("", "language_model.", "language_model.model."):
        if isinstance(q.get(prefix + path), dict):
            return q[prefix + path]
    return {k: q[k] for k in ("group_size", "bits", "mode") if k in q}


def drafter_classes(kind: str):
    """``(MTPConfig, MTPDraftModel)`` of the family's native drafter (``qwen4`` = the Flash-Next family, ``qwen3_5`` = the packed Qwen3.5 head)."""
    if kind == "qwen4":
        from yunshu_engine.arch.qwen4.family import qwen4_drafter_classes

        return qwen4_drafter_classes()
    import importlib

    pkg = f"mlx_vlm.speculative.drafters.{kind}_mtp"
    cfg_mod = importlib.import_module(f"{pkg}.config")
    model_mod = importlib.import_module(f"{pkg}.{kind}_mtp")
    pick = lambda mod, suffix: next(v for k, v in vars(mod).items() if isinstance(v, type) and k.endswith(suffix) and v.__module__ == mod.__name__)  # noqa: E731
    return pick(cfg_mod, "MTPConfig"), pick(model_mod, "MTPDraftModel")


def build_quantized_vlm(profile: dict, out: Path, *, seed: int = SEED) -> dict:
    """Instantiate the real model and MTP head classes with the tiny config, quantize exactly the modules the real checkpoint quantizes,
    save. Returns a report (tensor count, bytes, differences from the real header)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_vlm.utils import get_model_and_args

    src = Path(profile["source"])
    real_cfg = json.loads((src / "config.json").read_text())
    cfg = tiny_config(real_cfg, profile)
    layers = int(profile["text"]["num_hidden_layers"])
    real = read_headers(src)
    realq = {k[: -len(".scales")] for k in real if k.endswith(".scales")}
    quant = cfg.get("quantization") or {}

    mx.random.seed(seed)
    model_class, _ = get_model_and_args(config=copy.deepcopy(cfg))
    mc = model_class.ModelConfig.from_dict(copy.deepcopy(cfg))
    from mlx_vlm.utils import update_module_configs

    mc = update_module_configs(mc, model_class, cfg, ["text", "vision", "perceiver", "projector", "audio"])
    model = model_class.Model(mc)
    model.set_dtype(mx.bfloat16)
    Q, DQ = drafter_classes(profile["drafter"])
    mtp = profile["mtp_prefix"]
    drafter = DQ(Q.from_dict({"text_config": copy.deepcopy(cfg["text_config"])}))
    drafter.set_dtype(mx.bfloat16)

    def predicate_for(prefix: str):
        def predicate(path, module):
            full = prefix + path
            if full not in realq or not hasattr(module, "to_quantized"):
                return False
            return _quant_for(full, quant)

        return predicate

    dflt = {k: quant[k] for k in ("group_size", "bits", "mode") if k in quant}
    nn.quantize(model, class_predicate=predicate_for(""), **{"group_size": dflt["group_size"], "bits": dflt["bits"], "mode": dflt.get("mode", "affine")})
    nn.quantize(drafter, class_predicate=predicate_for(mtp), **{"group_size": dflt["group_size"], "bits": dflt["bits"], "mode": dflt.get("mode", "affine")})
    weights = dict(tree_flatten(model.parameters()))
    # random weights give near-uniform logits: every argmax is a near-tie and any last-bit difference flips it, while speculative drafts are
    # never accepted. Scaling the head's quantization scales and biases sharpens the output distribution without changing any layout.
    gain = float(profile.get("logit_gain", 1.0))
    for k in ("language_model.lm_head.scales", "language_model.lm_head.biases"):
        if k in weights and gain != 1.0:
            weights[k] = (weights[k].astype(mx.float32) * gain).astype(mx.bfloat16)
    for lid in cfg["text_config"].get("ple_layer_ids", []):  # a buffer the real file stores next to the n-gram table
        key = f"language_model.model.layers.{lid - 1}.ple.ple_embedding.ngram_embedding.weight_scale"
        if key not in weights:
            weights[key] = mx.ones((1,), dtype=mx.bfloat16)
    weights.update({f"{mtp}{k}": v for k, v in tree_flatten(drafter.parameters())})
    mx.eval(list(weights.values()))

    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "model.safetensors"), weights, metadata={"format": "mlx"})
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {k: "model.safetensors" for k in weights}}))
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    for f in src.iterdir():
        if f.is_file() and f.suffix not in (".safetensors",) and f.name not in ("config.json", "model.safetensors.index.json", "README.md", "LICENSE"):
            if f.stat().st_size < 64 * 2**20:
                shutil.copy2(f, out / f.name)
    tiny_header = read_header(out / "model.safetensors")
    return {
        "tensors": len(tiny_header),
        "bytes": (out / "model.safetensors").stat().st_size,
        "diffs": check_against_real(tiny_header, real, layers, int((profile.get("vision") or {}).get("depth", 10**9))),
    }


def build(arch: str, out: Path | None = None) -> dict:
    if arch not in arch_names():
        raise SystemExit(f"unknown architecture {arch!r}; known: {', '.join(arch_names())}")
    out = out or (TINY_ROOT / arch)
    mods = discovered()
    if arch in mods:
        return mods[arch].build(mods[arch].PROFILE, out)
    return build_quantized_vlm(PROFILES[arch], out)


def resolve(alias: str) -> Path:
    """``tiny://flashnext`` -> the directory of the generated checkpoint."""
    if not alias.startswith("tiny://"):
        raise ValueError(f"{alias!r} is not a tiny:// alias")
    arch = alias[len("tiny://") :]
    p = TINY_ROOT / arch
    if not (p / "config.json").exists():
        raise FileNotFoundError(f"{alias}: not generated yet (python -m yunshu_verify.tinyckpt build {arch})")
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tinyckpt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="generate a tiny checkpoint")
    b.add_argument("arch")
    b.add_argument("--out", type=Path)
    sub.add_parser("list", help="known architectures")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        print("\n".join(arch_names()))
        return 0
    rep = build(a.arch, a.out)
    print(json.dumps({k: rep[k] for k in ("tensors", "bytes")}), flush=True)
    for d in rep["diffs"]:
        print("DIFF", d)
    return 1 if rep["diffs"] else 0


if __name__ == "__main__":
    sys.exit(main())
