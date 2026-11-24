"""NAX coverage census: every projection of a checkpoint, classified by what Yunshu's lane / NAX kernels would do with it.

Reads only the safetensors headers and config.json of each checkpoint (no weights are loaded), groups the tensors into
modules (``X.weight`` / ``X.scales`` / ``X.biases``), and for every quantized linear evaluates the REAL predicates of the
serving code: ``blocks.linear.eligible`` (replicated on shapes: it needs a module object), ``blocks.linear.prefill_route``
and ``nax_prefill`` eligibility (enabled as on an M5). Output: one JSON document, rows per (model, region, role).

    nax_census.py --out census.json NAME=DIR [NAME=DIR ...]
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4, "I8": 1, "U8": 1}
ROLE = re.compile(r"\.([A-Za-z0-9_]+)$")


def read_headers(model_dir: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """tensor name -> (dtype, shape) from every *.safetensors header in the directory."""
    out: dict[str, tuple[str, tuple[int, ...]]] = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        with f.open("rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            head = json.loads(fh.read(n))
        for name, meta in head.items():
            if name != "__metadata__":
                out[name] = (meta["dtype"], tuple(meta["shape"]))
    return out


def group_modules(tensors: dict) -> dict[str, dict[str, tuple]]:
    """module path -> {leaf: (dtype, shape)} for names ending .weight / .scales / .biases / .bias."""
    mods: dict[str, dict[str, tuple]] = defaultdict(dict)
    for name, meta in tensors.items():
        base, _, leaf = name.rpartition(".")
        if leaf in ("weight", "scales", "biases", "bias"):
            mods[base][leaf] = meta
    return mods


def region_of(path: str) -> str:
    low = path.lower()
    if (
        "vision" in low
        or "visual" in low
        or "image_encoder" in low
        or "audio_tower" in low
        or "audio_encoder" in low
    ):
        return "vision/audio tower"
    if low.startswith(("mtp", "language_model.mtp", "model.mtp")) or ".mtp." in low:
        return "mtp head"
    if "lm_head" in low:
        return "lm_head"
    if "embed" in low:
        return "embedding"
    return "decoder"


def role_of(path: str) -> str:
    leaf = path.rsplit(".", 1)[-1]
    parent = path.rsplit(".", 2)[-2] if path.count(".") >= 1 else ""
    if "switch_mlp" in path or ".experts." in path:
        return f"expert {leaf}"
    if "shared_expert" in path:
        return f"shared_expert {leaf}"
    if "hyper_connection" in path:
        return "hyper_connection"
    if ".ple." in path or "per_layer" in path:
        return "ple"
    if re.search(r"\.mlp\.gate$", path) or leaf in ("router", "gate") and "mlp" in path:
        return "router gate"
    return leaf if leaf not in ("proj", "fc1", "fc2") else f"{parent}.{leaf}"


def bits_group(path: str, cfg: dict, default: tuple[int, int]) -> tuple[int, int, str]:
    q = (
        cfg.get("quantization")
        or (cfg.get("text_config") or {}).get("quantization")
        or {}
    )
    spec = q.get(path)
    if isinstance(spec, dict):
        return (
            int(spec.get("bits", default[0])),
            int(spec.get("group_size", default[1])),
            str(spec.get("mode", q.get("mode", "affine"))),
        )
    return default[0], default[1], str(q.get("mode", "affine"))


def lane_eligible(
    bits: int,
    group: int,
    mode: str,
    n: int,
    k: int,
    has_biases: bool,
    scales_dtype: str,
) -> tuple[bool, str]:
    """``blocks.linear.eligible`` on shapes. The kernel readiness (``lane_qmm.ready``) is the M5's."""
    from yunshu_engine.kernels.tensorfold import lane_qmm

    if mode != "affine":
        return False, f"mode {mode}"
    if not has_biases or scales_dtype != "BF16":
        return False, "no biases or scales not bf16"
    g = group // 2 if group == 128 else group
    if not lane_qmm.readable(bits, g):
        return False, f"{bits}-bit group {group} not readable"
    tiled = n % lane_qmm.NT == 0
    if not (k % group == 0 and k % 64 == 0 and n % 4 == 0):
        return False, f"shape n={n} k={k} not a multiple (k%64, n%4)"
    if not lane_qmm.slice_offset_ok(n, k, bits, tiled=tiled):
        return False, "weight slice offset >= 2 GiB"
    return True, "tiled" if tiled else "untiled"


def prefill_kernel(bits: int, group: int, n: int, k: int, m: int) -> str:
    """The route one m-row prompt span takes (``blocks.linear.prefill_route``), NAX prefill enabled as on an M5."""
    from yunshu_engine.blocks import linear
    from yunshu_engine.kernels import nax_prefill

    previous = nax_prefill._enabled
    nax_prefill._enabled = True  # as on an M5; put back, or the next test in this process prefills through NAX
    try:
        g = group // 2 if group == 128 else group
        tiled = n % 32 == 0
        return linear.prefill_route(m, k, n, bits, g, tiled).value
    finally:
        nax_prefill._enabled = previous


def census(name: str, model_dir: Path) -> list[dict]:
    cfg = json.loads((model_dir / "config.json").read_text())
    q = (
        cfg.get("quantization")
        or (cfg.get("text_config") or {}).get("quantization")
        or {}
    )
    default = (int(q.get("bits", 0)), int(q.get("group_size", 64)))
    mods = group_modules(read_headers(model_dir))
    rows: dict[tuple, dict] = {}
    for path, leaves in sorted(mods.items()):
        w = leaves.get("weight")
        if w is None or len(w[1]) < 2:
            continue
        region, role = region_of(path), role_of(path)
        if "scales" in leaves:
            bits, group, mode = bits_group(path, cfg, default)
            shape = w[1]
            if len(shape) == 3:
                kind, n, k = "quantized 3-D experts", shape[1], shape[2] * 32 // bits
                ok, why = (
                    False,
                    "3-D expert tensor (QuantizedSwitchLinear, not nn.QuantizedLinear)",
                )
            else:
                kind, n, k = "quantized linear", shape[0], shape[1] * 32 // bits
                if region == "embedding":
                    kind = "quantized embedding"
                ok, why = lane_eligible(
                    bits, group, mode, n, k, "biases" in leaves, leaves["scales"][0]
                )
            key = (region, role, kind)
        else:
            dt = w[0]
            n, k = w[1][0], int(w[1][-1])
            bits = group = 0
            kind, ok, why = f"float {dt} linear", False, "float weight: stock GEMM"
            if region == "embedding":
                kind = f"float {dt} embedding"
            key = (region, role, kind)
        r = rows.setdefault(
            key,
            {
                "model": name,
                "region": region,
                "role": role,
                "kind": kind,
                "count": 0,
                "bits": set(),
                "shapes": defaultdict(int),
                "eligible": 0,
                "why": defaultdict(int),
                "prefill2048": defaultdict(int),
            },
        )
        r["count"] += 1
        r["bits"].add(bits)
        r["shapes"][(n, k)] += 1
        r["eligible"] += int(ok)
        r["why"][why] += 1
        if kind == "quantized linear" and ok:
            r["prefill2048"][prefill_kernel(bits, group, n, k, 2048)] += 1
    out = []
    for r in rows.values():
        r["bits"] = sorted(r["bits"])
        r["shapes"] = [
            [list(s), c]
            for s, c in sorted(r["shapes"].items(), key=lambda x: -x[1])[:6]
        ]
        r["why"] = dict(r["why"])
        r["prefill2048"] = dict(r["prefill2048"])
        out.append(r)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("specs", nargs="+", help="NAME=DIR")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    doc: dict = {"models": {}}
    for spec in a.specs:
        name, _, d = spec.partition("=")
        doc["models"][name] = census(name, Path(d))
        print(
            f"{name}: {sum(r['count'] for r in doc['models'][name])} weight modules",
            flush=True,
        )
    try:
        from yunshu_engine.kernels import nax_prefill
        from yunshu_engine.kernels.tensorfold import lane_qmm

        doc["device"] = {
            "lane_qmm_ready": bool(lane_qmm.ready()),
            "nax_prefill_enable": bool(nax_prefill.enable()),
        }
    except Exception as exc:  # noqa: BLE001
        doc["device"] = {"error": str(exc)}
    Path(a.out).write_text(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
