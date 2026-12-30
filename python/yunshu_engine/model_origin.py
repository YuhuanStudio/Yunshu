"""Where a checkpoint comes from, as its own files say: licence, the model it was made from, languages, and the precision and
width its weights really have. Reads the README's front matter and the safetensors headers; nothing is guessed and nothing
downloaded. A fact the files do not hold is None, so a page can leave it out instead of inventing it."""

from __future__ import annotations

import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

_WIDTHS = (2, 3, 4, 5, 6, 8)
_FLOATS = {
    "BF16": "bf16",
    "F16": "fp16",
    "F32": "fp32",
    "F64": "fp64",
    "F8_E4M3": "fp8",
}
# An n-gram table (Qwen4, Flash-Next) is looked up, not computed with: 41 billion entries beside a 35B model.
_LOOKUP = ".ngram_embedding."
_NPY_FLOATS = {"f2": "F16", "f4": "F32", "f8": "F64"}


def front_matter(model_path: Path) -> dict[str, Any]:
    """The README's YAML header, {} when there is none or it does not parse."""
    try:
        text = (model_path / "README.md").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    m = re.match(r"^---[ \t]*\n(.*?)\n---[ \t]*(?:\n|$)", text, re.DOTALL)
    if not m:
        return {}
    import yaml

    try:
        data = yaml.safe_load(m.group(1))
    except yaml.YAMLError:
        return {}
    return data if isinstance(data, dict) else {}


def _words(value: Any) -> list[str]:
    items = value if isinstance(value, list) else [value]
    # YAML reads the language code ``no`` as False
    return [
        ("no" if x is False else str(x)).strip() for x in items if x not in (None, "")
    ]


def origin(model_path: Path) -> dict[str, Any]:
    """``{"license", "license_name", "license_link", "license_file", "base_model", "languages"}``."""
    head = front_matter(model_path)
    licence = _words(head.get("license"))
    files = [p.name for p in sorted(model_path.glob("LICEN[CS]E*")) if p.is_file()]
    return {
        "license": licence[0] if licence else None,
        "license_name": str(head["license_name"]) if head.get("license_name") else None,
        "license_link": str(head["license_link"]) if head.get("license_link") else None,
        "license_file": files[0] if files else None,
        "base_model": [b for b in _words(head.get("base_model")) if "/" in b],
        "languages": _words(head.get("language")),
    }


def packed_bits(
    weight: dict, scales: dict, group_size: int | None = None
) -> int | None:
    """The width of a packed weight from its shape and its scales': a row of K weights is ``K * bits / 32`` words and has
    ``K / group`` scales. The config's own figure is a default that mixed-precision checkpoints override per layer."""
    try:
        words, groups = int(weight["shape"][-1]), int(scales["shape"][-1])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if groups <= 0:
        return None
    if scales.get("dtype") == "U8":  # MXFP: one exponent byte for 32 weights
        bits = 32 * words // (groups * 32)
        return bits if bits in _WIDTHS else None
    for group in dict.fromkeys([group_size or 64, 64, 32, 128]):
        bits, rest = divmod(32 * words, groups * group)
        if not rest and bits in _WIDTHS:
            return bits
    return None


def width_of(name: str, header: dict, quant: dict | None) -> int | None:
    """The width of the packed weight ``name``: the config's word for this layer, else what its shape says, else the
    config's default. None when it is not packed."""
    meta = header[name]
    if meta.get("dtype") != "U32":
        return None
    layer = name.removesuffix(".weight")
    scales = header.get(layer + ".scales")
    if not isinstance(scales, dict) and not quant:
        return None
    own = (quant or {}).get(layer)
    if isinstance(own, dict) and own.get("bits"):
        return int(own["bits"])
    found = scales and packed_bits(meta, scales, (quant or {}).get("group_size"))
    return found or int((quant or {}).get("bits") or 4)


def is_lookup(name: str) -> bool:
    return _LOOKUP in name


def precision(headers: list[dict], quant: dict | None = None) -> dict[str, Any]:
    """``{"dtype": the float type most of the unpacked weights have, "bits": {width: weights}}`` over all headers, lookup
    tables left out. ``quant``: the config's own ``quantization`` block."""
    floats: Counter[str] = Counter()
    widths: Counter[int] = Counter()
    for header in headers:
        for name, meta in header.items():
            if (
                name == "__metadata__"
                or not isinstance(meta, dict)
                or name.endswith((".scales", ".biases"))
                or is_lookup(name)
            ):
                continue
            n = 1
            for d in meta.get("shape") or []:
                n *= int(d)
            if bits := width_of(name, header, quant):
                widths[bits] += n * 32 // bits
            elif meta.get("dtype") in _FLOATS:
                floats[_FLOATS[meta["dtype"]]] += n
    return {
        "dtype": floats.most_common(1)[0][0] if floats else None,
        "bits": dict(widths.most_common()),
    }


def npz_header(path: Path) -> dict[str, dict]:
    """An ``.npz`` file's arrays as safetensors headers name them (whisper ships one); {} when it is unreadable."""
    from numpy.lib import format as npy

    out: dict[str, dict] = {}
    try:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                with z.open(name) as f:
                    version = npy.read_magic(f)
                    read = (
                        npy.read_array_header_1_0
                        if version == (1, 0)
                        else npy.read_array_header_2_0
                    )
                    shape, _, dtype = read(f)
                out[name.removesuffix(".npy")] = {
                    "shape": list(shape),
                    "dtype": _NPY_FLOATS.get(dtype.str[1:], dtype.str[1:].upper()),
                }
    except (OSError, ValueError, zipfile.BadZipFile):
        return {}
    return out
