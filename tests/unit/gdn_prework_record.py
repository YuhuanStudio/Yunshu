"""Record what the two vendored ``qwen35_gdn_prework`` sources build, for merging them into one source.

Records every ``metal_kernel`` (name, inputs, outputs, header and source hashes) that the sources' zero-argument kernel builders create,
the module-level scalar constants, the function names and the hashes of the long upper-case source strings. CPU only: a metal_kernel
object is lazy, nothing compiles or runs. The recorded sets are the parity oracle (``fixtures/gdn_prework_kernels.json``)."""

from __future__ import annotations

import hashlib
import importlib

import mlx.core as mx

MODULES = {
    "q8": "yunshu_engine.arch.qwen35.kernels.omlx.qwen35_gdn_prework",
    "q4": "yunshu_engine.arch.qwen35.kernels.omlx_q4.qwen35_gdn_prework",
}
BUILDERS = [
    "_kernel",
    "_qwen4_decode_kernel",
    "_qwen4_prefill_kernels",
    "_qwen4_norm_gate_kernel",
    "_qwen4_decode_step_kernel",
    "_qwen4_batch_decode_step_kernel",
]


def _digest(text) -> str:
    return hashlib.sha256((text or "").encode()).hexdigest()[:16]


def record(module_name: str) -> dict:
    module = importlib.import_module(module_name)
    made: list[dict] = []
    real = mx.fast.metal_kernel

    def spy(**kw):
        made.append(
            {
                "name": kw.get("name"),
                "inputs": list(kw.get("input_names", [])),
                "outputs": list(kw.get("output_names", [])),
                "header": _digest(kw.get("header")),
                "source": _digest(kw.get("source")),
            }
        )
        return real(**kw)

    for attr in list(vars(module)):
        if (
            attr.startswith("_")
            and attr.isupper()
            and attr.endswith(("KERNEL", "KERNELS"))
        ):
            value = getattr(module, attr)
            if isinstance(value, dict):
                value.clear()
            else:
                setattr(module, attr, None)
    mx.fast.metal_kernel = spy
    for name in (*BUILDERS, "_qwen4_verify_step_kernel"):  # functools-cached builders keep what an earlier test built
        clear = getattr(getattr(module, name, None), "cache_clear", None)
        if clear is not None:
            clear()
    try:
        for name in BUILDERS:
            if hasattr(module, name):
                getattr(module, name)()
        if hasattr(module, "_qwen4_verify_step_kernel"):
            for states in (False, True):
                module._qwen4_verify_step_kernel(states)
    finally:
        mx.fast.metal_kernel = real
    constants = {
        k: v
        for k, v in vars(module).items()
        if not k.startswith("__") and isinstance(v, (bool, int, float))
    }
    functions = sorted(
        k
        for k, v in vars(module).items()
        if callable(v) and getattr(v, "__module__", None) == module.__name__
    )
    return {
        "kernels": sorted(made, key=lambda d: (d["name"], d["source"])),
        "constants": dict(sorted(constants.items())),
        "functions": functions,
        "sources": {
            k: _digest(v)
            for k, v in sorted(vars(module).items())
            if isinstance(v, str) and len(v) > 200 and k.isupper()
        },
    }
