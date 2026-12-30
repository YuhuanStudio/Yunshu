"""Record what the two vendored ``qwen35_gdn_prework`` sources build, for merging them into one source.

Records every ``metal_kernel`` (name, inputs, outputs, header and source hashes) that the sources' zero-argument kernel builders create,
the module-level scalar constants, the function names and the hashes of the long upper-case source strings. CPU only: a metal_kernel
object is lazy, nothing compiles or runs. The recorded sets are the parity oracle (``fixtures/gdn_prework_kernels.json``)."""

from __future__ import annotations

import hashlib
import importlib

import mlx.core as mx

MODULES = {
    "q8": "yunshu_engine.kernels.omlx.gdn_prework",
    "q4": "yunshu_engine.kernels.omlx_q4.gdn_prework",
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
    """``record_in_process`` in a fresh interpreter when the module is already imported: importing it builds kernels
    of its own and of upstream modules, which an earlier test in this process would have done before the spy."""
    import json
    import os
    import subprocess
    import sys

    if module_name not in sys.modules:
        return record_in_process(module_name)
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.abspath(os.path.join(here, "..", "..", "python"))
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([src, here, os.environ.get("PYTHONPATH", "")]),
    }
    code = (
        "import mlx.core as mx; mx.set_default_device(mx.cpu); "
        "import json, sys, gdn_prework_record as r; "
        "print('RECORD ' + json.dumps(r.record_in_process(sys.argv[1])))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, module_name],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    ).stdout
    return json.loads(
        next(ln for ln in out.splitlines() if ln.startswith("RECORD "))[7:]
    )


def record_in_process(module_name: str) -> dict:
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
    for name in (
        *BUILDERS,
        "_qwen4_verify_step_kernel",
    ):  # functools-cached builders keep what an earlier test built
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
