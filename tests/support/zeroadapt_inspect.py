"""Print what a census tiny checkpoint contains: ``python -m tests.support.zeroadapt_inspect architecture[@quant] [key-substring]``."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def main() -> int:
    import mlx.core as mx

    from tests.support import zeroadapt_census as census

    mx.set_default_device(mx.cpu)
    spec = sys.argv[1]
    needle = sys.argv[2] if len(sys.argv) > 2 else ""
    arch, _, quant = spec.partition("@")
    out = Path(tempfile.mkdtemp(prefix="zeroadapt-inspect-")) / arch
    why = census.build(arch, out, quant or None)
    if why:
        print("cannot build:", why)
        return 1
    cfg = json.loads((out / "config.json").read_text())
    print(
        "config:",
        {
            k: v
            for k, v in cfg.items()
            if k
            in (
                "model_type",
                "tie_word_embeddings",
                "quantization",
                "num_hidden_layers",
            )
        },
    )
    weights = mx.load(str(out / "model.safetensors"))
    for k in sorted(weights):
        if needle in k:
            print(f"  {k} {weights[k].dtype} {tuple(weights[k].shape)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
