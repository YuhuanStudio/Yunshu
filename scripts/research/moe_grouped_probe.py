"""Does the shared grouped-GEMM prefill equal a checkpoint's own routed experts, bit for bit, on this machine?

For each model directory it loads ONLY the first MoE layer's switch weights into the stock ``SwitchGLU`` (no full model
load), runs the load self-test (``moe_prefill.certify``), and then compares the owned switch call with the stock call at
several route counts and expert distributions. Exit 1 when a difference is found, or when a layout the path should
read is refused. Run through gpuq.

    gpuq submit --priority -1 --mem-gb 6 -- python scripts/research/moe_grouped_probe.py MODEL_DIR [...]
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

PARTS = ("up_proj", "gate_proj", "down_proj")
_KEY = re.compile(r"^(?P<prefix>.*\.layers\.0\.mlp\.switch_mlp)\.up_proj\.weight$")


def switch_prefix(keys) -> str | None:
    """The first decoder layer's ``switch_mlp`` prefix among ``keys`` (not the MTP head's), or None."""
    for key in sorted(keys):
        m = _KEY.match(key)
        if m and not key.startswith("mtp."):
            return m["prefix"]
    return None


def load_switch(model_dir: Path):
    import mlx.core as mx
    from mlx_vlm.models.switch_layers import SwitchGLU

    weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    prefix = switch_prefix(weight_map)
    if prefix is None:
        raise SystemExit(f"{model_dir}: no layers.0.mlp.switch_mlp")
    files = {
        f: mx.load(str(model_dir / f))
        for f in {v for k, v in weight_map.items() if k.startswith(prefix + ".")}
    }
    w = {
        k[len(prefix) + 1 :]: files[f][k]
        for k, f in weight_map.items()
        if k.startswith(prefix + ".")
    }
    experts, inter, _ = w["up_proj.weight"].shape
    hidden = w["up_proj.scales"].shape[-1] * 64
    sw = SwitchGLU(hidden, inter, experts)
    for part in PARTS:
        setattr(sw, part, getattr(sw, part).to_quantized(64, 4, "affine"))
        for name in ("weight", "scales", "biases"):
            setattr(getattr(sw, part), name, w[f"{part}.{name}"])
    sw.eval()
    mx.eval(sw.parameters())
    return sw, hidden, experts


def probe(model_dir: Path) -> dict:
    import mlx.core as mx

    from yunshu_engine import engagement
    from yunshu_engine.blocks import mlp_experts, owned
    from yunshu_engine.kernels import moe_prefill

    sw, hidden, experts = load_switch(model_dir)
    out = {"model": model_dir.name, "experts": experts, "hidden": hidden}
    out["floor"] = floor = moe_prefill.route_floor(experts)
    t0 = time.perf_counter()
    out["refused"] = moe_prefill.certify(sw)
    out["self_test_s"] = round(time.perf_counter() - t0, 3)
    if out["refused"] is not None:
        return out
    owned.own(sw, mlp_experts.FusedSwitch)
    stock = owned.base_class(type(sw)).__call__
    cases = []
    k = 8
    for seed, (routes, spread) in enumerate(
        (r, s)
        for r in (floor, floor + 8, floor + 512, 2 * floor, 8 * floor)
        for s in ("uniform", "hot", "few")
    ):
        keys = mx.random.split(mx.random.key(seed), 2)
        length = routes // k
        x = (mx.random.normal((1, length, hidden), key=keys[0]) * 0.8).astype(
            mx.bfloat16
        )
        top = {"uniform": experts, "hot": 2, "few": experts}[spread]
        inds = mx.random.randint(0, top, (1, length, k), key=keys[1])
        if spread == "few":  # most routes on one expert, the rest one or two each
            flat = inds.reshape(-1)
            flat = mx.where(mx.arange(flat.size) % 16 == 0, flat, 0)
            inds = flat.reshape(1, length, k)
        inds = inds.astype(mx.uint32)
        want = stock(sw, x, inds)
        before = engagement.snapshot().get("moe_prefill_grouped", {}).get("count", 0)
        got = sw(x, inds)
        mx.eval(want, got)
        after = engagement.snapshot().get("moe_prefill_grouped", {}).get("count", 0)
        cases.append(
            {
                "routes": int(inds.size),
                "spread": spread,
                "engaged": after - before,
                "equal": bool(
                    got.dtype == want.dtype and mx.array_equal(got, want).item()
                ),
            }
        )
    out["cases"] = cases
    return out


def failed(result: dict) -> bool:
    if result["refused"] is not None:
        return result["refused"] != "device_caps"
    return not all(c["equal"] and c["engaged"] == 1 for c in result["cases"])


def main(argv: list[str]) -> int:
    bad = False
    for arg in argv:
        result = probe(Path(arg))
        print(json.dumps(result), flush=True)
        if failed(result):
            bad = True
            break
    return int(bad)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
