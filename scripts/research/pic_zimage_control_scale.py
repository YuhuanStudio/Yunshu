"""Why the ControlNet picture loses its scene: mflux's own call and ours at three strengths, and mflux's call with the
refiner hints also added in the main transformer (as diffusers does; mflux adds them only inside its control branch).

Also prints how many tensors of the weights file reached a parameter. Needs the GPU: run through gpuq.

    python scripts/research/pic_zimage_control_scale.py --model DIR --controlnet FILE --out DIR
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

from pic_mflux_layer_shots import lines, run_slices

SIZE = 1024
STEPS = 8
SEED = 11
PROMPT = "a wooden cabin with a tree beside it, golden evening light, photograph"
SCALES = (0.5, 0.7, 0.9)


@contextlib.contextmanager
def refiner_hints_in_main(controlled, scale: float):
    """For the block: the hints of the branch's refiner blocks are also added after the main transformer's noise
    refiner layers."""
    transformer, branch = controlled.transformer, controlled.controlnet
    shared = transformer.noise_refiner
    blocks = branch.control_noise_refiner
    seen: dict = {}

    class _Record:
        def __init__(self, block):
            self.block = block

        @property
        def __class__(self):
            return type(self.block)  # mflux asks isinstance of the block

        def __call__(self, *a):
            seen["stack"] = self.block(*a)
            return seen["stack"]

    class _Add:
        def __init__(self, layer, i):
            self.layer, self.i = layer, i

        def __call__(self, **kw):
            return self.layer(**kw) + seen["stack"][self.i] * scale

    branch.__dict__["control_noise_refiner"] = [*blocks[:-1], _Record(blocks[-1])]
    transformer.__dict__["noise_refiner"] = [
        _Add(layer, i) for i, layer in enumerate(shared)
    ]
    try:
        yield
    finally:
        branch.__dict__.pop("control_noise_refiner", None)
        transformer.__dict__.pop("noise_refiner", None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for flag in ("--model", "--controlnet", "--out"):
        ap.add_argument(flag, required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import mlx.core as mx
    from mflux.models.z_image.variants.controlnet.control_types import ControlSpec
    from mflux.models.z_image.variants.z_image import ZImage
    from mlx.utils import tree_flatten

    from yunshu_engine import mflux_layer as layer

    model = ZImage(model_path=args.model)
    controlled = layer.zimage_controlnet(model, args.controlnet)
    own_params = {
        k
        for k, _ in tree_flatten(controlled.controlnet.parameters())
        if "control" in k or "proj" in k
    }
    zero = [
        k
        for k, v in tree_flatten(controlled.controlnet.parameters())
        if "after_proj" in k and not mx.any(v != 0)
    ]
    tensors = len(mx.load(args.controlnet))
    print(
        "RESULT",
        {
            "file_tensors": tensors,
            "branch_control_params": len(own_params),
            "zero_after_proj": zero[:5],
        },
    )
    control = lines(SIZE)
    for scale in SCALES:

        def own(scale=scale):
            return controlled.generate_image(
                seed=SEED,
                prompt=PROMPT,
                controls=[ControlSpec(type=None, image_path=control, strength=1.0)],
                num_inference_steps=STEPS,
                width=SIZE,
                height=SIZE,
                controlnet_strength=scale,
            ).image.convert("RGB")

        a = own()
        a.save(out / f"mflux-{scale}.png")
        b, _ = run_slices(
            layer.zimage_control_steps(
                controlled,
                prompt=PROMPT,
                control=control,
                scale=scale,
                seed=SEED,
                width=SIZE,
                height=SIZE,
                steps=STEPS,
            )
        )
        b.convert("RGB").save(out / f"ours-{scale}.png")
        print(
            "RESULT",
            {
                "scale": scale,
                "ours_equals_mflux": a.tobytes() == b.convert("RGB").tobytes(),
            },
            flush=True,
        )
        with refiner_hints_in_main(controlled, scale):
            own().save(out / f"refiner-{scale}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
