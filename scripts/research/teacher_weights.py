"""Is the float32 teacher exact in its weights? Its own modules against a calculation by hand in float64.

    teacher_weights.py --model DIR [--arch applegpu_g16s]

The packed codes, scales and biases are read from the safetensors files with numpy and multiplied out in float64 (a bf16 scale is exact there).
Compared: (1) the teacher's module (``kldcap.teacher``: float32 input, float32 scales, native quantized matmul); (2) MLX's quantized matmul as it is
served (bf16 input and scales); (3) the same input, the weights dequantized in bf16 first. ``--arch`` names another GPU generation to MLX, so that
it takes its kernels without tensor units. Then the time of (1) and (2)."""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python")]
os.environ["MLX_ENABLE_TF32"] = "0"


class Files:
    """Tensors of a checkpoint by name, as numpy arrays (bf16 widened to float32)."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.where = json.loads((folder / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.heads: dict = {}

    def __call__(self, name: str, part=slice(None)):
        import numpy as np

        path = self.folder / self.where[name]
        if path not in self.heads:
            with path.open("rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.heads[path] = (8 + n, json.loads(f.read(n)))
        base, head = self.heads[path]
        t = head[name]
        kind = {"U32": "<u4", "BF16": "<u2", "F32": "<f4"}[t["dtype"]]
        a = np.memmap(path, kind, "r", base + t["data_offsets"][0], tuple(t["shape"]))[
            part
        ]
        if t["dtype"] == "BF16":
            a = (np.asarray(a).astype(np.uint32) << 16).view(np.float32)
        return np.asarray(a)

    def weights(self, name: str, size: int, part=slice(None)):
        """(float64 weights by hand, bits) of a tensor quantized in groups of ``size``."""
        import numpy as np

        w, s, b = (self(f"{name}.{k}", part) for k in ("weight", "scales", "biases"))
        width = s.shape[-1] * size
        bits = w.shape[-1] * 32 // width
        raw = np.unpackbits(
            np.ascontiguousarray(w).view(np.uint8), axis=-1, bitorder="little"
        )
        codes = raw.reshape(*w.shape[:-1], width, bits) @ (1 << np.arange(bits))
        wide = codes * np.repeat(s.astype(np.float64), size, -1) + np.repeat(
            b.astype(np.float64), size, -1
        )
        return wide, bits


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--arch")
    a = p.parse_args()
    if a.arch:
        os.environ["MLX_METAL_GPU_ARCH"] = a.arch
    import mlx.core as mx
    import numpy as np
    from kldcap import teacher

    print("architecture", mx.device_info().get("architecture"), flush=True)
    t = teacher.Teacher(a.model)
    files = Files(Path(a.model))
    rng = np.random.default_rng(0)
    bf, fp = mx.bfloat16, mx.float32
    worst = 0.0

    def far(y, y0):
        return float(
            np.linalg.norm(np.asarray(y, np.float64) - y0) / np.linalg.norm(y0)
        )

    lm = t.lm
    linears = {
        "lm_head": lm.lm_head,
        "model.layers.5.linear_attn.in_proj_qkv": lm.model.layers[
            5
        ].linear_attn.in_proj_qkv,
        "model.layers.5.linear_attn.out_proj": lm.model.layers[5].linear_attn.out_proj,
        "model.layers.5.attn_hyper_connection.input_mix_weight_down": lm.model.layers[
            5
        ].attn_hyper_connection.input_mix_weight_down,
        "model.layers.5.attn_hyper_connection.input_mix_weight_up": lm.model.layers[
            5
        ].attn_hyper_connection.input_mix_weight_up,
        "model.layers.5.mlp.shared_expert.up_proj": lm.model.layers[
            5
        ].mlp.shared_expert.up_proj,
        "model.layers.5.mlp.shared_expert_gate": lm.model.layers[
            5
        ].mlp.shared_expert_gate,
    }
    print(
        "relative error against float64 by hand; x is bf16 everywhere, so all of them have the same exact answer"
    )
    for name, m in linears.items():
        part = slice(0, 4096)
        size = m.group_size
        w, bits = files.weights(f"language_model.{name}", size, part)
        if m.scales.dtype != fp or m.biases.dtype != fp:
            print(f"NOT WIDENED: {name} {m.scales.dtype}")
            worst = 1.0
        x = mx.array(rng.standard_normal((1024, w.shape[1])).astype(np.float32)).astype(
            bf
        )
        y0 = np.array(x.astype(fp)).astype(np.float64) @ w.T
        s, b = m.scales.astype(bf), m.biases.astype(bf)
        rows = []
        for n in (1, 8, 42, 170, 1024):
            y = np.array(m(x[:n].astype(fp)))[:, part]
            z = mx.quantized_matmul(
                x[:n],
                m.weight,
                s,
                b,
                transpose=True,
                group_size=m.group_size,
                bits=m.bits,
            )
            rows.append(
                f"{n}: {far(y, y0[:n]):.1e} / {far(np.array(z.astype(fp))[:, part], y0[:n]):.1e}"
            )
            worst = max(worst, far(y, y0[:n]))
        d = mx.dequantize(m.weight, s, b, group_size=m.group_size, bits=m.bits)
        print(
            f"{name} ({bits} bit, group {size}, module says {m.bits}/{m.group_size}): rows: teacher / served kernel  {'  '.join(rows)}  | weights: bf16 dequantize {far(np.array(d.astype(fp))[part], w):.1e}, fp32 {far(np.array(mx.dequantize(m.weight, m.scales, m.biases, group_size=m.group_size, bits=m.bits))[part], w):.1e}, {d.dtype}",
            flush=True,
        )
    # the experts (gather) and the two embeddings
    sw = lm.model.layers[5].mlp.switch_mlp.up_proj
    w, bits = files.weights(
        "language_model.model.layers.5.mlp.switch_mlp.up_proj",
        sw.group_size,
        slice(0, 8),
    )
    for n in (1, 170, 1024):
        x = mx.array(rng.standard_normal((n, 1, w.shape[2])).astype(np.float32)).astype(
            bf
        )
        pick = mx.array(np.sort(rng.integers(0, 8, (n, 1)), axis=0).astype(np.uint32))
        y0 = np.einsum(
            "nk,nek->ne",
            np.array(x.astype(fp))[:, 0].astype(np.float64),
            w[np.array(pick)[:, 0]],
        )
        for sort in (False, True):
            y = sw(x[:, None].astype(fp), pick, sorted_indices=sort)
            z = mx.gather_qmm(
                x[:, None],
                sw.weight,
                sw.scales.astype(bf),
                sw.biases.astype(bf),
                rhs_indices=pick,
                transpose=True,
                group_size=sw.group_size,
                bits=sw.bits,
                sorted_indices=sort,
            )
            e = far(np.array(y).reshape(n, -1), y0)
            worst = max(worst, e)
            print(
                f"experts up_proj ({bits} bit) {n} rows, sorted {sort}: teacher {e:.1e}, served kernel {far(np.array(z.astype(fp)).reshape(n, -1), y0):.1e}",
                flush=True,
            )
    ids = rng.integers(0, 248000, 512)
    w, bits = files.weights(
        "language_model.model.embed_tokens", lm.model.embed_tokens.group_size, ids
    )
    e = far(np.array(lm.model.embed_tokens(mx.array(ids))), w)
    ple = next(
        layer.ple for layer in lm.model.layers if "ple" in layer
    ).ple_embedding.ngram_embedding
    shard = ple.shards[0]
    ids = rng.integers(0, 1250000, 512)
    w, pbits = files.weights(
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0",
        shard.group_size,
        ids,
    )
    got = shard(mx.array(ids))
    e2 = far(np.array(got.astype(fp)), w)
    worst = max(worst, e, e2)
    print(
        f"embed_tokens ({bits} bit) {e:.1e}; n-gram table ({pbits} bit, {type(shard).__name__}, {got.dtype}) {e2:.1e}"
    )
    # time of one matmul
    m = linears["model.layers.5.linear_attn.in_proj_qkv"]
    s, b = m.scales.astype(bf), m.biases.astype(bf)
    for n in (42, 170, 1024, 4096):
        x = mx.random.normal((n, m.weight.shape[1] * 32 // m.bits))
        out = {}
        for label, args in (
            ("fp32", (x, m.scales, m.biases)),
            ("bf16", (x.astype(bf), s, b)),
        ):
            mx.eval(args)
            best = 1e9
            for _ in range(5):
                t0 = time.perf_counter()
                mx.eval(
                    [
                        mx.quantized_matmul(
                            args[0] + i,
                            m.weight,
                            *args[1:],
                            transpose=True,
                            group_size=m.group_size,
                            bits=m.bits,
                        )
                        for i in range(8)
                    ]
                )
                best = min(best, time.perf_counter() - t0)
            out[label] = best / 8 * 1e3
        print(
            f"in_proj_qkv {n} rows: fp32 {out['fp32']:.3f} ms, bf16 {out['bf16']:.3f} ms"
        )
    print(
        "TEACHER WEIGHTS EXACT"
        if worst < 1e-5
        else f"TEACHER WEIGHTS OFF BY {worst:.1e}"
    )
    return 0 if worst < 1e-5 else 1


if __name__ == "__main__":
    sys.exit(main())
