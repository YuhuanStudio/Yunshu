"""Where bf16 arithmetic moves the Fish Thinker, one operation at a time (and the quantized gather of a served
checkpoint the same way).

Truth is the same module run on the CPU stream in fp32. All variants are fed identical fp32 inputs, taken from
an exact teacher chain (``MLX_ENABLE_TF32=0``) and reused by the second process (TF32 on, the server's default).
For each operation: ``rounding`` is the exact result on bf16-rounded inputs (what bf16 costs by itself), ``gpu``
the GPU kernel on the same bf16 inputs, ``kernel`` the distance between those two (loss the kernel adds), and
``gpu_fp32`` the GPU kernel on fp32 inputs. Errors are relative to the truth's norm.

Run on gpuq: the parent process starts one child per TF32 setting.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ATTENTION_LAYERS = (3, 39)
MOE_LAYERS = (1, 39)


def quantization_of(in_dim: int, weight_last: int, scales_last: int) -> tuple[int, int]:
    """``(bits, group_size)`` of a quantized projection from its packed and scale shapes."""
    bits, rest = divmod(weight_last * 32, in_dim)
    group, rest2 = divmod(in_dim, scales_last)
    if rest or rest2:
        raise ValueError(
            f"not a quantized layout: {in_dim}, {weight_last}, {scales_last}"
        )
    return bits, group


def load_script(name: str, folder: str = "research"):
    spec = importlib.util.spec_from_file_location(
        name, REPO / "scripts" / folder / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def child(args):
    sys.path.insert(0, str(REPO / "python"))
    quality = load_script("fish_thinker_quality")
    parity = load_script("check_fish_thinker_parity", "realmodel")

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.arch import fish_omni

    fish_omni.install()
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeDecoderLayer

    from yunshu_engine.arch.fish_omni.processor import FishThinkerProcessor
    from yunshu_engine.arch.fish_omni.vlm import ModelConfig

    config = json.loads((args.converted / "config.json").read_text())
    text = ModelConfig.from_dict(config).text_config
    source = parity.Source(args.source)
    f32, b16 = mx.float32, mx.bfloat16
    out: dict = {"tf32": os.environ.get("MLX_ENABLE_TF32", "1")}

    def widen(x):
        return x.astype(f32) if mx.issubdtype(x.dtype, mx.floating) else x

    def host(x):
        mx.eval(x)
        return np.array(x.astype(f32))

    def err(got, want):
        return round(quality.relative_error(host(got), want), 6)

    def teacher_layer(i):
        layer = Qwen3_5MoeDecoderLayer(text, i)
        layer.load_weights(parity.reference_layer_weights(mx, source, i), strict=True)
        layer.apply(widen)
        return layer

    def mixer(layer, x):
        y = layer.input_layernorm(x)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(x.shape[1]).astype(
            x.dtype
        )
        if layer.is_linear:
            return layer.linear_attn(y, mask, None)
        return layer.self_attn(y, mask=mask, cache=KVCache())

    wanted = sorted(set(ATTENTION_LAYERS + MOE_LAYERS))
    if args.inputs.exists():
        saved = dict(np.load(args.inputs))
    else:
        tokenizer = FishThinkerProcessor.from_pretrained(str(args.converted)).tokenizer
        ids = quality.chunks_of(
            [tokenizer.encode((REPO / f).read_text()) for f in quality.CORPUS], 512, 1
        )
        table = source.get("model.language_model.embed_tokens.weight")
        h = table[mx.array(ids)].astype(f32)
        saved = {}
        for i in range(max(wanted) + 1):
            layer = teacher_layer(i)
            attended = h + mixer(layer, h)
            normed = layer.post_attention_layernorm(attended)
            if i in wanted:
                saved[f"x{i}"], saved[f"z{i}"] = host(h), host(normed)
            h = attended + layer.mlp(normed)
            mx.eval(h)
            del layer
            mx.clear_cache()
        np.savez(args.inputs, **saved)

    # ── attention: the whole mixer, and whether a batch changes it ──
    for i in ATTENTION_LAYERS:
        layer = teacher_layer(i)
        x = mx.array(saved[f"x{i}"])
        mx.set_default_device(mx.cpu)
        truth = host(mixer(layer, x))
        one_cpu = host(mixer(layer, x[:1]))
        mx.set_default_device(mx.gpu)
        residual = float(np.linalg.norm(truth + saved[f"x{i}"]))
        row = {"cpu_batch_of_one": round(quality.relative_error(one_cpu, truth[:1]), 6)}
        for name, t in (("gpu_fp32", f32), ("gpu_bf16", b16)):
            narrow = teacher_layer(i)
            if t == b16:
                narrow.load_weights(
                    parity.reference_layer_weights(mx, source, i), strict=True
                )
                narrow.apply(lambda a: a.astype(b16) if a.dtype == f32 else a)
            batched = host(mixer(narrow, x.astype(t)))
            alone = np.concatenate(
                [host(mixer(narrow, x[j : j + 1].astype(t))) for j in range(x.shape[0])]
            )
            diff = float(np.linalg.norm(batched - truth))
            row[name] = {
                "batched": round(diff / float(np.linalg.norm(truth)), 6),
                "one_at_a_time": round(quality.relative_error(alone, truth), 6),
                "against_residual": round(diff / residual, 6),
            }
        row["output_over_residual"] = round(float(np.linalg.norm(truth)) / residual, 6)
        out[f"attention_{i}"] = row
        print(json.dumps({f"attention_{i}": row}), flush=True)
        del layer
        mx.clear_cache()

    # ── MoE: one operation at a time, on the first window ──
    for i in MOE_LAYERS:
        layer = teacher_layer(i)
        moe = layer.mlp
        z = mx.array(saved[f"z{i}"][:1])
        mx.set_default_device(mx.cpu)
        gates = mx.softmax(moe.gate(z), axis=-1, precise=True)
        k = moe.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if moe.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        mx.eval(inds, scores)
        sw, shared = moe.switch_mlp, moe.shared_expert
        wide = z[..., None, None, :]

        def act(g, u):
            return nn.silu(g) * u

        steps = {
            "gate_proj": (lambda a: sw.gate_proj(a, inds), [wide]),
            "up_proj": (lambda a: sw.up_proj(a, inds), [wide]),
        }
        truth = {}
        for name, (fn, inputs) in steps.items():
            truth[name] = fn(*inputs)
        steps["silu_product"] = (act, [truth["gate_proj"], truth["up_proj"]])
        truth["silu_product"] = act(truth["gate_proj"], truth["up_proj"])
        steps["down_proj"] = (lambda a: sw.down_proj(a, inds), [truth["silu_product"]])
        truth["down_proj"] = sw.down_proj(truth["silu_product"], inds)
        down = truth["down_proj"].squeeze(-2)
        steps["weighted_sum"] = (
            lambda y, s: (y * s[..., None]).sum(axis=-2),
            [down, scores],
        )
        truth["weighted_sum"] = steps["weighted_sum"][0](down, scores)
        steps["shared_expert"] = (shared, [z])
        truth["shared_expert"] = shared(z)
        steps["whole_moe"] = (moe, [z])
        truth["whole_moe"] = moe(z)
        mx.eval(*truth.values())
        want = {k_: host(v) for k_, v in truth.items()}
        rounded_exact = {}
        for name, (fn, inputs) in steps.items():
            narrow = [a.astype(b16).astype(f32) for a in inputs]
            rounded_exact[name] = host(fn(*narrow))
        mx.set_default_device(mx.gpu)

        half = teacher_layer(i)
        half.load_weights(parity.reference_layer_weights(mx, source, i), strict=True)
        half.apply(lambda a: a.astype(b16) if a.dtype == f32 else a)
        half_sw, half_shared = half.mlp.switch_mlp, half.mlp.shared_expert
        bf16_steps = {
            "gate_proj": lambda a: half_sw.gate_proj(a, inds),
            "up_proj": lambda a: half_sw.up_proj(a, inds),
            "down_proj": lambda a: half_sw.down_proj(a, inds),
            "shared_expert": half_shared,
            "whole_moe": half.mlp,
        }
        row = {}
        for name, (fn, inputs) in steps.items():
            gpu = bf16_steps.get(name, fn)(*[a.astype(b16) for a in inputs])
            got = host(gpu)
            row[name] = {
                "rounding": round(
                    quality.relative_error(rounded_exact[name], want[name]), 6
                ),
                "gpu": round(quality.relative_error(got, want[name]), 6),
                "kernel": round(quality.relative_error(got, rounded_exact[name]), 6),
                "gpu_fp32": err(fn(*inputs), want[name]),
                "output_dtype": str(gpu.dtype),
            }
        # candidates: which part of the chain would have to be fp32
        a = z.astype(b16)[..., None, None, :]
        g, u = half_sw.gate_proj(a, inds), half_sw.up_proj(a, inds)
        product = act(g.astype(f32), u.astype(f32))
        for name, down_in in (
            ("chain_bf16", act(g, u)),
            ("chain_product_fp32", product),
            ("chain_product_fp32_down_bf16_input", product.astype(b16)),
        ):
            y = half_sw.down_proj(down_in, inds).squeeze(-2)
            total = (y * scores[..., None]).sum(axis=-2)
            total = total + mx.sigmoid(
                half.mlp.shared_expert_gate(z.astype(b16))
            ) * half_shared(z.astype(b16))
            row[name] = err(total, want["whole_moe"])
        out[f"moe_{i}"] = row
        print(json.dumps({f"moe_{i}": row}), flush=True)
        if i == MOE_LAYERS[0]:
            gather_inputs = (z, inds)
        del layer, half
        mx.clear_cache()

    # ── quantized matmuls of served checkpoints: stock kernels (the grouped prefill kernel is certified bit-equal) ──
    z, inds = gather_inputs
    for label, path in (("thinker_4bit", args.converted), ("qwen4_oq4e", args.served)):
        weights = parity.Source(path)
        keys = [
            k for k in weights.map if ".layers.1." in k and k.endswith("_proj.scales")
        ]
        row = {}
        for key in sorted(keys):
            prefix = key.removesuffix(".scales")
            w, s, b = (
                weights.get(f"{prefix}.{n}") for n in ("weight", "scales", "biases")
            )
            x = z[0, :256]
            if prefix.endswith(
                "down_proj"
            ):  # reads the inner width: the up projection's output rows
                inner = weights.get(
                    f"{prefix.removesuffix('down_proj')}up_proj.weight"
                ).shape[-2]
                x = mx.random.normal((256, inner), key=mx.random.key(5))
            bits, group = quantization_of(x.shape[-1], w.shape[-1], s.shape[-1])
            routed = w.ndim == 3
            lhs = x[:, None, None, :] if routed else x
            picks = inds[0, :256].astype(mx.uint32)

            def apply(matrix, a):
                if routed:
                    return mx.gather_mm(a, matrix.swapaxes(-1, -2), rhs_indices=picks)
                return mx.matmul(a, matrix.T)

            mx.set_default_device(mx.cpu)
            dense = mx.dequantize(w, s, b, group_size=group, bits=bits, dtype=f32)
            want = host(apply(dense, lhs))
            rounded = host(apply(dense, lhs.astype(b16).astype(f32)))
            mx.set_default_device(mx.gpu)

            def quantized(a):
                if routed:
                    return mx.gather_quantized_mm(
                        a,
                        w,
                        s,
                        b,
                        rhs_indices=picks,
                        transpose=True,
                        group_size=group,
                        bits=bits,
                    )
                return mx.quantized_matmul(
                    a, w, s, b, transpose=True, group_size=group, bits=bits
                )

            got = host(quantized(lhs.astype(b16)))
            row[prefix.split(".layers.1.")[1]] = {
                "bits": bits,
                "group": group,
                "rounding": round(quality.relative_error(rounded, want), 6),
                "gpu": round(quality.relative_error(got, want), 6),
                "kernel": round(quality.relative_error(got, rounded), 6),
                "gpu_fp32": err(quantized(lhs), want),
            }
            del dense
            mx.clear_cache()
        out[label] = row
        print(json.dumps({label: row}), flush=True)
    args.out.write_text(json.dumps(out, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the bf16 Thinker")
    parser.add_argument("converted", type=Path, help="the 4-bit Thinker")
    parser.add_argument("served", type=Path, help="a served quantized MoE checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    inputs = args.out.with_suffix(".inputs.npz")
    inputs.unlink(missing_ok=True)
    merged = {}
    for tf32 in ("0", "1"):
        part = args.out.with_suffix(f".tf32-{tf32}.json")
        subprocess.run(
            [
                sys.executable,
                __file__,
                str(args.source),
                str(args.converted),
                str(args.served),
                "--out",
                str(part),
                "--inputs",
                str(inputs),
                "--child",
            ],
            env={**os.environ, "MLX_ENABLE_TF32": tf32},
            check=True,
        )
        merged[f"tf32_{tf32}"] = json.loads(part.read_text())
    inputs.unlink(missing_ok=True)
    args.out.write_text(json.dumps(merged, indent=1))


if __name__ == "__main__":
    main()
