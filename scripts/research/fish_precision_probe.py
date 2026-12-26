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


def positions_of(mx, batch: int, length: int):
    """``[3, B, L]`` rotary positions: one row of them per batch row."""
    return mx.tile(mx.arange(length)[None, None, :], (3, batch, 1))


def spec_of(config: dict, prefix: str, weight_last: int, scales_last: int):
    """``(bits, group_size, input width)`` of one quantized projection, as the checkpoint's config declares it."""
    declared = config["quantization"]
    own = declared.get(prefix) or declared
    bits, group = int(own["bits"]), int(own["group_size"])
    width = weight_last * 32 // bits
    if group * scales_last != width:
        raise ValueError(
            f"{prefix}: {bits} bit, group {group} does not fit {scales_last} groups"
        )
    return bits, group, width


def quantized_forms(mx, w, s, b, picks, group: int, bits: int):
    """``(apply(x), apply(matrix, x))``: the quantized kernel MLX serves, and the same product on a dense matrix."""
    routed = w.ndim == 3

    def quantized(a):
        if routed:
            return mx.gather_qmm(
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

    def dense(matrix, a):
        if routed:
            return mx.gather_mm(a, matrix.swapaxes(-1, -2), rhs_indices=picks)
        return mx.matmul(a, matrix.T)

    return quantized, dense


def routes(mx, logits, k: int):
    """``(experts, scores)`` as the MoE block picks them from the router's logits."""
    gates = mx.softmax(logits, axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    return inds, scores / scores.sum(axis=-1, keepdims=True)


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

    def done(name, row):
        out[name] = row
        args.out.write_text(
            json.dumps(out, indent=1)
        )  # a later error keeps the earlier parts
        print(json.dumps({name: row}), flush=True)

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
        return layer.self_attn(
            y, mask=mask, cache=KVCache(), position_ids=positions_of(mx, *x.shape[:2])
        )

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
        rope = layer.self_attn.rotary_emb
        fused = rope.fused_apply
        rope.fused_apply = False  # the truth takes the plain cos / sin path, on the CPU
        mx.set_default_device(mx.cpu)
        truth = host(mixer(layer, x))
        one_cpu = host(mixer(layer, x[:1]))
        mx.set_default_device(mx.gpu)
        rope.fused_apply = fused
        residual = float(np.linalg.norm(truth + saved[f"x{i}"]))
        row = {
            "cpu_batch_of_one": round(quality.relative_error(one_cpu, truth[:1]), 6),
            "output_over_residual": round(float(np.linalg.norm(truth)) / residual, 6),
        }
        # what the earlier comparison did: no positions given, four rows
        y = layer.input_layernorm(x)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(x.shape[1])
        implicit = layer.self_attn(y, mask=mask, cache=KVCache())
        row["gpu_fp32_without_positions"] = err(implicit, truth)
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
        done(f"attention_{i}", row)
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
                # the least a bf16 output can be off: the truth itself, stored in bf16
                "best_bf16": err(mx.array(want[name]).astype(b16), want[name]),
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

        # the router alone: which experts, with which weights
        def moe_with(mlp, x, logits):
            picked, weight = routes(mx, logits, k)
            switch = mlp.switch_mlp
            a = x[..., None, None, :]
            up, gate = switch.up_proj(a, picked), switch.gate_proj(a, picked)
            y = switch.down_proj(act(gate, up), picked).squeeze(-2)
            total = (y * weight[..., None]).sum(axis=-2)
            extra = mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
            return total + extra, picked

        exact_logits = moe.gate(z)
        half_logits = half.mlp.gate(z.astype(b16))
        row["router_logits_bf16"] = err(half_logits, host(exact_logits))
        for name, mlp, x, logits in (
            ("chain_router_bf16", half.mlp, z.astype(b16), half_logits),
            ("chain_router_fp32", half.mlp, z.astype(b16), exact_logits),
            ("fp32_chain_router_bf16", moe, z, half_logits),
        ):
            total, picked = moe_with(mlp, x, logits)
            row[name] = {
                "error": err(total, want["whole_moe"]),
                "same_experts": quality.same_experts(
                    host(exact_logits), host(logits), k
                ),
            }
        done(f"moe_{i}", row)
        if i == MOE_LAYERS[0]:
            gather_inputs = (z, inds)
        del layer, half
        mx.clear_cache()

    # ── quantized matmuls of served checkpoints: stock kernels (the grouped prefill kernel is certified bit-equal) ──
    z, inds = gather_inputs
    for label, path in (("thinker_4bit", args.converted), ("qwen4_oq4e", args.served)):
        weights = parity.Source(path)
        config_of = json.loads((path / "config.json").read_text())
        keys = [
            k
            for k in weights.map
            if ".layers.1.mlp." in k and k.endswith("_proj.scales")
        ]
        row = {}
        for key in sorted(keys):
            prefix = key.removesuffix(".scales")
            w, s, b = (
                weights.get(f"{prefix}.{n}") for n in ("weight", "scales", "biases")
            )
            bits, group, width = spec_of(config_of, prefix, w.shape[-1], s.shape[-1])
            x = z[0, :256]
            if width != x.shape[-1]:  # a down projection reads the experts' own width
                x = mx.random.normal((256, width), key=mx.random.key(5))
            lhs = x[:, None, None, :] if w.ndim == 3 else x
            picks = inds[0, :256].astype(mx.uint32)
            quantized, apply = quantized_forms(mx, w, s, b, picks, group, bits)
            wide, _ = quantized_forms(
                mx, w, s.astype(f32), b.astype(f32), picks, group, bits
            )

            mx.set_default_device(mx.cpu)
            dense = mx.dequantize(w, s, b, group_size=group, bits=bits, dtype=f32)
            want = host(apply(dense, lhs))
            rounded = host(apply(dense, lhs.astype(b16).astype(f32)))
            # the same product on weights whose dequantized values are stored in bf16
            coarse = host(apply(dense.astype(b16).astype(f32), lhs))
            mx.set_default_device(mx.gpu)

            got = host(quantized(lhs.astype(b16)))
            row[prefix.split(".layers.1.")[1]] = {
                "bits": bits,
                "group": group,
                "scales": str(s.dtype),
                "rounding": round(quality.relative_error(rounded, want), 6),
                "gpu": round(quality.relative_error(got, want), 6),
                "kernel": round(quality.relative_error(got, rounded), 6),
                "gpu_fp32": err(quantized(lhs), want),
                "gpu_fp32_scales": err(wide(lhs), want),
                "weights_in_bf16": round(quality.relative_error(coarse, want), 6),
            }
            done(label, row)
            del dense
            mx.clear_cache()
        # the router of the served checkpoint: bf16 logits out of its gate (quantized, or dense as stored)
        key = next(k for k in weights.map if k.endswith(".layers.1.mlp.gate.weight"))
        prefix = key.removesuffix(".weight")
        x = z[0, :256]
        w = weights.get(key)
        if f"{prefix}.scales" in weights.map:
            s, b = weights.get(f"{prefix}.scales"), weights.get(f"{prefix}.biases")
            bits, group, _ = spec_of(config_of, prefix, w.shape[-1], s.shape[-1])
            quantized, apply = quantized_forms(mx, w, s, b, None, group, bits)
            mx.set_default_device(mx.cpu)
            want = host(
                apply(mx.dequantize(w, s, b, group_size=group, bits=bits, dtype=f32), x)
            )
            mx.set_default_device(mx.gpu)
            got = host(quantized(x.astype(b16)))
        else:
            bits, w = 16, w.astype(b16)
            mx.set_default_device(mx.cpu)
            want = host(mx.matmul(x, w.astype(f32).T))
            mx.set_default_device(mx.gpu)
            got = host(mx.matmul(x.astype(b16), w.T))
        row["router"] = {
            "bits": bits,
            "logits": round(quality.relative_error(got, want), 6),
            "same_experts": quality.same_experts(want, got, 8),
        }
        done(label, row)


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
            env={**os.environ, "MLX_ENABLE_TF32": tf32, "MLX_ENABLE_INT8_QMM": "0"},
            check=True,
        )
        merged[f"tf32_{tf32}"] = json.loads(part.read_text())
    inputs.unlink(missing_ok=True)
    args.out.write_text(json.dumps(merged, indent=1))


if __name__ == "__main__":
    main()
