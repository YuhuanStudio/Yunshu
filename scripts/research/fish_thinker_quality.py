"""Quantized Fish Thinker text model against its bf16 source, teacher forced (SPEC-60 stage 3).

The teacher is the source weights computed in exact fp32 (weights, activations and matmuls; MLX_ENABLE_TF32=0).
Against it: the source weights all in bf16, activations too (what bf16 arithmetic alone costs) and each
converted checkpoint in fp32. Per build: KL divergence from the teacher's next-token distribution, greedy-token
agreement and perplexity on the corpus. Per layer: the relative error of the hidden state each build carries,
and, fed the teacher's input, of the attention part, the MoE part and the experts the router picks. The teacher
is also run one window at a time, which must give the same hidden states as in a batch.

Layers are loaded one at a time (the bf16 model does not fit beside its copies). Run on gpuq.
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CORPUS = (
    "README.md",
    "frontend/docs/guides/transports.mdx",
    "frontend/docs/guides/configuration.zh-TW.mdx",
    "frontend/docs/guides/configuration.zh-CN.mdx",
)


def parity_module():
    path = REPO / "scripts" / "realmodel" / "check_fish_thinker_parity.py"
    spec = importlib.util.spec_from_file_location("check_fish_thinker_parity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def chunks_of(ids_per_file: list[list[int]], length: int, per_file: int) -> np.ndarray:
    """``per_file`` windows of ``length`` tokens spread evenly over each file."""
    out = []
    for ids in ids_per_file:
        if len(ids) < length:
            raise ValueError(f"a corpus file has only {len(ids)} tokens")
        for i in range(per_file):
            start = i * (len(ids) - length) // max(1, per_file - 1)
            out.append(ids[start : start + length])
    return np.array(out, dtype=np.int32)


def relative_error(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.linalg.norm(got - want) / max(float(np.linalg.norm(want)), 1e-12))


def same_experts(want: np.ndarray, got: np.ndarray, k: int) -> float:
    """The share of the reference's top-``k`` experts that are also in the other's, over ``[..., experts]``."""
    a = np.argsort(-want, axis=-1)[..., :k].reshape(-1, k)
    b = np.argsort(-got, axis=-1)[..., :k].reshape(-1, k)
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b, strict=True)]))


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def compare(reference: np.ndarray, got: np.ndarray, targets: np.ndarray) -> dict:
    """Sums over one window's ``[positions, vocab]`` logits; ``targets``: the corpus's next token at each of the
    first ``len(targets)`` positions."""
    p_log, q_log = log_softmax(reference), log_softmax(got)
    kl = (np.exp(p_log) * (p_log - q_log)).sum(axis=-1)
    at = np.arange(len(targets))
    return {
        "positions": len(reference),
        "targets": len(targets),
        "kl": float(kl.sum()),
        "kl_max": float(kl.max()),
        "agree": int((reference.argmax(-1) == got.argmax(-1)).sum()),
        "nll": float(-q_log[at, targets].sum()),
        "reference_nll": float(-p_log[at, targets].sum()),
    }


def summarize(rows: list[dict]) -> dict:
    total = {k: sum(r[k] for r in rows) for k in rows[0] if k != "kl_max"}
    return {
        "positions": total["positions"],
        "kl_mean": total["kl"] / total["positions"],
        "kl_max": max(r["kl_max"] for r in rows),
        "top1": total["agree"] / total["positions"],
        "ppl": float(np.exp(total["nll"] / total["targets"])),
        "reference_ppl": float(np.exp(total["reference_nll"] / total["targets"])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the bf16 checkpoint")
    parser.add_argument("converted", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--windows-per-file", type=int, default=2)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    os.environ["MLX_ENABLE_TF32"] = "0"  # before mlx is loaded
    os.environ["MLX_ENABLE_INT8_QMM"] = "0"  # as the engine serves (B-548)
    sys.path.insert(0, str(REPO / "python"))
    parity = parity_module()

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.arch import fish_omni
    from yunshu_engine.kernels import norm_dtype

    fish_omni.install()
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeDecoderLayer

    from yunshu_engine.arch.fish_omni.processor import FishThinkerProcessor
    from yunshu_engine.arch.fish_omni.vlm import ModelConfig

    configs = {
        p.name: json.loads((p / "config.json").read_text()) for p in args.converted
    }
    text = ModelConfig.from_dict(next(iter(configs.values()))).text_config
    tokenizer = FishThinkerProcessor.from_pretrained(str(args.converted[0])).tokenizer
    ids = chunks_of(
        [tokenizer.encode((REPO / f).read_text()) for f in CORPUS],
        args.length,
        args.windows_per_file,
    )
    source = parity.Source(args.source)
    stores = {p.name: parity.Source(p) for p in args.converted}
    for name in list(
        stores
    ):  # each checkpoint as served once its fp32 norms stop widening
        stores[f"{name}+bf16"] = stores[name]
        configs[f"{name}+bf16"] = configs[name]
    builds = ["bf16_activations", *stores]
    batches = [
        mx.array(ids[i : i + args.batch]) for i in range(0, len(ids), args.batch)
    ]
    causal = nn.MultiHeadAttention.create_additive_causal_mask(args.length)
    dtype = (
        {name: mx.float32 for name in stores}
        | {
            "teacher": mx.float32,
            "bf16_activations": mx.bfloat16,
        }
        | {name: mx.bfloat16 for name in stores if name.endswith("+bf16")}
    )

    def widen(x):
        return x.astype(mx.float32) if mx.issubdtype(x.dtype, mx.floating) else x

    def narrow(x):
        return x.astype(mx.bfloat16) if mx.issubdtype(x.dtype, mx.floating) else x

    def bits(name, path=""):
        q = configs[name]["quantization"]
        return q.get(path, {"group_size": 64, "bits": q["bits"]})

    def host(x):
        return np.array(x.astype(mx.float32))

    table = source.get("model.language_model.embed_tokens.weight")
    hidden = {
        "teacher": [table[b].astype(mx.float32) for b in batches],
        "bf16_activations": [table[b].astype(mx.bfloat16) for b in batches],
    }
    for name, store in stores.items():
        embed = nn.QuantizedEmbedding(
            text.vocab_size, text.hidden_size, 64, bits(name)["bits"]
        )
        embed.load_weights(
            list(store.under("language_model.model.embed_tokens.").items())
        )
        embed.apply(widen)
        hidden[name] = [embed(b).astype(dtype[name]) for b in batches]
    single = hidden["teacher"][0][:1]  # the first window alone
    mx.eval(single, *[h for hs in hidden.values() for h in hs])
    del table

    def build(name, i):
        layer = Qwen3_5MoeDecoderLayer(text, i)
        if name not in stores:
            layer.load_weights(
                parity.reference_layer_weights(mx, source, i), strict=True
            )
            # the converter's shifted norms are fp32 and would carry bf16 activations up to fp32: the
            # arithmetic floor narrows them too
            layer.apply(widen if name == "teacher" else narrow)
            return layer
        prefix = f"language_model.model.layers.{i}."
        weights = stores[name].under(prefix)

        def spec(path, module):
            return f"{path}.scales" in weights and bits(name, prefix + path)

        nn.quantize(layer, class_predicate=spec)
        layer.load_weights(list(weights.items()), strict=True)
        if name.endswith("+bf16"):  # stored dtypes, and the repair the server makes
            norm_dtype.keep_input_dtype(layer)
        else:
            layer.apply(widen)
        return layer

    def mixer(layer, x):
        y = layer.input_layernorm(x)
        mask = causal.astype(x.dtype)
        if layer.is_linear:
            return layer.linear_attn(y, mask, None)
        # positions per row: left to itself mlx-vlm makes [3, 1, L], which its fused rotary kernel reads as
        # [3, B, L] and rotates a batch by memory that is not there
        positions = mx.tile(mx.arange(x.shape[1])[None, None, :], (3, x.shape[0], 1))
        return layer.self_attn(y, mask=mask, cache=KVCache(), position_ids=positions)

    def run(layer, states):
        out = []
        for h in states:
            a = h + mixer(layer, h)
            y = a + layer.mlp(layer.post_attention_layernorm(a))
            if h.dtype == mx.bfloat16 and y.dtype != mx.bfloat16:
                raise RuntimeError(f"the bf16 arm left bf16: {y.dtype}")
            mx.eval(y)
            out.append(y)
        return out

    layers = []
    for i in range(text.num_hidden_layers):
        teacher = build("teacher", i)
        x = hidden["teacher"][0]
        r = mixer(teacher, x)
        a = x + r
        normed = teacher.post_attention_layernorm(a)
        m, gates = teacher.mlp(normed), teacher.mlp.gate(normed)
        want_parts = [host(r), host(m), host(gates)]
        alone_want = run(teacher, [single])[0]
        row = {"layer": i, "kind": "linear" if teacher.is_linear else "attention"}
        hidden["teacher"] = run(teacher, hidden["teacher"])
        row["batch_of_one"] = relative_error(
            host(alone_want), host(hidden["teacher"][0][:1])
        )
        single = alone_want
        del teacher
        for name in builds:
            layer = build(name, i)
            t = dtype[name]
            v_normed = layer.post_attention_layernorm(a.astype(t))
            got_parts = [
                host(mixer(layer, x.astype(t))),
                host(layer.mlp(v_normed)),
                host(layer.mlp.gate(v_normed)),
            ]
            hidden[name] = run(layer, hidden[name])
            row[name] = {
                "attention": relative_error(got_parts[0], want_parts[0]),
                "moe": relative_error(got_parts[1], want_parts[1]),
                "router_logits": relative_error(got_parts[2], want_parts[2]),
                "same_experts": same_experts(
                    want_parts[2], got_parts[2], text.num_experts_per_tok
                ),
                "hidden": relative_error(
                    np.concatenate([host(h) for h in hidden[name]]),
                    np.concatenate([host(h) for h in hidden["teacher"]]),
                ),
            }
            del layer
            mx.clear_cache()
        layers.append(row)
        print(json.dumps(row), flush=True)

    def head(norm_weight, lm_head):
        norm = nn.RMSNorm(text.hidden_size, eps=text.rms_norm_eps)
        norm.weight = norm_weight
        return lambda h: lm_head(norm(h)).astype(mx.float32)

    heads = {}
    for name in ("teacher", "bf16_activations"):
        linear = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        linear.weight = source.get("lm_head.weight")
        norm = source.get("model.language_model.norm.weight").astype(mx.float32) + 1.0
        if name == "teacher":
            linear.apply(widen)
        else:
            norm = narrow(norm)
        heads[name] = head(norm, linear)
    for name, store in stores.items():
        linear = nn.QuantizedLinear(
            text.hidden_size, text.vocab_size, False, 64, bits(name)["bits"]
        )
        linear.load_weights(list(store.under("language_model.lm_head.").items()))
        norm = store.get("language_model.model.norm.weight")
        if not name.endswith("+bf16"):
            linear.apply(widen)
            norm = widen(norm)
        heads[name] = head(norm, linear)

    rows = {name: [] for name in builds}
    for b in range(len(batches)):
        for j in range(batches[b].shape[0]):
            window = np.array(batches[b][j])
            want = np.array(heads["teacher"](hidden["teacher"][b][j]))
            for name in builds:
                got = np.array(heads[name](hidden[name][b][j]))
                rows[name].append(compare(want, got, window[1:]))
        print(f"head {b + 1}/{len(batches)}", flush=True)
    result = {name: summarize(r) for name, r in rows.items()} | {"layers": layers}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "layers"}), flush=True)


if __name__ == "__main__":
    main()
