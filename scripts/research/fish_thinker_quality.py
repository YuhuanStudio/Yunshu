"""Quantized Fish Thinker text model against its bf16 source, teacher forced (SPEC-60 stage 3).

For each converted checkpoint: KL divergence from the bf16 model's next-token distribution, how often the greedy
token agrees, and the perplexity on the corpus text beside bf16's. Layers are loaded one at a time (the bf16
model does not fit beside its copies), all models are fed the same tokens, and each keeps its own hidden states.

Run on gpuq.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CORPUS = (
    "README.md",
    "docs/guides/TRANSPORTS.md",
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
    parser.add_argument("--windows-per-file", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    sys.path.insert(0, str(REPO / "python"))
    parity = parity_module()

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.arch import fish_omni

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
    batches = [
        mx.array(ids[i : i + args.batch]) for i in range(0, len(ids), args.batch)
    ]
    causal = nn.MultiHeadAttention.create_additive_causal_mask(args.length).astype(
        mx.bfloat16
    )

    def bits(name, path=""):
        q = configs[name]["quantization"]
        return q.get(path, {"group_size": 64, "bits": q["bits"]})

    table = source.get("model.language_model.embed_tokens.weight")
    hidden = {"bf16": [table[b].astype(mx.bfloat16) for b in batches]}
    for name, store in stores.items():
        embed = nn.QuantizedEmbedding(
            text.vocab_size, text.hidden_size, 64, bits(name)["bits"]
        )
        embed.load_weights(
            list(store.under("language_model.model.embed_tokens.").items())
        )
        hidden[name] = [embed(b).astype(mx.bfloat16) for b in batches]
    mx.eval(*[h for hs in hidden.values() for h in hs])
    del table

    def run(layer, states):
        out = []
        for h in states:
            y = layer(h) if layer.is_linear else layer(h, mask=causal, cache=KVCache())
            mx.eval(y)
            out.append(y)
        return out

    for i in range(text.num_hidden_layers):
        layer = Qwen3_5MoeDecoderLayer(text, i)
        layer.load_weights(parity.reference_layer_weights(mx, source, i), strict=True)
        hidden["bf16"] = run(layer, hidden["bf16"])
        for name, store in stores.items():
            layer = Qwen3_5MoeDecoderLayer(text, i)
            prefix = f"language_model.model.layers.{i}."
            weights = store.under(prefix)

            def spec(path, module, prefix=prefix, weights=weights, name=name):
                return f"{path}.scales" in weights and bits(name, prefix + path)

            nn.quantize(layer, class_predicate=spec)
            layer.load_weights(list(weights.items()), strict=True)
            hidden[name] = run(layer, hidden[name])
        del layer, weights
        mx.clear_cache()
        print(f"layer {i}", flush=True)

    def head(norm_weight, lm_head):
        norm = nn.RMSNorm(text.hidden_size, eps=text.rms_norm_eps)
        norm.weight = norm_weight
        return lambda h: lm_head(norm(h)).astype(mx.float32)

    ref_linear = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
    ref_linear.weight = source.get("lm_head.weight")
    heads = {
        "bf16": head(
            source.get("model.language_model.norm.weight").astype(mx.float32) + 1.0,
            ref_linear,
        )
    }
    for name, store in stores.items():
        linear = nn.QuantizedLinear(
            text.hidden_size, text.vocab_size, False, 64, bits(name)["bits"]
        )
        linear.load_weights(list(store.under("language_model.lm_head.").items()))
        heads[name] = head(store.get("language_model.model.norm.weight"), linear)

    rows = {name: [] for name in stores}
    for b in range(len(batches)):
        for j in range(batches[b].shape[0]):
            window = np.array(batches[b][j])
            want = np.array(heads["bf16"](hidden["bf16"][b][j]))
            for name in stores:
                got = np.array(heads[name](hidden[name][b][j]))
                rows[name].append(compare(want, got, window[1:]))
        print(f"head {b + 1}/{len(batches)}", flush=True)
    result = {name: summarize(r) for name, r in rows.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
