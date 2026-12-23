"""Peak GPU bytes of one sentence-encoder forward above the loaded weights, at the sizes of common embedders.

    python scripts/research/encoder_workspace.py

Random weights in the shapes of MiniLM-L6 (384 x 6), bge-base (768 x 12) and bge-large (1024 x 24): the working set
depends on the shapes only, so no checkpoint is needed. Prints one line per shape and length.
"""

from __future__ import annotations

# name: (hidden, layers, heads, intermediate)
SHAPES = {
    "minilm-l6": (384, 6, 12, 1536),
    "bge-base": (768, 12, 12, 3072),
    "bge-large": (1024, 24, 16, 4096),
}
LENGTHS = (32, 128, 512)


def main() -> int:
    import mlx.core as mx
    from mlx_vlm.models.bert import ModelConfig
    from mlx_vlm.models.bert.bert import Model

    for name, (hidden, layers, heads, inter) in SHAPES.items():
        model = Model(
            ModelConfig.from_dict(
                {
                    "model_type": "bert",
                    "vocab_size": 30522,
                    "hidden_size": hidden,
                    "num_hidden_layers": layers,
                    "num_attention_heads": heads,
                    "intermediate_size": inter,
                    "max_position_embeddings": 512,
                }
            )
        )
        mx.eval(model.parameters())
        for length in LENGTHS:
            ids = mx.random.randint(1000, 2000, (1, length))
            mx.clear_cache()
            mx.reset_peak_memory()
            before = mx.get_active_memory()
            out = model(ids, attention_mask=mx.ones((1, length)))
            mx.eval(out.last_hidden_state)
            extra = mx.get_peak_memory() - before
            print(f"{name} tokens={length} extra_mib={extra / 2**20:.1f}")
            del out
        del model
        mx.clear_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
