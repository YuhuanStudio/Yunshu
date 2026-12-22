"""CPU-device SIGBUS on gemma4_text: shrink the repro without the census tiny (gpuq job, CPU device, no weights file).

  sigbus_gemma4.py [--runs 25] [--variants a,b]    parent: one line per variant (SIGBUS count over fresh processes)
  sigbus_gemma4.py --child VARIANT                 one process, exit 0 = OK, -10 = SIGBUS

Earlier bisect (census tiny, 1 decoder layer): crash ~50 %; dropping the layer's per-layer-input block -> 0/25. A pure-op copy of that
block alone (sigbus_ple.py) never crashed, but the block's input per_layer_input is produced in Gemma4TextModel
(embedding gather on a 262144-row table, projection, unflatten, RMSNorm, slice) and is lazy when the block is absent.
Variants:
  model_l1          mlx_lm gemma4_text.Model with the tiny's shapes, random weights, first layer only (control: must crash)
  model_l1_noplein  the same with hidden_size_per_layer_input = 0 (control: must not crash)
  producer_*        the producer chain of per_layer_inputs as pure mx ops, consumed by the block's multiply
"""

from __future__ import annotations

import subprocess
import sys

H, P, NL, T = 32, 16, 2, 60
VOCAB, PLI_VOCAB = 152064, 262144
VARIANTS = (
    "model_l1",
    "model_l1_noplein",
    "producer_gather",
    "producer_gather_mul",
    "producer_proj",
    "producer_all",
    "producer_all_consume",
    "lazy_model",
    "lazy_model_evaled",
    "lazy_ops",
)
KNOWN_EXIT = {0: "ok", -10: "SIGBUS", -11: "SEGV"}


def classify(code: int) -> str:
    return KNOWN_EXIT.get(code, "ERR")


def summarize(variant: str, codes: list[int]) -> str:
    kinds = [classify(c) for c in codes]
    return (
        f"{variant}: SIGBUS {kinds.count('SIGBUS')}/{len(codes)} "
        f"SEGV {kinds.count('SEGV')} ERR {kinds.count('ERR')}"
    )


def _model(plin: int):
    import mlx.core as mx
    from mlx_lm.models.gemma4_text import Model, ModelArgs

    args = ModelArgs(
        hidden_size=H,
        num_hidden_layers=NL,
        intermediate_size=64,
        num_attention_heads=4,
        head_dim=16,
        global_head_dim=32,
        vocab_size=VOCAB,
        vocab_size_per_layer_input=PLI_VOCAB,
        num_key_value_heads=2,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=plin,
        sliding_window=64,
        layer_types=["sliding_attention", "full_attention"],
    )
    model = Model(args)
    model.model.layers = model.model.layers[:1]
    mx.eval(model.parameters())
    return model


def _lazy(variant: str, ids) -> int:
    """The census tiny's weights come from safetensors and are still unread when the forward is evaluated (the first
    crashing script never called eval on them): save the random weights, load them back, evaluate the forward."""
    import tempfile
    from pathlib import Path

    import mlx.core as mx
    from mlx.utils import tree_flatten

    with tempfile.TemporaryDirectory(prefix="sigbus-") as tmp:
        path = str(Path(tmp) / "model.safetensors")
        mx.save_safetensors(path, dict(tree_flatten(_model(P).parameters())))
        if variant == "lazy_ops":
            w = mx.load(path)
            h = w["model.embed_tokens.weight"][ids]
            out = h @ w["model.layers.0.self_attn.q_proj.weight"].T
            out = out @ w["model.layers.0.self_attn.o_proj.weight"].T
        else:
            model = _model(P)
            model.load_weights(path, strict=False)
            if variant == "lazy_model_evaled":
                mx.eval(model.parameters())
            out = model(ids)
        mx.eval(out)
    print("OK", flush=True)
    return 0


def child(variant: str) -> int:
    import faulthandler

    faulthandler.enable()
    import mlx.core as mx
    import mlx.nn as nn

    mx.set_default_device(mx.cpu)
    ids = mx.random.randint(0, 100000, (1, T))
    if variant.startswith("lazy_"):
        return _lazy(variant, ids)
    if variant.startswith("model_l1"):
        model = _model(0 if variant == "model_l1_noplein" else P)
        mx.eval(model(ids))
        print("OK", flush=True)
        return 0
    table = nn.Embedding(PLI_VOCAB, NL * P)
    proj = nn.Linear(H, NL * P, bias=False)
    norm = nn.RMSNorm(P, eps=1e-6)
    h = mx.random.normal((1, T, H))
    gate = mx.random.normal((1, T, P))

    def gathered():
        r = table(ids) * (P**0.5)
        return mx.unflatten(r, -1, (NL, P))

    def projected():
        r = proj(h) * (H**-0.5)
        return norm(mx.unflatten(r, -1, (NL, P)))

    if variant == "producer_gather":
        out = gathered()
    elif variant == "producer_gather_mul":
        out = mx.multiply(gate, gathered()[:, :, 0, :])
    elif variant == "producer_proj":
        out = projected()
    else:
        both = (projected() + gathered()) * (2.0**-0.5)
        out = both if variant == "producer_all" else mx.multiply(gate, both[:, :, 0, :])
    mx.eval(out)
    print("OK", flush=True)
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["--child"]:
        return child(argv[1])
    runs = int(argv[argv.index("--runs") + 1]) if "--runs" in argv else 25
    variants = (
        tuple(argv[argv.index("--variants") + 1].split(","))
        if "--variants" in argv
        else VARIANTS
    )
    bad = [v for v in variants if v not in VARIANTS]
    if bad:
        print("unknown variants", bad, file=sys.stderr)
        return 2
    first = True
    for v in variants:
        codes = []
        for _ in range(runs):
            r = subprocess.run(
                [sys.executable, __file__, "--child", v],
                capture_output=True,
                text=True,
                timeout=300,
            )
            codes.append(r.returncode)
            if first and classify(r.returncode) == "ERR":
                tail = r.stderr.strip().splitlines()[-3:]
                print(
                    f"first rep of {v} failed rc={r.returncode}: {tail}",
                    file=sys.stderr,
                )
                return 3
            first = False
        print(summarize(v, codes), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
