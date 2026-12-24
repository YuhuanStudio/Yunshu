"""Do the 4-bit weights lose tool calls the bf16 original makes? Both in bf16 with the stock mlx-vlm model, the 240 tool prompts, sampled.

    bits_suite.py --model DIR --name bf16|4bit --out DIR --limit-gb N     then: suite_read.py --out DIR --pair bits-bf16 bits-4bit

It ends by itself when its memory passes ``--limit-gb``: while loading (layer by layer) and after every prompt. The original's n-gram table stays
on the disk (upstream maps it); vision tower and MTP head are dropped. MLX's int8 activations are off, as in the engine."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python"), str(Path(__file__).parent)]
os.environ["MLX_ENABLE_INT8_QMM"] = "0"

from mixed_precision import Mixed  # noqa: E402


class Stock(Mixed):
    """The stock model as it is loaded; prompt, rows and sampling of ``Mixed``."""

    def __init__(self, model: str, limit: int):
        import mlx.core as mx
        from kldcap import capture
        from mlx.utils import tree_flatten
        from mlx_vlm.utils import load_model
        from transformers import AutoTokenizer

        self.mx, self.limit = mx, limit
        mx.set_cache_limit(1 << 30)
        mx.set_memory_limit(limit)
        self.tok = AutoTokenizer.from_pretrained(capture.tokenizer_dir(model))
        self.net = load_model(Path(model), lazy=True)
        self.lm = self.net.language_model
        for part in ("vision_tower", "mtp"):
            self.net.pop(part, None)
        object.__setattr__(self.lm, "_batch_invariant_decode", None)
        self.to = self._to
        # the mapped table must not be read as a whole
        weights = [
            v
            for k, v in tree_flatten(self.lm.parameters())
            if "ngram_embedding" not in k or not model_is_plain(model)
        ]
        need = sum(v.nbytes for v in weights)
        print(f"{need / 1e9:.1f} GB of weights, limit {limit / 1e9:.0f}", flush=True)
        if need > limit - 3e9:
            raise SystemExit("the weights do not leave 3 GB to work in: not started")
        for i in range(0, len(weights), 16):
            mx.eval(weights[i : i + 16])
            self.watch("loading")

    def watch(self, where: str) -> None:
        peak = self.mx.get_peak_memory()
        if peak > self.limit:
            raise SystemExit(f"{where}: {peak / 1e9:.1f} GB, over the limit: stopped")


def model_is_plain(model: str) -> bool:
    return "quantization" not in json.loads((Path(model) / "config.json").read_text())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit-gb", type=float, required=True)
    p.add_argument("--answers", type=int, default=8)
    p.add_argument("--tokens", type=int, default=96)
    a = p.parse_args()
    from first_token_exact import scored
    from tool_prompts import prompts

    m = Stock(a.model, int(a.limit_gb * 1e9))
    mx = m.mx
    rows = []
    for i, q in enumerate([*prompts(), *prompts(more=True)]):
        ids = m.ids(q["tools"], q["question"])
        last, cache = m.prompt(ids)
        answers = [
            scored(m.tok, r, q["tools"])
            for r in m.sample(last, cache, a.answers, a.tokens, i)
        ]
        best = mx.argsort(-last[0])[:20]
        rows.append(
            dict(
                id=q["id"],
                expect=q["expect"],
                tokens=len(ids),
                top=[
                    (m.tok.decode([int(t)]), float(last[0, int(t)]))
                    for t in best.tolist()
                ],
                answers=answers,
            )
        )
        m.watch(q["id"])
        (a.out / f"suite-bits-{a.name}.json").write_text(
            json.dumps(rows, ensure_ascii=False)
        )
    print(
        f"{len(rows)} prompts, peak {mx.get_peak_memory() / 1e9:.1f} GB\nDONE",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
