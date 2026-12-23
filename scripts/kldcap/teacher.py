"""The teacher of the quality gate: the served checkpoint in exact float32, without any code of the engine.

The older reference arm (``qhooks`` arm ``ref``) runs the engine and widens only the attention and the GDN recurrence: the residual stream, the norms and the
outputs of the quantized matmuls stay bf16 (one unit is 0.4 to 0.8 %). At the first answer token of a tool prompt it lies as far from this teacher as the served
engine does, 2 nats (B-522), so it cannot say which of two arms is right there.

Here every floating parameter is float32, scales and biases of the quantized weights included (the packed weights stay as they are: the same model, not the unquantized
one), the forward is the stock ``mlx_vlm`` one, and a layer whose output is not float32 fails the run. ``MLX_ENABLE_TF32=0``: on an M5 the default float32 matmul
has a reduced precision.

It depends on the checkpoint, the texts, mlx and this file, not on a base commit: one capture serves every verdict on a model.

    python -m kldcap.teacher --model DIR --out DIR --suite short|main [--shard K/N]

``short`` also writes ``nudge``: the same windows with every input embedding moved by one float32 unit, at the last position of each prompt. A position where that alone
moves the answer cannot judge anybody (``qshort.stable``). And ``split``: some of the prompts in two spans.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["MLX_ENABLE_TF32"] = "0"  # read when mlx is loaded

import numpy as np  # noqa: E402

from . import qask, qplan  # noqa: E402

SPAN = 2048  # tokens of one forward; the short windows are one span each
ROWS = 128
SPLITS = 24  # conversations whose prompts are also computed in two spans


def widen(lm) -> None:
    """Every narrow float parameter becomes float32."""
    import mlx.core as mx
    from mlx.utils import tree_map

    narrow = (mx.bfloat16, mx.float16)
    lm.update(
        tree_map(
            lambda a: (
                a.astype(mx.float32)
                if isinstance(a, mx.array) and a.dtype in narrow
                else a
            ),
            lm.parameters(),
        )
    )
    mx.eval(lm.parameters())


def watch_layers(lm, seen: set) -> None:
    """Record the dtype every decoder layer returns."""

    def hook(cls):
        original = cls.__call__

        def called(self, *args, **kwargs):
            got = original(self, *args, **kwargs)
            seen.add(str((got[0] if isinstance(got, (tuple, list)) else got).dtype))
            return got

        cls.__call__ = called

    for cls in {type(layer) for layer in lm.model.layers}:
        hook(cls)


class Teacher:
    def __init__(self, model: str):
        import mlx.core as mx
        from mlx_vlm import load

        from . import capture

        if os.environ.get("MLX_ENABLE_TF32") != "0":
            raise RuntimeError("the teacher needs MLX_ENABLE_TF32=0")
        mx.set_cache_limit(4 << 30)
        net, _ = load(model)
        self.lm = net.language_model
        self.attention = [0]
        capture.upcast_attention(self.attention)
        capture.exact_gdn(capture.detect_arch(model, decode=True))
        widen(self.lm)
        self.layers: set = set()
        watch_layers(self.lm, self.layers)

    def logits(self, ids: list[int], cuts: tuple[int, ...] = (), nudge: bool = False):
        """Yield ``(first position, logits [T, V])`` span by span; a new span at every one of ``cuts``."""
        import mlx.core as mx

        cache = self.lm.make_cache()
        edges = sorted({0, len(ids), *cuts, *range(0, len(ids), SPAN)})
        if len(ids) <= 2 * SPAN and not cuts:
            edges = [0, len(ids)]
        for a, b in zip(edges, edges[1:], strict=False):
            tokens = mx.array([ids[a:b]])
            extra = {}
            if nudge:
                emb = self.lm.model.embed_tokens(tokens)
                if emb.dtype != mx.float32:
                    raise RuntimeError(f"embeddings are {emb.dtype}")
                extra["inputs_embeds"] = (emb.view(mx.uint32) + 1).view(mx.float32)
            out = self.lm(tokens, cache=cache, **extra)
            got = (out.logits if hasattr(out, "logits") else out)[0]
            if got.dtype != mx.float32:
                raise RuntimeError(f"logits are {got.dtype}")
            mx.eval(got)
            yield a, got

    def record(self, ids: list[int], at: list[int] | None = None, **how) -> dict:
        """The record of a window (all positions, or those of ``at``), in the format of the capture hooks."""
        import mlx.core as mx

        from .qhooks import topk_rows

        parts: dict[str, list] = {k: [] for k in ("pos", "ids", "lp", "next_lp")}
        for first, lg in self.logits(ids, **how):
            rows = lg.shape[0]
            keep = [p - first for p in (at if at is not None else range(first, first + rows)) if first <= p < first + rows]  # fmt: skip
            for i in range(0, len(keep), ROWS):
                part = keep[i : i + ROWS]
                following = [ids[first + j + 1] if first + j + 1 < len(ids) else -1 for j in part]  # fmt: skip
                got = topk_rows(
                    lg[mx.array(part)], mx.array(following, dtype=mx.int32), ("id",)
                )["id"]
                parts["pos"].append(np.array(part, dtype=np.int32) + first)
                for k, v in zip(("ids", "lp", "next_lp"), got, strict=True):
                    parts[k].append(v)
        out = {k: np.concatenate(v) for k, v in parts.items()}
        out["tokens"] = np.array(ids, dtype=np.int32)[out["pos"]]
        out["width"] = np.ones(len(out["pos"]), dtype=np.int8)
        return out

    def check(self) -> None:
        if self.layers != {"mlx.core.float32"} or not self.attention[0]:
            raise RuntimeError(
                f"not exact float32: layer outputs {sorted(self.layers)}, {self.attention[0]} attention calls widened"
            )


def save(out: Path, path: str, wid: str, record: dict) -> None:
    d = out / "id" / path
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{wid}.tmp.npz"
    np.savez(tmp, **record)
    tmp.rename(d / f"{wid}.npz")


def cut_of(n: int) -> int:
    """Where a prompt of ``n`` tokens is split: its last checkpoint on the prefix cache's grid of 64."""
    return (n - 1) // 64 * 64


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", choices=("short", "main"), required=True)
    p.add_argument("--shard", default="0/1")
    a = p.parse_args(argv)
    from transformers import AutoTokenizer

    from . import capture

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(capture.tokenizer_dir(a.model))
    k, n = (int(x) for x in a.shard.split("/"))
    t0 = time.perf_counter()
    teacher = Teacher(a.model)
    loaded = time.perf_counter() - t0
    scored = 0
    if a.suite == "main":
        rows, _ = qplan.corpus()
        for g in qplan.shard(qplan.reference_group(tok, rows), k, n):
            r = g.reqs[0]
            save(out, "ref", r.wid, teacher.record(r.ids))
            scored += len(r.ids)
            print(json.dumps(dict(wid=r.wid, tokens=len(r.ids))), flush=True)
    else:
        for i, conv in list(enumerate(qask.corpus()[0]))[k::n]:
            ids = qplan.canonical(tok, conv["text"])
            save(out, "ref", conv["id"], teacher.record(ids))
            reqs = qask.prompts(tok, conv)
            ends = [r.prompt_len - 1 for r in reqs]
            save(out, "nudge", conv["id"], teacher.record(ids, at=ends, nudge=True))
            scored += 2 * len(ids)
            for r in reqs if i < SPLITS else ():
                cut = cut_of(r.prompt_len)
                if cut:
                    save(out, "split", r.wid, teacher.record(r.ids, at=[r.prompt_len - 1], cuts=(cut,)))  # fmt: skip
                    scored += len(r.ids)
            print(json.dumps(dict(wid=conv["id"], tokens=len(ids))), flush=True)
    teacher.check()
    done = dict(
        job=os.environ.get("GPUQ_JOB_ID", ""),
        server="teacher",
        suite=a.suite,
        variants=["id"],
        load_s=round(loaded, 1),
        wall_s=round(time.perf_counter() - t0, 1),
        tokens=scored,
    )
    (out / f"_done.teacher.{k}of{n}.json").write_text(json.dumps(done))
    print(json.dumps(done), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
