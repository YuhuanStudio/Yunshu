"""Do the 4-bit weights lose tool calls the bf16 original makes? Both in bf16 with the stock mlx-vlm model, the 240 tool prompts, sampled.

    bits_suite.py --model DIR --name bf16|4bit --out DIR --limit-gb 80 --free-gb 86     then: suite_read.py --out DIR --pair bits-bf16 bits-4bit

The original's n-gram table stays on the disk (upstream maps it); vision tower and MTP head are dropped. MLX's int8 activations are off, as in
the engine. The longest prompt runs first, alone, and its peak is printed: nothing after it needs more.

It guards the machine by itself (``Guard``), looking twice a second and at every step, and leaves by ending the process:
  exit 3  its own memory passed ``--limit-gb``
  exit 4  the Mac's swap grew by more than 0.5 GB since the start
  exit 5  not started: fewer than ``--free-gb`` GB that no program holds, or the weights leave no 3 GB to work in
``--prove`` makes one of the first two happen on purpose: ``loading`` / ``prompts`` lower the limit there, ``swap`` adds a growth to the reading."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python"), str(Path(__file__).parent)]
os.environ["MLX_ENABLE_INT8_QMM"] = "0"

from mixed_precision import Mixed  # noqa: E402

GB = 1e9
SWAP_GROWTH = 0.5 * GB
MEMORY, SWAP, NOT_STARTED = 3, 4, 5


class Guard:
    """Ends the process when the run or the Mac leaves its bounds. The main thread stops at its next step; if it is inside one long evaluation
    the watching thread ends the process after two seconds."""

    def __init__(self, limit: float, free: float):
        import mlx.core as mx

        from yunshu_engine.footprint_sampler import self_footprint_bytes
        from yunshu_engine.memory_admission import read_host

        self.mx, self.read, self.limit, self.extra_swap = mx, read_host, limit, 0.0
        self.footprint = self_footprint_bytes
        host = read_host()
        if host is None:
            self.leave(NOT_STARTED, "the memory of this Mac cannot be read")
        there = host.room(squeeze=False)
        print(
            f"{there / GB:.1f} GB no program holds, swap {host.swap_used / GB:.2f} GB",
            flush=True,
        )
        if there < free:
            self.leave(
                NOT_STARTED,
                f"{there / GB:.1f} GB free, {free / GB:.0f} asked for: not started",
            )
        self.swap = host.swap_used
        self.where = "start"
        threading.Thread(target=self.watch, daemon=True).start()

    def leave(self, code: int, why: str) -> None:
        print(f"STOPPED ({code}): {why}", flush=True)
        sys.stdout.flush()
        os._exit(
            code
        )  # at once, from any thread; the memory goes back with the process

    def fault(self) -> tuple[int, str] | None:
        used = max(self.footprint(), self.mx.get_peak_memory())
        if used > self.limit:
            return (
                MEMORY,
                f"{self.where}: {used / GB:.1f} GB, limit {self.limit / GB:.0f}",
            )
        host = self.read()
        if host is None:
            return SWAP, f"{self.where}: the swap of this Mac cannot be read any more"
        grown = host.swap_used - self.swap + self.extra_swap
        if grown > SWAP_GROWTH:
            return SWAP, f"{self.where}: swap grew {grown / GB:.2f} GB"
        return None

    def step(self, where: str) -> None:
        self.where = where
        if found := self.fault():
            self.leave(*found)

    def watch(self) -> None:
        while True:
            time.sleep(0.5)
            if self.fault():
                time.sleep(2)
                if found := self.fault():
                    self.leave(found[0], found[1] + " (inside a step)")


class Stock(Mixed):
    """The stock model as it is loaded; prompt, rows and sampling of ``Mixed``."""

    def __init__(self, model: str, guard: Guard, prove: str | None):
        import mlx.core as mx
        from kldcap import capture
        from mlx.utils import tree_flatten
        from mlx_vlm.utils import load_model
        from transformers import AutoTokenizer

        self.mx = mx
        mx.set_cache_limit(1 << 30)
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
        print(
            f"{need / GB:.1f} GB of weights, limit {guard.limit / GB:.0f}", flush=True
        )
        if need > guard.limit - 3 * GB:
            guard.leave(
                NOT_STARTED, "the weights leave no 3 GB to work in: not started"
            )
        if prove == "loading":
            guard.limit = need / 2
        for i in range(0, len(weights), 16):
            mx.eval(weights[i : i + 16])
            guard.step(f"loading, {i + 16} of {len(weights)} arrays")


def model_is_plain(model: str) -> bool:
    return "quantization" not in json.loads((Path(model) / "config.json").read_text())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit-gb", type=float, required=True)
    p.add_argument("--free-gb", type=float, required=True)
    p.add_argument("--prove", choices=("loading", "prompts", "swap"))
    p.add_argument(
        "--resume",
        action="store_true",
        help="keep the prompts a stopped run has written",
    )
    p.add_argument("--answers", type=int, default=8)
    p.add_argument("--tokens", type=int, default=96)
    a = p.parse_args()
    from first_token_exact import scored
    from tool_prompts import prompts

    guard = Guard(a.limit_gb * GB, a.free_gb * GB)
    m = Stock(a.model, guard, a.prove)
    mx = m.mx
    suite = [*prompts(), *prompts(more=True)]
    longest = max((m.ids(q["tools"], q["question"]) for q in suite), key=len)
    m.sample(*m.prompt(longest), a.answers, a.tokens, 0)
    guard.step("the first prompt")
    print(
        f"the longest prompt, {len(longest)} tokens and {a.answers} answers: peak {mx.get_peak_memory() / GB:.1f} GB of arrays, {guard.footprint() / GB:.1f} GB the process now",
        flush=True,
    )
    if a.prove == "prompts":
        guard.limit = mx.get_peak_memory() - 1
    if a.prove == "swap":
        guard.extra_swap = 0.6 * GB
    out = a.out / f"suite-bits-{a.name}{'-' + a.prove if a.prove else ''}.json"
    rows = json.loads(out.read_text()) if a.resume else []
    if [r["id"] for r in rows] != [q["id"] for q in suite[: len(rows)]]:
        raise SystemExit("the file holds other prompts")
    print(f"{len(rows)} prompts kept", flush=True)
    for i, q in enumerate(suite):
        if i < len(rows):
            continue  # every prompt has a seed of its own: the order does not matter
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
        guard.step(f"after prompt {i + 1}, {q['id']}")
        out.write_text(json.dumps(rows, ensure_ascii=False))
        if i % 10 == 9:  # gpuq ends a job that says nothing for ten minutes
            print(f"{i + 1} of {len(suite)}", flush=True)
    print(
        f"{len(rows)} prompts, peak {mx.get_peak_memory() / GB:.1f} GB\nDONE",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
