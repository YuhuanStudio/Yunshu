"""Reproduce mlx-vlm's hy_v4 indexer top-k going wrong after a shorter first trace: ``python -m tests.support.zeroadapt_repro_topk``.

Calls the upstream ``_partition_scores(top_k, False)`` selection on random scores at a sequence of cache lengths, first on the main thread and
then on a worker thread with its own stream (the engine's decode thread), and counts the calls whose last ``top_k`` positions are not the top
``top_k`` scores. Prints one line per (thread, first traced length)."""

from __future__ import annotations

import sys
import threading

import numpy as np


def run(first: int, lengths: tuple[int, ...], top_k: int = 2, trials: int = 30) -> int:
    import mlx.core as mx
    from mlx_vlm.models.hy_v4 import indexer

    indexer._partition_scores.cache_clear()
    rng = np.random.default_rng(0)
    wrong = 0
    for n in (first, *lengths):
        for _ in range(trials):
            q = mx.array(rng.standard_normal((1, 2, 1, 8)).astype("float32"))
            k = mx.array(rng.standard_normal((1, 1, n, 8)).astype("float32"))
            w = mx.array(rng.random((1, 1, 2)).astype("float32") + 0.1)
            got = np.asarray(indexer._partition_scores(top_k, False)(q, k, w, None))[
                ..., -top_k:
            ]
            s = (
                np.maximum(np.asarray(q @ k.swapaxes(-1, -2)), 0)
                * np.asarray(w.swapaxes(-1, -2))[..., None]
            ).sum(axis=1)
            wrong += set(got.reshape(-1).tolist()) != set(
                np.argsort(-s.reshape(-1))[:top_k].tolist()
            )
    return wrong


def main() -> int:
    import mlx.core as mx

    if "--gpu" not in sys.argv:
        mx.set_default_device(mx.cpu)
    print("default device:", mx.default_device())
    lengths = (52, 53, 54, 55, 56, 57, 90, 200)
    for first in (52, 56, 200):
        print(
            f"main thread, first traced length {first}: wrong selections {run(first, lengths)}"
        )
        out: list[int] = []

        def work(first=first, out=out):
            with mx.stream(mx.new_stream(mx.default_device())):
                out.append(run(first, lengths))

        t = threading.Thread(target=work)
        t.start()
        t.join()
        print(f"worker thread, first traced length {first}: wrong selections {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
