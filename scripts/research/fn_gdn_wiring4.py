"""One Flash-Next GDN layer module, identical input, four configurations (research).

The input of the first ``linear_attn`` module is captured from a real prompt, then the module is called on a fresh cache in:
  step            the upstream step kernel (``gdn_prefill.step_kernel`` bypass), split off,
  plain chunked   the installed wrapper's ``mx.fast.gated_delta_update`` path, split off,
  padded          split mode, prefill scope, chunked_padded only (no split conv / norm patches yet),
  padded+patches  split mode, prefill scope, after ``install_split_hooks`` (fused conv, norm-scale, plain conv).
Prints the relative error of the module output and of the recurrent and conv states of each against ``step``.

usage: fn_gdn_wiring4.py --model <dir> --text-file F [--tokens 512] [--layer 0]
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).resolve().parent)]

import fn_split_bisect as fsb  # noqa: E402
import fn_split_vs_stock as fvs  # noqa: E402


def rel(a, b) -> float:
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.linalg.norm(a - b) / (mx.linalg.norm(b) + 1e-9)).item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text-file")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--layer", type=int, default=0)
    a = ap.parse_args()
    lm = fsb.load_served(a.model)
    from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet

    from yunshu_engine.blocks.gdn_window import GDNWindowRecurrence
    from yunshu_engine.kernels import gdn_prefill

    print("gdn_prefill state at load:", dict(gdn_prefill._STATE), flush=True)
    GDNWindowRecurrence.install()  # idempotent: the wrapper plain chunked needs
    layer = lm.model.layers[a.layer].linear_attn
    captured: dict = {}
    cls = type(layer)
    original = cls.__call__

    def grab(self, inputs, *args, **kwargs):
        if self is layer and "x" not in captured:
            captured["x"] = inputs
            captured["args"] = args
            captured["kwargs"] = {k: v for k, v in kwargs.items() if k != "cache"}
        return original(self, inputs, *args, **kwargs)

    cls.__call__ = grab
    ids = fvs.prompt_ids(a.model, a.tokens, a.text_file)
    gdn_prefill.configure_split(False)
    with gdn_prefill.step_kernel():
        lm(mx.array(ids, dtype=mx.int32)[None], cache=lm.make_cache())
    cls.__call__ = original
    x = captured["x"]
    mx.eval(x)
    print(
        "captured input",
        tuple(x.shape),
        x.dtype,
        "args",
        len(captured["args"]),
        "kwargs",
        list(captured["kwargs"]),
        flush=True,
    )

    def run(label, split, bypass, scope):
        gdn_prefill.configure_split(split)
        cache = lm.make_cache()
        with (
            gdn_prefill.step_kernel() if bypass else contextlib.nullcontext(),
            gdn_prefill.prefill_scope() if scope else contextlib.nullcontext(),
        ):
            y = layer(
                x, *captured["args"], cache=cache[a.layer], **captured["kwargs"]
            )  # the current class attribute: the split conv / norm patches are class-level
        states = [cache[a.layer][i] for i in range(2)]
        mx.eval(y, *states)
        return y, states

    ref_y, ref_s = run("step", False, True, False)
    results = {
        "plain chunked": run("plain", False, False, False),
        "padded": run("padded", True, False, True),
    }
    gdn_prefill.install_split_hooks(lm, Qwen3_5GatedDeltaNet)
    results["padded+patches"] = run("patches", True, False, True)
    print(
        f"{'config':16s} {'y rel':>10s} {'conv state rel':>16s} {'recurrent state rel':>20s}",
        flush=True,
    )
    for name, (y, s) in results.items():
        print(
            f"{name:16s} {rel(y, ref_y):10.3e} {rel(s[0], ref_s[0]):16.3e} {rel(s[1], ref_s[1]):20.3e}",
            flush=True,
        )
    again = run("step again", False, True, False)
    print(
        f"{'step (control)':16s} {rel(again[0], ref_y):10.3e} {rel(again[1][0], ref_s[0]):16.3e} {rel(again[1][1], ref_s[1]):20.3e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
