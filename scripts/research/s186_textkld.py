"""SPEC-186 item 1: is the Gemma 4 E4B 4-bit quality fault text too?

The SPEC-177 premise (s177-wer): the same checkpoint served by Yunshu scores WER 0.1268 on the 40 audio
clips where stock mlx-vlm scores 0.0505, and the bf16 checkpoint scores the same in both engines (0.0543 /
0.0505). The fault therefore lives in the engine's arithmetic over the quantized weights. This script asks
whether plain text shows it too, with the teacher-forced top-K capture the yv ``kld`` stage uses.

20 prompts, deterministic 1057-token slices of scripts/kldcap's corpus (1024 prompt tokens + 33
continuation tokens). Every arm records the top-32 ids and log-probabilities at every position, in the
recorder's own npz format (ids/lp/next_lp/tokens), so scripts/kldcap/metrics.py reads all of them.

Four passes, one model resident at a time (one gpuq job):
  stock-bf16   in-process mlx-vlm forward of the bf16 checkpoint  (the reference)
  stock-4bit   in-process mlx-vlm forward of the 4-bit checkpoint (stock arithmetic, quantized weights)
  ours-prefill the engine server with capture.py's generic prefill hook, the full 1057-token slice in one
               request (max_tokens=1): every position's logits from the engine's prefill kernel
  ours-decode  the engine server with capture.py's DecodeTap, teacher-forced decode of 33 steps: the 33
               recorded positions are exactly the spec's -- the last prompt token's logits and those of
               the 32 forced tokens -- from the engine's decode kernel

Alignment is by construction: /v1/completions takes token-id prompts (raw_prompt_ids, no tokenizer round
trip), so the engine sees exactly the ids this script holds, and the prefill arm's recorded ``tokens``
array is asserted equal to them (fails closed). Position mapping: full position p = logits given
ids[:p+1], predicting ids[p+1]; the decode window's position j maps to full position 1023 + j
(cut = 1057 - 33 - 1 = 1023).

``--only slices`` is CPU-only (tokenization + slicing); the MLX passes need a GPU (gpuq).
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE / "scripts"))
sys.path.insert(0, str(TREE / "python"))

WIN = 1057  # tokens per slice: 1024 prompt + 33 continuation
STEPS = 33  # recorded decode positions (last prompt token + 32 forced tokens)
CUT = WIN - STEPS - 1  # 1023: the decode prefix length; forced = ids[CUT:] (34 tokens)
N_SLICES = 20
BLOCK = 128  # the recorder's vocabulary block


def log(msg: str) -> None:
    print(f"[s186] {msg}", flush=True)


def build_slices(tok) -> list[dict]:
    """Deterministic 1057-token slices: slice j takes window j % 15 at offset (j * 1301 + (j // 15) * 613)."""
    from kldcap import corpus

    windows = corpus.load_texts()
    slices: list[dict] = []
    for j in range(N_SLICES):
        w = windows[j % len(windows)]
        ids = [int(t) for t in tok(w["text"])["input_ids"]]
        if len(ids) < WIN:
            raise RuntimeError(
                f"corpus window {w['id']} has {len(ids)} tokens, need {WIN}"
            )
        span = len(ids) - WIN
        off = (j * 1301 + (j // len(windows)) * 613) % (span + 1)
        slices.append(
            dict(
                id=f"s186-{j:02d}", source=w["id"], offset=off, ids=ids[off : off + WIN]
            )
        )
    return slices


def record_block(logits_rows, next_ids):
    """The recorder's arithmetic for [b, V] fp32 logits: (ids [b,K] int32, lp [b,K] f32, next_lp [b] f32)."""
    import mlx.core as mx
    from kldcap import capture

    lse = mx.logsumexp(logits_rows, axis=-1, keepdims=True)
    idx, vals = capture.top_k(logits_rows)
    lp = vals - lse
    nxt = mx.array(next_ids, dtype=mx.int32)
    chosen = mx.take_along_axis(logits_rows, nxt[:, None], axis=-1)[:, 0] - lse[:, 0]
    mx.eval(idx, lp, chosen)
    return idx.astype(mx.int32), lp, [float(x) for x in chosen.tolist()]


def stock_pass(model_dir: str, outdir: Path, slices: list[dict]) -> None:
    """In-process mlx-vlm full-sequence forward; the recorder's npz format, every position recorded."""
    import mlx.core as mx
    import numpy as np
    from mlx_vlm import load

    outdir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in slices if not (outdir / f"{s['id']}.npz").exists()]
    if not todo:
        log(f"stock pass: all {len(slices)} windows already in {outdir}")
        return
    model, _processor = load(model_dir)
    lm = model.language_model
    for s in todo:
        ids = mx.array([s["ids"]], dtype=mx.int32)
        out = lm(inputs=ids, cache=lm.make_cache())
        logits = out.logits[0]  # [T, V]
        rows, _vocab = logits.shape
        if rows != WIN:
            raise RuntimeError(
                f"{s['id']}: forward returned {rows} positions, expected {WIN}"
            )
        pos_ids, pos_lp, pos_next = [], [], []
        for start in range(0, rows, BLOCK):
            stop = min(rows, start + BLOCK)
            last = stop == rows
            blk = logits[start:stop].astype(mx.float32)
            # the next id of every position, except the window's last (no next: NaN)
            following = (
                s["ids"][start + 1 : stop + 1]
                if not last
                else s["ids"][start + 1 : stop] + [0]
            )
            idx, lp, nxt = record_block(blk, following)
            pos_ids.append(np.array(idx.tolist(), dtype=np.int32))
            pos_lp.append(np.array(lp.tolist(), dtype=np.float32))
            pos_next.extend(nxt[:-1])
            pos_next.append(float("nan") if last else nxt[-1])
            del blk
        tmp = outdir / f"{s['id']}.tmp.npz"
        np.savez(
            tmp,
            ids=np.concatenate(pos_ids),
            lp=np.concatenate(pos_lp),
            next_lp=np.array(pos_next, dtype=np.float32),
            tokens=np.array(s["ids"], dtype=np.int32),
            ref_calls=np.int64(0),
        )
        tmp.rename(outdir / f"{s['id']}.npz")
        del out, logits, ids
        mx.clear_cache()
        gc.collect()
        log(f"stock {Path(model_dir).name}: {s['id']} done")
    del model
    mx.clear_cache()
    gc.collect()


class _Peak(threading.Thread):
    """Samples a process's RSS (KiB) while it lives; ``peak`` is the maximum seen."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.pid, self.peak, self._stop = pid, 0, threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["ps", "-o", "rss=", "-p", str(self.pid)],
                    capture_output=True,
                    text=True,
                    timeout=5,
                ).stdout.strip()
                if out:
                    self.peak = max(self.peak, int(out))
            except Exception:
                pass
            self._stop.wait(2.0)

    def stop(self) -> int:
        self._stop.set()
        self.join(timeout=5)
        return self.peak


def engine_pass(
    mode: str, tree: str, model_dir: str, cachedir: Path, slices: list[dict]
) -> None:
    """The engine server with capture.py's hooks: prefill (max_tokens=1 over the whole slice) or decode
    (teacher-forced, 33 steps). The prompts are token-id lists: the server runs exactly these ids."""
    from kldcap import capture

    from yunshu_verify.target import Server

    cachedir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in slices if not (cachedir / f"{s['id']}.npz").exists()]
    if not todo:
        log(f"engine {mode}: all {len(slices)} windows already in {cachedir}")
        return
    arch = capture.detect_arch(model_dir, decode=bool(mode == "decode"))
    if arch != "generic":
        raise RuntimeError(
            f"expected the generic layer for gemma4, detect_arch said {arch!r}"
        )
    # the capture arm's server env (capture.capture_env for arm=cand, no --env extras)
    sets = {
        "YUNSHU_DRAFT": "off",
        "YUNSHU_APC_DISK": "0",
        "YUNSHU_APC_MEMORY_GB": "0",
        "YUNSHU_NEXT_TURN_PREFILL": "off",
        "YUNSHU_CONSOLE": "0",
        "YUNSHU_AUTH_DISABLED": "1",
    }
    proc = {
        "KLD_CACHE_DIR": str(cachedir),
        **({"KLD_DECODE": "1"} if mode == "decode" else {}),
        "PYTHONPATH": f"{tree}/python:{tree}",
    }
    log(f"engine {mode}: starting the server on {model_dir}")
    srv = Server(
        Path(model_dir),
        {},
        cachedir / f"_server.{mode}.log",
        argv=capture.serve_argv("cand", arch, model_dir, sets),
        proc_env=proc,
    )
    peak = _Peak(srv.proc.pid)
    peak.start()
    try:
        srv.wait_ready()
        capture.ask(srv.url, srv.model_id, "Say hi.", 8)
        for s in todo:
            ids = s["ids"]
            if mode == "decode":
                prefix, forced = ids[:CUT], ids[CUT:]
            else:
                prefix, forced = ids, []
            (cachedir / "_current.json").write_text(
                json.dumps(dict(wid=s["id"], forced=forced))
            )
            tokens, wall = capture.ask(
                srv.url, srv.model_id, prefix, len(forced) if mode == "decode" else 1
            )
            npz = cachedir / f"{s['id']}.npz"
            if not npz.exists():
                raise RuntimeError(
                    f"{s['id']}: the capture hook wrote no window (prompt_tokens={tokens})"
                )
            import numpy as np

            rec = np.load(npz)
            if mode == "prefill":
                got = [int(x) for x in rec["tokens"]]
                if got != ids:
                    n = min(len(got), len(ids))
                    diff = next((i for i in range(n) if got[i] != ids[i]), None)
                    raise RuntimeError(
                        f"{s['id']}: the server recorded {len(got)} tokens, not the {len(ids)} sent "
                        f"(first value difference at {diff})"
                    )
                if rec["ids"].shape[0] != WIN:
                    raise RuntimeError(
                        f"{s['id']}: prefill recorded {rec['ids'].shape[0]} positions, expected {WIN}"
                    )
            log(f"engine {mode}: {s['id']} done (prompt_tokens={tokens}, {wall:.1f}s)")
    finally:
        srv.stop()
        peak_kb = peak.stop()
        (cachedir / "_current.json").unlink(missing_ok=True)
        log(f"engine {mode}: server stopped, peak RSS {peak_kb / 1048576:.1f} GiB")


def compute_metrics(out: Path, slices: list[dict]) -> dict:
    """KLD(ref||arm) and top-1 per position for every arm against stock bf16, in the spec's bands."""
    import numpy as np
    from kldcap import metrics

    def window(arm: str, wid: str) -> metrics.Window:
        with np.load(out / arm / f"{wid}.npz") as z:
            return metrics.Window(
                ids=z["ids"], lp=z["lp"], next_lp=z["next_lp"], tokens=z["tokens"]
            )

    ref = {s["id"]: window("stock-bf16", s["id"]) for s in slices}
    bands = {
        "last_prompt_token": (CUT, CUT + 1),  # full position 1023
        "forced_32": (CUT + 1, CUT + STEPS),  # full positions 1024..1055
        "prefill_band": (0, CUT),  # full positions 0..1022 (context)
    }
    result: dict = {"slices": {}, "bands": {}}
    for arm in ("stock-4bit", "ours-prefill", "ours-decode"):
        per_band: dict[str, list[float]] = {name: [] for name in bands}
        per_slice = {}
        for s in slices:
            w = window(arm, s["id"])
            rw = ref[s["id"]]
            if arm == "ours-decode":
                # decode window position j <-> full position CUT + j: align the ref to the window
                n = w.ids.shape[0]
                rw = metrics.Window(
                    ids=rw.ids[CUT : CUT + n],
                    lp=rw.lp[CUT : CUT + n],
                    next_lp=rw.next_lp[CUT : CUT + n],
                    tokens=rw.tokens,
                )
            off = CUT if arm == "ours-decode" else 0  # kl index = full position - off
            kl = metrics.kld_per_position(rw, w)
            t1 = metrics.top1_agreement(rw, w)
            per_slice[s["id"]] = dict(
                kld_mean=round(float(kl.mean()), 6),
                top1=round(float(t1.mean()), 4),
                kld_last=round(float(kl[CUT - off]), 6),
            )
            for name, (lo, hi) in bands.items():
                sel = [i - off for i in range(lo, hi) if 0 <= i - off < len(kl)]
                if sel:
                    per_band[name].append(float(np.mean([kl[i] for i in sel])))
        result["slices"][arm] = per_slice
        result["bands"][arm] = {
            name: (round(float(np.mean(v)), 6) if v else None)
            for name, v in per_band.items()
        }
    return result


def main() -> int:
    from yunshu_verify import paths

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tree", default=str(TREE))
    ap.add_argument(
        "--model-4bit",
        default=str(paths.MODELS_PRIMARY / "mlx-community/gemma-4-e4b-it-4bit"),
    )
    ap.add_argument(
        "--model-bf16", default=str(paths.MODELS_PRIMARY / "gemma-4-e4b-it-bf16")
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--only",
        default="",
        help="comma list of: slices,stockbf16,stock4bit,prefill,decode,metrics",
    )
    args = ap.parse_args()
    only = {x for x in args.only.split(",") if x}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def want(name: str) -> bool:
        return not only or name in only

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_4bit)
    slices = build_slices(tok)
    (out / "slices.json").write_text(json.dumps(slices))
    log(
        f"{len(slices)} slices built; first: {slices[0]['id']} from {slices[0]['source']} at offset {slices[0]['offset']}"
    )
    if "slices" in only:
        log("slices-only run: done")
        return 0

    if want("stockbf16"):
        import mlx.core as mx

        stock_pass(args.model_bf16, out / "stock-bf16", slices)
        log(
            f"peak GPU mem after stock-bf16: {mx.metal.get_peak_memory() / 2**30:.1f} GiB"
        )
    if want("stock4bit"):
        import mlx.core as mx

        stock_pass(args.model_4bit, out / "stock-4bit", slices)
        log(
            f"peak GPU mem after stock-4bit: {mx.metal.get_peak_memory() / 2**30:.1f} GiB"
        )
    if want("prefill"):
        engine_pass("prefill", args.tree, args.model_4bit, out / "ours-prefill", slices)
    if want("decode"):
        engine_pass("decode", args.tree, args.model_4bit, out / "ours-decode", slices)
    if want("metrics"):
        result = compute_metrics(out, slices)
        (out / "metrics.json").write_text(json.dumps(result, indent=2))
        log("metrics:")
        for arm, bb in result["bands"].items():
            log(
                f"  {arm}: "
                + "  ".join(
                    f"{k}={v}" if v is not None else f"{k}=None" for k, v in bb.items()
                )
            )
    return 0


if __name__ == "__main__":
    t0 = time.time()
    rc = main()
    log(f"exit rc={rc} after {time.time() - t0:.0f}s")
    sys.exit(rc)
