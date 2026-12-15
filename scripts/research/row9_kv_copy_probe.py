"""SPEC-4 addendum row-9 probe v2: does a RESTORED prefill span copy the whole K/V?

Production fn_span logs put a fixed ~220 ms per prefill span at 450K depth (0-64K: 88 ms/span,
128-192K: 149, 448-512K: 437; a fit at 448K gives ~220 ms fixed + 0.73 ms/token). Probe-1
(job 1211-194449-00-s4-row9-128k) measured the WRONG path: the in-process engine's follow-up
turns restored from the APC RAM tier, whose snapshot keeps the live buffer's spare capacity
(+256..+2880 rows here), so no span grew the buffer -- realloc=0 proved nothing about
production, and it wrapped ``apc_manager._restore_kv``, which is the STORE-side clone helper,
not the hit path.

The code reading (mlx_vlm/apc.py + qwen4_exp/language.py + yunshu apc_manager.py) pins the
production mechanism structurally:

- a QSAKVCache entry stores through the generic "checkpoint" tree (it is a KVCache SUBCLASS, so
  the exact-`kv` branch at apc.py:2747 does not take it): the file holds exactly
  ``keys[..., :offset]`` rows (the state getter slices to offset);
- the disk HIT loads with ``disk.load_exact_cache(cache_hash, prefix_len=...)`` -- NO
  min_capacity_tokens (apc.py lookup_exact_cache, ~3461) -- so
  ``reserve_checkpoint_capacity(cache, None)`` returns at once (apc_adapters) and the restored
  cache keeps capacity == file rows: ZERO spare (``QSAKVCache.state`` setter sets
  offset = keys.shape[2]);
- the first delta chunk then takes ``KVCache.update_and_fetch``'s growth branch (cache.py:508):
  ``mx.concatenate([keys, zeros(n_steps*step)])`` -- a whole-buffer copy per QSA layer -- and
  each growth adds only ``ceil(n_new/256)*256`` rows, so EVERY later chunk copies the whole
  buffer again (a 6K delta at chunk 2048 pays ~3 whole copies per layer per turn).

This probe exercises that path on the real model:

- the APC RAM tier keeps the checkpoint (YUNSHU_APC_MEMORY_GB=16) and PERSIST=store writes it
  to the SSD tier; after every turn the probe joins the writer (``disk.flush()``), scans the
  SSD dir, then ``manager.shed_ram(...)`` empties the RAM tier -- so every follow-up turn's
  lookup MUST load from the SSD tier (the production after-restart / after-eviction path);
- per QSA layer's ``update_and_fetch`` the wrapper records id()/capacity of the RAW ``_k``/``_v``
  before and after (the patched ``keys`` property setter lands the concatenate on ``_k``; the
  property getter is never read because it would merge a segment tail), the segment-tail flag,
  offset, n_new, the old buffer's bytes, and the call ms. Two passes per span: a CLEAN pass
  (no per-call eval -> the undisturbed span wall, the copy lands inside it because the chunk's
  attention consumes the grown buffer) and a TIMED pass (per-call ``mx.eval`` -> attributed ms,
  perturbed);
- evidence that the restore really went through the disk path and reserved nothing: every
  ``reserve_checkpoint_capacity`` call (min_capacity_tokens), every ``QSAKVCache.state``
  assignment (restored rows), every ``_restore_kv`` call (expected: none -- it is store-side),
  the captured manager instance, the SSD files and their sizes, and the shed bytes freed.

Depth is calibrated to the exact SERVED prompt length with the checkpoint's own tokenizer
(``prompt_len.build_text``); delta turns are calibrated to exact added-token counts (line then
char binary search over the rendered chat prompt). The 450K run is the addendum's production
scale; the 128K run anchors the depth scaling of the copy cost.

    python scripts/research/row9_kv_copy_probe.py --model DIR --depth 131072 \
        --spans 64,512,2048,6144 --chunk 2048 \
        --apc-dir <build-root>/tmp/s4-apc-probe \
        --out results/row9-kv-copy-128k-v2.json

Probes only; no engine change. Production is read-only; the SSD dir is the probe's own and is
removed after the run. The cache-reserve override (RESERVE_PCT=0, RESERVE_GB=40) is declared
here because P5Plus sits at ~93% full: it admits the probe's ~12 GiB checkpoint writes and
nothing else; the default gates stay untouched for production.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SYSTEM = "You are a helpful assistant."
QUESTION = "\nQuestion: name one function."


def log(msg: str) -> None:
    print(f"[row9v2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- calibration (CPU only)


def msgs_tokens(tok, msgs) -> int:
    """Served-prompt token count of an arbitrary message list — the same rendering the server
    uses (prompt_len.chat_tokens): the shipped chat template when there is one, else the family
    encoder from the arch registry (Qwen4 ships no HF chat_template)."""
    import prompt_len

    kw = {"enable_thinking": False}
    if getattr(tok, "chat_template", None):
        out = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, **kw
        )
        ids = out["input_ids"] if hasattr(out, "keys") else out
    else:
        encoder = prompt_len._family_encoder(tok)
        if encoder is None:
            raise RuntimeError(
                "no chat template and no family encoder: cannot calibrate"
            )
        text = encoder.render(msgs, add_generation_prompt=True, **kw)
        ids = tok.encode(text, add_special_tokens=False)
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return len(ids)


def build_delta(tok, hist, target: int, seed: int):
    """User-message text whose ADDED served tokens (over ``hist``) is <= target, as close as
    the tokenizer allows (char binary search over the pool; the question suffix is included).
    The actual added count is returned and recorded -- BPE boundary merges make the exact
    target sometimes unreachable, and the mechanism does not depend on the last few tokens."""
    from memory_ab import code_doc

    base = msgs_tokens(tok, hist)
    pool = code_doc(seed, (target + 256) * 8)  # generous; ~80 real tokens/line

    def added(content: str) -> int:
        return msgs_tokens(tok, hist + [{"role": "user", "content": content}]) - base

    lo, hi, best = 0, len(pool), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if added(pool[:mid] + QUESTION) <= target:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    content = pool[:best] + QUESTION
    return content, added(content)


# ---------------------------------------------------------------- SSD-tier helpers


def scan_apc(d: Path) -> list:
    out = []
    if d.is_dir():
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.stat().st_size > 0:
                out.append([str(p.relative_to(d)), p.stat().st_size])
    return sorted(out)


def transient(names) -> bool:
    return any(("tmp" in n or ".part" in n or "writing" in n) for n, _ in names)


# ---------------------------------------------------------------- main


async def main(args) -> int:
    import mlx.core as mx

    from yunshu_engine import settings

    settings.set_override("YUNSHU_DRAFT", "off")
    # RAM tier keeps the checkpoint (fast turns); PERSIST=store writes it to SSD; the probe
    # sheds RAM after every turn so the NEXT lookup must load from SSD (zero-spare path).
    settings.set_override("YUNSHU_APC_MEMORY_GB", str(args.apc_gb))
    settings.set_override("YUNSHU_APC_RESERVE_GB", "8")
    settings.set_override("YUNSHU_APC_DISK", "true")
    settings.set_override("YUNSHU_APC_DISK_DIR", str(args.apc_dir))
    settings.set_override("YUNSHU_APC_DISK_GB", "64")
    settings.set_override("YUNSHU_APC_PERSIST", "store")
    # P5Plus is ~93% full: the default gates (10% of volume / 20 GiB) would refuse every
    # write. Declared probe-only override: admit writes while >= 40 GiB stays free.
    settings.set_override("YUNSHU_CACHE_RESERVE_PCT", "0")
    settings.set_override("YUNSHU_CACHE_RESERVE_GB", str(args.cache_reserve_gb))

    import prompt_len
    from memory_ab import code_doc

    # ---- calibrate the depth to the exact served prompt length (tokenizer-verified) ----
    t0 = time.perf_counter()
    tok = prompt_len.load_tokenizer(args.model)
    turn1_text = prompt_len.build_text(
        tok,
        code_doc(args.seed, args.depth * 2),
        args.depth,
        suffix="\nName one function.",
        system=SYSTEM,
    )
    messages1 = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": turn1_text},
    ]
    depth_actual = msgs_tokens(tok, messages1)
    log(
        f"calibrated depth: target {args.depth}, served {depth_actual} "
        f"({time.perf_counter() - t0:.1f}s CPU)"
    )
    if abs(depth_actual - args.depth) > 8:
        log(f"FATAL: depth calibration off by {depth_actual - args.depth}")
        return 2

    apc_dir = Path(args.apc_dir)
    apc_dir.mkdir(parents=True, exist_ok=True)
    if scan_apc(apc_dir):
        log(f"FATAL: {apc_dir} is not empty; refusing to mix namespaces")
        return 2

    if args.dry_run:
        # CPU-only path check: calibrate turn 1 and every delta against the real tokenizer,
        # write the calibration JSON, and stop before the engine (a typo must never cost a
        # production-stop window).
        hist = messages1 + [{"role": "assistant", "content": "ok"}]
        calib = {f"turn1": {"requested": args.depth, "served": depth_actual}}
        for size in args.span_sizes:
            _, added = build_delta(tok, hist, size, args.seed + size)
            calib[f"delta{size}"] = {"requested": size, "added": added}
            log(f"dry-run delta {size}: added {added}")
        Path(args.out).write_text(
            json.dumps({"dry_run": True, "calibration": calib}, indent=1)
        )
        log(f"dry-run OK, wrote {args.out}")
        return 0

    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    engine = Engine(args.model, EngineConfig(prefill_step_size=args.chunk))
    await engine.start()
    log("engine started")

    # ---- instrument the QSA KV cache update_and_fetch (the hypothesised whole-copy) ----
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    QSAKVCache = qwen4_first_module("language").QSAKVCache
    records: list[dict] = []
    span = {"name": None, "on": False, "eval": True}
    orig_update = QSAKVCache.update_and_fetch

    def wrapped_update(self, keys, values):
        if not span["on"]:
            return orig_update(self, keys, values)
        t0 = time.perf_counter()
        kb, vb = (
            self._k,
            self._v,
        )  # RAW attributes: the `keys` getter would merge a tail
        id_k = id(kb) if kb is not None else None
        id_v = id(vb) if vb is not None else None
        cap_k = int(kb.shape[-2]) if kb is not None else 0
        cap_v = int(vb.shape[-2]) if vb is not None else 0
        bytes_k = int(kb.nbytes) if kb is not None else 0
        bytes_v = int(vb.nbytes) if vb is not None else 0
        seg_b = int(self._seg_t)
        off_b = int(self.offset)
        n_new = int(keys.shape[-2]) if keys is not None and keys.ndim >= 3 else 0
        out = orig_update(self, keys, values)
        if span["eval"]:  # force the concatenate/copy inside the timed window
            try:
                mx.eval(list(out) if isinstance(out, tuple) else out)
            except Exception:
                pass
        t1 = time.perf_counter()
        ka, va = self._k, self._v
        id_ka = id(ka) if ka is not None else None
        id_va = id(va) if va is not None else None
        cap_ka = int(ka.shape[-2]) if ka is not None else 0
        cap_va = int(va.shape[-2]) if va is not None else 0
        grew_k = id_k != id_ka or cap_k != cap_ka
        grew_v = id_v != id_va or cap_v != cap_va
        records.append(
            {
                "span": span["name"],
                "ms": round((t1 - t0) * 1e3, 4),
                "realloc_k": bool(grew_k),
                "realloc_v": bool(grew_v),
                "seg_merge": bool(seg_b > 0),
                "off_before": off_b,
                "cap_before": cap_k,
                "off_after": int(self.offset),
                "cap_after": cap_ka,
                "n_new": n_new,
                "old_bytes": bytes_k + bytes_v,
                "headroom_before": cap_k - off_b,
            }
        )
        return out

    QSAKVCache.update_and_fetch = wrapped_update

    # ---- evidence: what the restore path reserved, and what it assigned ----
    reserve_calls: list[dict] = []
    import mlx_vlm.apc_adapters as apc_adapters

    orig_reserve = apc_adapters.reserve_checkpoint_capacity

    def wrapped_reserve(cache, *, min_capacity_tokens, eval_targets=None):
        reserve_calls.append(
            {
                "span": span["name"],
                "type": type(cache).__name__,
                "min_capacity_tokens": min_capacity_tokens,
            }
        )
        return orig_reserve(
            cache, min_capacity_tokens=min_capacity_tokens, eval_targets=eval_targets
        )

    apc_adapters.reserve_checkpoint_capacity = wrapped_reserve

    state_sets: list[dict] = []
    orig_state_fset = QSAKVCache.state.fset

    def state_set(self, value):
        rows = None
        try:
            keys = value[0] if isinstance(value, (tuple, list)) and value else None
            rows = int(keys.shape[2]) if keys is not None else None
        except Exception:
            pass
        state_sets.append({"span": span["name"], "rows": rows})
        return orig_state_fset(self, value)

    QSAKVCache.state = property(QSAKVCache.state.fget, state_set)

    restore_kv_calls: list[dict] = []
    from yunshu_engine import apc_manager

    orig_restore = apc_manager._restore_kv

    def wrapped_restore(c, min_capacity_tokens, targets):
        restore_kv_calls.append(
            {
                "span": span["name"],
                "rows": int(c.offset),
                "min_capacity_tokens": (
                    None if min_capacity_tokens is None else int(min_capacity_tokens)
                ),
            }
        )
        return orig_restore(c, min_capacity_tokens, targets)

    apc_manager._restore_kv = wrapped_restore

    # ---- capture the manager instance (to shed RAM between turns) ----
    from yunshu_engine.apc_manager import YunshuAPCManager

    holder: dict = {}
    lookup_calls: list[dict] = []
    orig_lookup = YunshuAPCManager.lookup_exact_cache

    def wrapped_lookup(self, token_ids, *a, **kw):
        holder["manager"] = self
        lookup_calls.append({"span": span["name"], "tokens": len(token_ids)})
        return orig_lookup(self, token_ids, *a, **kw)

    YunshuAPCManager.lookup_exact_cache = wrapped_lookup

    async def run_turn(messages):
        text = []
        async for piece in engine.generate_stream(
            messages=messages,
            max_tokens=1,
            temperature=0,
            enable_thinking=False,
        ):
            t = piece[0] if isinstance(piece, tuple) else str(piece)
            if t:
                text.append(str(t))
        mx.eval()
        return "".join(text)

    def drain_and_scan(phase: str) -> dict:
        """Join the SSD writer, scan the tier, then empty the RAM tier so the NEXT lookup
        must load from SSD."""
        out: dict = {"disk_files": scan_apc(apc_dir), "shed_freed_bytes": None}
        mgr = holder.get("manager")
        if mgr is not None:
            disk = getattr(mgr, "disk", None)
            if disk is not None:
                try:
                    disk.flush()
                except Exception as exc:  # noqa: BLE001
                    out["flush_error"] = repr(exc)
            out["disk_files"] = scan_apc(apc_dir)
            try:
                out["shed_freed_bytes"] = int(mgr.shed_ram(1 << 62))
            except Exception as exc:  # noqa: BLE001
                out["shed_error"] = repr(exc)
        out["transient_files_pending"] = transient(out["disk_files"])
        log(
            f"{phase}: disk={[(n.split('/')[-1], s) for n, s in out['disk_files']]} "
            f"shed={out['shed_freed_bytes']}"
        )
        return out

    results = {
        "depth_target": args.depth,
        "depth_actual_served": depth_actual,
        "chunk": args.chunk,
        "spans_requested": args.span_sizes,
        "apc_gb": args.apc_gb,
        "apc_dir": str(apc_dir),
        "calibration": {},
    }

    # ---- turn 1: cold-prefill the deep context; its checkpoint goes to SSD ----
    span["name"], span["on"], span["eval"] = "turn1", False, False
    records.clear()
    t0 = time.perf_counter()
    reply1 = await run_turn(messages1)
    t1 = time.perf_counter()
    log(f"turn1 cold done in {t1 - t0:.1f}s")
    results["turn1"] = {
        "cold_prefill_s": round(t1 - t0, 3),
        "after": drain_and_scan("turn1"),
        "state_sets": list(state_sets),
        "reserve_calls": list(reserve_calls),
        "restore_kv_calls": list(restore_kv_calls),
    }
    state_sets.clear()
    reserve_calls.clear()
    restore_kv_calls.clear()

    # ---- follow-up delta turns: each MUST restore from the SSD tier ----
    hist = messages1 + [{"role": "assistant", "content": reply1 or "ok"}]
    results["spans"] = {}
    for size in args.span_sizes:
        entry: dict = {}
        for pass_name, do_eval in (("clean", False), ("timed", True)):
            seed = args.seed + size * 10 + (0 if pass_name == "clean" else 1)
            delta, added = build_delta(tok, hist, size, seed)
            results["calibration"][f"{size}-{pass_name}"] = {
                "requested": size,
                "added": added,
            }
            turn_msgs = hist + [{"role": "user", "content": delta}]
            span["name"] = f"{size}-{pass_name}"
            span["on"], span["eval"] = True, do_eval
            records.clear()
            state_sets.clear()
            reserve_calls.clear()
            restore_kv_calls.clear()
            t0 = time.perf_counter()
            out = await run_turn(turn_msgs)
            t1 = time.perf_counter()
            span["on"] = False
            calls = [r for r in records if r["span"] == span["name"]]
            grew = [r for r in calls if r["realloc_k"] or r["realloc_v"]]
            entry[pass_name] = {
                "wall_ms": round((t1 - t0) * 1e3, 3),
                "added_tokens": added,
                "update_calls": len(calls),
                "realloc_calls": len(grew),
                "realloc_bytes": sum(r["old_bytes"] for r in grew),
                "update_ms_total": round(sum(r["ms"] for r in calls), 3),
                "first_call": calls[0] if calls else None,
                "max_off_before": max((r["off_before"] for r in calls), default=0),
                "max_cap_before": max((r["cap_before"] for r in calls), default=0),
                "min_headroom": min(
                    (r["headroom_before"] for r in calls), default=None
                ),
                "state_sets_during": list(state_sets),
                "reserve_calls_during": list(reserve_calls),
                "restore_kv_calls_during": list(restore_kv_calls),
                "per_call": calls[:80],
            }
            log(
                f"span {size} {pass_name}: wall={entry[pass_name]['wall_ms']}ms "
                f"calls={len(calls)} realloc={len(grew)} "
                f"upd_ms={entry[pass_name]['update_ms_total']} "
                f"off/cap={entry[pass_name]['max_off_before']}/"
                f"{entry[pass_name]['max_cap_before']}"
            )
            entry[pass_name]["after"] = drain_and_scan(f"{size}-{pass_name}")
            # the next turn continues from this turn's prompt + reply
            hist = turn_msgs + [{"role": "assistant", "content": out or "ok"}]
        results["spans"][str(size)] = entry

    QSAKVCache.update_and_fetch = orig_update
    QSAKVCache.state = property(QSAKVCache.state.fget, orig_state_fset)
    apc_adapters.reserve_checkpoint_capacity = orig_reserve
    apc_manager._restore_kv = orig_restore
    YunshuAPCManager.lookup_exact_cache = orig_lookup

    results["device"] = "m5"
    try:
        results["execution_device"] = str(mx.default_device())
    except Exception:
        pass
    Path(args.out).write_text(json.dumps(results, indent=1))
    log(f"wrote {args.out}")

    # ---- verdict summary (printed; the JSON holds every number) ----
    for size, entry in results["spans"].items():
        clean, timed = entry.get("clean", {}), entry.get("timed", {})
        fc = clean.get("first_call") or {}
        log(
            f"span {size}: clean wall {clean.get('wall_ms')}ms, "
            f"first-call off/cap {fc.get('off_before')}/{fc.get('cap_before')} "
            f"(headroom {fc.get('headroom_before')}), realloc {clean.get('realloc_calls')}"
            f"/{clean.get('update_calls')}, timed upd_ms {timed.get('update_ms_total')}"
        )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--depth", type=int, default=131072)
    ap.add_argument("--spans", default="64,512,2048,6144")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--apc-gb", type=int, default=16)
    ap.add_argument("--apc-dir", required=True)
    ap.add_argument("--cache-reserve-gb", type=int, default=40)
    ap.add_argument("--seed", type=int, default=90001)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="CPU-only: calibrate turn 1 + every delta, write the JSON, stop before the engine",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.span_sizes = [int(x) for x in a.spans.split(",")]
    sys.exit(asyncio.run(main(a)))
