"""Server-side hooks of the quality gate capture (installed before the CLI starts, so any source tree is measured with its own code).

The job driver (``qrun``) writes ``<dir>/_plan.json`` before each request group: the requests of the group, each with its canonical prompt ids,
the forced continuation and what to record. The hooks match an engine request to its entry by the last ``TAIL`` prompt ids and write
``<dir>/<variant>/<path>/<window id>.npz`` when a window's record is complete (``pos`` = canonical index of the INPUT token, ``ids`` / ``lp`` the
top-K log-probabilities, ``next_lp`` the log-probability of the true next token, ``tokens`` the input ids, ``width`` the verify window each
record came from). ``<dir>/_engage.json`` counts what really ran (rows sharing a batch, verify windows with T > 1, cached tokens of a restore).

Records:
  prefill  every prompt segment the engine pushes through the model (``lane_forward`` of the packed layers, ``fn.prefill`` of Flash-Next, the
           generic layer's ``_call``): the logits of every position, taken through the engine's own head; an APC restore starts at its offset
  decode   the round driver's ``_draw``: the logits of every decode window position of every tapped row. The drawn tokens are REPLACED by the
           forced continuation (teacher forcing), several rows and windows of T > 1 included; a spec window's draft is the oracle (the true
           continuation) and the driver is kept off its pipelined plain step, so the verify forward is the real one.
Output-side controls (``variants``) are applied to the logits at record time (the same forward, so a control carries no arithmetic noise of its
own): ``scale0985`` (logits x 0.985), ``tiesrev`` (equal logits ordered by HIGHER id first), ``tiesgrid`` (logits rounded to a 0.25 grid).
Arm modes patch the engine itself (neutral arithmetic variants and engine-level positive controls), see ``MODES``.
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

K = 32
BLOCK = 128
TAIL = 24
VARIANTS = ("id", "scale0985", "scale995", "scale97", "tiesrev", "tiesgrid")


def _top_k():
    try:
        from . import capture
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import capture
    return capture


def transform(variant: str, logits):
    """(logits after the control, whether equal logits tie by higher id first) for ``variant``."""
    import mlx.core as mx

    if variant == "id":
        return logits, False
    if variant.startswith("scale"):
        return logits * {"scale0985": 0.985, "scale995": 0.995, "scale97": 0.97}[
            variant
        ], False
    if variant == "tiesrev":
        return logits, True
    if variant == "tiesgrid":
        return mx.round(logits * 4.0) / 4.0, False
    raise ValueError(variant)


def topk_rows(logits, nxt, variants):
    """{variant: (ids [b, K] int32, lp [b, K] float32, next_lp [b] float32)} of fp32 logits [b, V]; ``nxt`` [b] int32 (the true next token, -1: none)."""
    import mlx.core as mx

    cap = _top_k()
    out = {}
    for v in variants:
        lg, rev = transform(v, logits)
        lse = mx.logsumexp(lg, axis=-1, keepdims=True)
        if rev:
            idx, vals = cap.top_k(lg[:, ::-1])
            idx = (lg.shape[1] - 1) - idx
        else:
            idx, vals = cap.top_k(lg)
        lp = vals - lse
        chosen = (
            mx.take_along_axis(lg, mx.maximum(nxt, 0)[:, None], axis=-1)[:, 0]
            - lse[:, 0]
        )
        chosen = mx.where(nxt >= 0, chosen, mx.array(float("nan")))
        mx.eval(idx, lp, chosen)
        out[v] = (
            np.array(idx).astype(np.int32),
            np.array(lp).astype(np.float32),
            np.array(chosen).astype(np.float32),
        )
    return out


class Plan:
    """``_plan.json``, re-read when it changes."""

    def __init__(self, path: Path):
        self.path = path
        self._stamp = None
        self.doc: dict = {}

    def current(self) -> dict:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            self.doc, self._stamp = {}, None
            return self.doc
        stamp = (st.st_mtime_ns, st.st_size)
        if stamp != self._stamp:
            self.doc = json.loads(self.path.read_text())
            self._stamp = stamp
        return self.doc

    def match(self, prompt_ids) -> dict | None:
        """The plan entry whose prompt ends like ``prompt_ids``."""
        ids = [int(t) for t in prompt_ids[-TAIL:]]
        for r in self.current().get("reqs", []):
            if (
                r["tail"]
                and ids == r["tail"][-len(ids) :]
                and len(prompt_ids) >= r["prompt_len"]
            ):
                return r
        return None

    def recording(self) -> dict | None:
        """The one request whose prefill is recorded (single-request groups only)."""
        rs = [r for r in self.current().get("reqs", []) if r.get("record_prefill")]
        return rs[0] if len(rs) == 1 else None

    def group(self) -> str:
        return self.current().get("group", "")


class Recorder:
    """Accumulates records per (window, kind) and writes them; one object per server process."""

    def __init__(self, outdir: Path, variants: tuple[str, ...]):
        self.outdir = outdir
        self.variants = variants
        self.plan = Plan(outdir / "_plan.json")
        self.lock = threading.Lock()
        self.engage: dict = {}
        self.pre: dict[str, dict] = {}
        self.restored: dict[str, int] = {}
        self.switches: dict | None = None

    def note(self, key: str, value=1, **kw) -> None:
        with self.lock:
            if kw:
                self.engage.setdefault(key, {})[kw["at"]] = value
            else:
                self.engage[key] = self.engage.get(key, 0) + value
            tmp = self.outdir / "_engage.json.tmp"
            tmp.write_text(json.dumps(self.engage))
            tmp.rename(self.outdir / "_engage.json")

    def note_counters(self) -> None:
        """The server's engagement counters of optimizations a candidate swaps in (``yunshu_counters`` in ``_engage.json``): the
        proof that e.g. the fused Qwen4 prefill ran in the arm, not only that the arm differs. Every counter: a filter here hid that both
        counters SPEC-67 added read 0 (``ran.py`` keeps them per request group)."""
        from yunshu_engine import engagement

        got = {k: v["count"] for k, v in engagement.snapshot().items()}
        with self.lock:
            if got and self.engage.get("yunshu_counters") != got:
                self.engage["yunshu_counters"] = got
                tmp = self.outdir / "_engage.json.tmp"
                tmp.write_text(json.dumps(self.engage))
                tmp.rename(self.outdir / "_engage.json")

    def note_switches(self) -> None:
        """Every variable that can change the arithmetic, as this server has it once a prompt has run (its load sets some itself).
        One record for each part of a server that is started more than once with settings of their own (server J): ``_env.json``, then
        ``_env.1.json``. All shards of a part must have had the same."""
        part = os.environ.get("QG_PART", "0")
        f = self.outdir / ("_env.json" if part == "0" else f"_env.{part}.json")
        from kldcap import qswitches

        salt = os.environ.get("QG_SWITCH_SALT") or qswitches.salt(
            self.outdir.parent.parent
        )
        got = qswitches.snapshot(os.environ, salt)
        if got == self.switches:
            return
        if f.is_file():
            # gpuq adds fields of its own to the JSON files of a finished job
            had = {k: v for k, v in json.loads(f.read_text()).items() if k.isupper()}
            differ = [f"{k}={qswitches.display(k, got.get(k))} ({qswitches.display(k, had.get(k))})" for k in sorted({*had, *got}) if had.get(k) != got.get(k)]  # fmt: skip
            if differ:
                raise RuntimeError(f"part {part} of this capture server had other switches before: " + ", ".join(differ))  # fmt: skip
        else:
            f.write_text(json.dumps(got, indent=1))
        effective = qswitches.settings_snapshot(salt)
        settings_file = self.outdir / (
            "_settings.json" if part == "0" else f"_settings.{part}.json"
        )
        # A fresh hermetic HOME changes default state paths between processes. This
        # is evidence for the current server, not a second switch-equality gate.
        temporary = settings_file.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(effective, indent=1))
        temporary.replace(settings_file)
        self.switches = got

    def write(self, path: str, wid: str, parts: dict) -> None:
        """``parts[variant]``: dict of lists (pos, ids, lp, next, tokens, width)."""
        self.note_counters()
        self.note_switches()
        for v, p in parts.items():
            d = self.outdir / v / path
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / f"{wid}.tmp.npz"
            np.savez(
                tmp,
                pos=np.concatenate(p["pos"]).astype(np.int32),
                ids=np.concatenate(p["ids"]).astype(np.int32),
                lp=np.concatenate(p["lp"]).astype(np.float32),
                next_lp=np.concatenate(p["next"]).astype(np.float32),
                tokens=np.concatenate(p["tokens"]).astype(np.int32),
                width=np.concatenate(p["width"]).astype(np.int8),
            )
            tmp.rename(d / f"{wid}.npz")

    # ---- prefill ------------------------------------------------------------------------------------------------------------------
    def prefill_segment(
        self, seg_tokens: list[int], offset: int | None, hidden, head
    ) -> None:
        """One prompt segment ``seg_tokens`` starting at cache offset ``offset``; ``hidden`` [1, T, D] (or a logits provider via ``head``)."""
        import mlx.core as mx

        req = self.plan.recording()
        if req is None or offset is None:
            return
        ids = req["ids"]
        n = len(seg_tokens)
        if seg_tokens != ids[offset : offset + n]:
            self.note("prefill_foreign_segments")
            return
        wid = req["wid"]
        st = self.pre.get(wid)
        if st is None:
            st = self.pre[wid] = dict(
                next=offset,
                start=offset,
                parts={
                    v: dict(pos=[], ids=[], lp=[], next=[], tokens=[], width=[])
                    for v in self.variants
                },
            )
            self.restored[wid] = offset
        if offset != st["next"]:
            self.note("prefill_bad_windows")
            self.pre.pop(wid, None)
            return
        forced0 = req["forced"][0] if req["forced"] else -1
        for start in range(0, n, BLOCK):
            stop = min(n, start + BLOCK)
            logits = head(hidden[:, start:stop])[0].astype(mx.float32)
            nxt = [
                ids[offset + j + 1] if offset + j + 1 < len(ids) else forced0
                for j in range(start, stop)
            ]
            rec = topk_rows(logits, mx.array(nxt, dtype=mx.int32), self.variants)
            for v, (i, lp, ch) in rec.items():
                p = st["parts"][v]
                p["pos"].append(
                    np.arange(offset + start, offset + stop, dtype=np.int32)
                )
                p["ids"].append(i)
                p["lp"].append(lp)
                p["next"].append(ch)
                p["tokens"].append(np.array(seg_tokens[start:stop], dtype=np.int32))
                p["width"].append(np.ones(stop - start, dtype=np.int8))
        st["next"] = offset + n
        if st["next"] >= len(ids):  # the prompt is complete
            path = SCORED_PREFILL.get(self.plan.group())
            if path:
                self.write(path, wid, st["parts"])
                self.note("prefill_windows")
                self.note("restored", st["start"], at=wid)
            self.pre.pop(wid, None)


SCORED_PREFILL = {
    "plain": "prefill",
    "chunk": "chunk",
    "long": "long_prefill",
    "apc": "apc_prefill",
    "apclong": "apc_long_prefill",
    "apcssd": "apc_ssd_prefill",
    "ref": "ref",
    "shortcold": "short_cold",
    "shortturn": "short_turn",
    "shortagain": "short_restore",
    "handcold": "hand_cold",
    "handadopt": "hand_adopt_prefill",
    "handdisk": "hand_disk_prefill",
    "longtexts": "long_texts",
}
SCORED_DECODE = {
    "plain": "decode",
    "rows": "rows",
    "long": "long_decode",
    "spec": "spec",
    "longspec": "long_spec",
    "apc": "apc_decode",
    "apclong": "apc_long_decode",
    "apcssd": "apc_ssd_decode",
    "shortcold": "short_cold_decode",
    "shortturn": "short_turn_decode",
    "shortagain": "short_restore_decode",
    "shortreject": "short_reject_decode",
    "shortbusy": "short_busy_decode",
    "shortafter": "short_after_decode",
    "handseed": "hand_seed",
    "handserve": "hand_serve",
    "handadopt": "hand_adopt",
    "handdisk": "hand_disk",
}


class RowTap:
    """One tapped request's decode state."""

    def __init__(self, req: dict, path: str, spec: bool):
        self.req, self.path, self.spec = req, path, spec
        self.forced = [int(t) for t in req["forced"]]
        self.cut = int(req["prompt_len"])
        self.i = (
            0  # index into ``forced`` of the pending token (the next logits' input)
        )
        self.step = 0
        self.done = False
        self.parts: dict = {}
        self.wrong = path == "short_reject_decode"  # drafts with one wrong token
        self.keep: int | None = None  # window rows the target keeps of such a draft

    def draft(self) -> list[int]:
        """The next window's draft: the true continuation, or that with one wrong token (``qask.wrong_draft``)."""
        widths = self.req["spec_widths"]
        turn = self.step + (self.cut if self.wrong else 0)
        # on the long windows every second draft is the true text: whole windows and windows that are taken back in turn
        wrong = self.wrong or (self.path == "long_spec" and self.step % 2 == 1)
        self.step += 1
        k = min(widths[turn % len(widths)] - 1, len(self.forced) - 1 - self.i - 1)
        self.keep = None
        if k <= 0:
            return []
        out = self.forced[self.i + 1 : self.i + 1 + k]
        if wrong:
            from kldcap import qask  # the server runs this file as a script

            out, self.keep = qask.wrong_draft(
                self.forced, self.i, k, turn // len(widths) + self.step
            )
        return out


def cache_offset(cache) -> int | None:
    for layer in cache:
        off = getattr(layer, "offset", None)
        if isinstance(off, int):
            return off
    return None


# ---- install ---------------------------------------------------------------------------------------------------------------------------


def install(
    arm: str, arch: str, outdir: Path, variants: tuple[str, ...], mode: str = "base"
) -> Recorder:
    """Install every hook the arm needs into the (not yet started) engine of this process."""
    rec = Recorder(outdir, variants)
    cap = _top_k()
    ref_calls = [0]
    if arm == "ref":
        cap.upcast_attention(ref_calls)
        cap.exact_gdn(arch)
    install_prefill(rec, arch)
    install_decode(rec)
    install_chunk(rec)
    install_no_replay(rec)
    install_eviction_count(rec)
    install_removal_count(rec)
    install_slow_writes(rec)
    install_adoption_count()
    apply_mode(mode, rec)
    return rec


def install_prefill(rec: Recorder, arch: str) -> None:
    from yunshu_engine.round_driver import generic as gen

    if arch in ("qwen3_5", "qwen4"):
        from yunshu_engine.arch.qwen35 import forward as fwd

        def wrap(forward_fn, head_of):
            def run(lm, seg, **kwargs):
                live = rec.plan.recording() is not None
                offset = cache_offset(seg.cache) if live else None
                out = forward_fn(lm, seg, **kwargs)
                if live:
                    rec.prefill_segment(
                        [int(t) for t in seg.tokens.tolist()],
                        offset,
                        out[None],
                        head_of(lm),
                    )
                return out

            return run

        fwd.lane_forward = wrap(
            fwd.lane_forward, lambda lm: lambda h: fwd.logits(lm, h[0])[None]
        )
        try:
            from yunshu_engine.arch.qwen4 import flashnext as fn

            fn.prefill = wrap(
                fn.prefill, lambda lm: lambda h: _top_k().flashnext_head(fn, lm, h)
            )
        except ImportError:
            pass
        return
    original = gen._call

    def hooked(lm, row, *args, **kwargs):
        live = rec.plan.recording() is not None and bool(args)
        offset = cache_offset(row.cache) if live else None
        out = original(lm, row, *args, **kwargs)
        if live:
            rec.prefill_segment(
                [int(t) for t in args[0].reshape(-1).tolist()],
                offset,
                gen._logits_of(out),
                lambda h: h,
            )
        return out

    gen._call = hooked


def install_no_replay(rec: Recorder) -> None:
    """A prompt sent again may skip the forward of its last tokens (``round_driver/replay.py`` writes back the block the same forward left). The short
    suite records that forward, so it always runs there."""
    from yunshu_engine.round_driver import replay

    original = replay.lookup

    def lookup(*args, **kwargs):
        if rec.plan.group().startswith(("short", "hand")):
            rec.note("replays_refused")
            return None
        return original(*args, **kwargs)

    replay.lookup = lookup


def install_eviction_count(rec: Recorder) -> None:
    """How many checkpoints the cache dropped from memory (``ram_evictions``): the busy server's proof that its budget was too small. The table is the
    one the manager builds (``_exact_cache``): the first version wrapped a class of ``apc_manager`` nothing uses any more and read 0 (1223-140225)."""
    from yunshu_engine.cache_observation import ObservedCache

    original = ObservedCache.popitem

    def popitem(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        rec.note("ram_evictions")
        return out

    ObservedCache.popitem = popitem


def install_removal_count(rec: Recorder) -> None:
    """Rows taken out of the batch before their reply ended, and how far they were (``removed_in_prompt``, ``removed_in_reply``). The engine's own ``cancel``
    counter also counts requests that never got a row."""
    from yunshu_engine.round_driver import driver as rd

    original = rd.RoundDriver.remove

    def remove(self, handle, *args, **kwargs):
        for row in self.rows:
            if row.req.handle is handle and not row.finished:
                rec.note("removed_in_reply" if row.generated else "removed_in_prompt")
        return original(self, handle, *args, **kwargs)

    rd.RoundDriver.remove = remove


def install_adoption_count() -> None:
    """Counts every lookup of a takeover in place that took nothing, and the reason it took nothing: too little room in the buffers of the checkpoint it found
    (``qhand.TOO_SMALL``), no checkpoint of that length at all (``qhand.NO_ENTRY``), or the checkpoint is the conversation's own fresh tip and the row is meant to get a copy
    (``qhand.FRESH_TIP``). The engine declines all three without a trace, so a cell without a takeover could not say whether the way was broken, not reached, or simply not
    reachable on that checkpoint. The reasons are counted in the engine's own order, and the hook never raises: a refusal it cannot name is left uncounted, and
    ``qhand.entered`` fails the cell on that."""
    from kldcap import qhand
    from yunshu_engine import apc_manager, engagement

    manager = apc_manager.YunshuAPCManager
    original = getattr(manager, "_try_adopt_exact_entry", None)
    if original is None:  # an older tree has no such way
        return

    def adopt(self, token_ids, args, kwargs, n):
        got = original(self, token_ids, args, kwargs, n)
        if got is None and n > 0:
            engagement.count(qhand.ATTEMPTED)
            try:
                tokens, extra = tuple(map(int, token_ids)), int(self._extra_of(args, kwargs))  # fmt: skip
                with self.lock:
                    held = [
                        (k, e)
                        for k, e in self._exact_cache.items()
                        if len(e.token_ids) == n
                        and int(getattr(e, "extra_hash", 0) or 0) == extra
                        and tuple(e.token_ids) == tokens[:n]
                    ]
                if not held:  # the engine's own loop found nothing to take either
                    engagement.count(qhand.NO_ENTRY)
                elif apc_manager._BACKGROUND.get() and self._is_fresh_tip(held[0][0]):
                    engagement.count(qhand.FRESH_TIP)
                else:
                    room = [
                        int(c.keys.shape[2])
                        for c in apc_manager._kv_cells(held[0][1].prompt_cache)
                    ]  # fmt: skip
                    if room and min(room) < len(tokens):
                        engagement.count(qhand.TOO_SMALL)
            except Exception:  # advisory: an uncounted refusal is what fails the cell, never a crash of the server
                pass
        return got

    manager._try_adopt_exact_entry = adopt


def install_slow_writes(rec: Recorder) -> None:
    """The handover cell: a checkpoint's disk write starts ``qhand.SLOW_WRITE`` seconds late, so the next request always meets it unfinished."""
    import time

    from yunshu_engine.apc_manager import SpillDiskStore

    original = SpillDiskStore._write_payload

    def write(self, *args, **kwargs):
        if rec.plan.group().startswith("hand") and threading.current_thread().name.startswith("apc-disk-"):  # fmt: skip
            from kldcap import qhand

            rec.note("slow_writes")
            time.sleep(qhand.SLOW_WRITE)
        return original(self, *args, **kwargs)

    SpillDiskStore._write_payload = write


def install_chunk(rec: Recorder) -> None:
    """A request group may name its own prefill chunk (``chunk`` of its entries): the driver's chunk is set for the group's prefill steps."""
    from yunshu_engine.round_driver import driver as rd

    original = rd.RoundDriver._prefill_step
    default: dict = {}

    def step(self, *a, **kw):
        if "chunk" not in default:
            default.update(chunk=self.chunk, idle=self.idle_budget)
        req = rec.plan.recording()
        chunk = (req or {}).get("chunk")
        usual = getattr(rec, "chunk", None)  # the arm ``n-chunk``: every other prompt
        self.chunk = int(chunk or usual or default["chunk"])
        self.idle_budget = int(chunk or usual or default["idle"])
        return original(self, *a, **kw)

    rd.RoundDriver._prefill_step = step


def install_decode(rec: Recorder) -> None:
    import mlx.core as mx

    from yunshu_engine.round_driver import driver as rd

    logits_fn, draw_fn = rd.RoundDriver._logits, rd.RoundDriver._draw
    seen: dict = {}

    def logits_hook(self, hidden):
        out = logits_fn(self, hidden)
        seen["logits"] = out
        return out

    def tap_of(row):
        """The row's tap, made at its first draw (kept on the row object: an ``id`` could be reused by a later row)."""
        tap = getattr(row, "_qtap", False)
        if tap is not False:
            return tap
        group = rec.plan.group()
        if group:  # here, because a part that only seeds a cache records nothing
            rec.note_switches()
        path = SCORED_DECODE.get(group)
        req = rec.plan.match(row.req.ids) if path else None
        if req is None or not req["forced"]:
            row._qtap = None
            return None
        tap = RowTap(req, path, spec=bool(req.get("spec_widths")))
        tap.parts = {
            v: dict(pos=[], ids=[], lp=[], next=[], tokens=[], width=[])
            for v in rec.variants
        }
        row._qtap = tap
        return tap

    def draw_hook(self, items, hidden, target_logits=None, **kwargs):
        seen["logits"] = target_logits
        draws = draw_fn(self, items, hidden, target_logits, **kwargs)
        lg = seen.get("logits")
        if not draws or lg is None:
            return draws
        out, off, live = [], 0, 0
        spans = []
        for it in items:
            if it.kind == "d":
                spans.append((it, off, it.count))
                off += it.count
            elif it.end == len(it.row.req.ids):
                spans.append((it, off, 1))
                off += 1
        by_item = {id(d[0]): d for d in draws}
        for it, o, n in spans:
            d = by_item.get(id(it))
            if d is None:
                continue
            tap = tap_of(it.row)
            if tap is None or tap.done:
                out.append(d)
                continue
            if it.kind == "p":
                tap.i = 0
                out.append((it, mx.array([tap.forced[0]], dtype=mx.int32), d[2]))
                continue
            live += 1
            i = tap.i
            if (
                not kwargs.get("ahead") and int(it.row.pending) != tap.forced[i]
            ):  # an ahead draw runs before the row's pending token moves
                rec.note("decode_misaligned")
                tap.done = True
                out.append(d)
                continue
            n_use = min(n, len(tap.forced) - 1 - i)
            if tap.keep is not None and n > tap.keep:  # rows are really taken back
                n_use = min(n_use, tap.keep)
                rec.note("rejected_windows")
                rec.note("rejected_rows", n - n_use)
            tap.keep = None
            nxt = tap.forced[i + 1 : i + 1 + n_use]
            res = topk_rows(
                lg[o : o + n_use].astype(mx.float32),
                mx.array(nxt, dtype=mx.int32),
                rec.variants,
            )
            for v, (ids_, lp, ch) in res.items():
                p = tap.parts[v]
                p["pos"].append(
                    np.arange(tap.cut + i, tap.cut + i + n_use, dtype=np.int32)
                )
                p["ids"].append(ids_)
                p["lp"].append(lp)
                p["next"].append(ch)
                p["tokens"].append(np.array(tap.forced[i : i + n_use], dtype=np.int32))
                p["width"].append(np.full(n_use, n, dtype=np.int8))
            if n > 1:
                rec.note("spec_windows")
            tap.i += n_use
            if tap.i >= len(tap.forced) - 1:
                rec.write(tap.path, tap.req["wid"], tap.parts)
                rec.note(f"{tap.path}_windows")
                tap.done = True
            told = mx.array(tap.forced[i + 1 : i + 1 + n], dtype=mx.int32)
            if told.size < n:
                # the text ends inside this window (the row's own draft can be longer than what is left): the driver
                # needs a token for every window row, so the rest are the model's own
                own = d[1].reshape(-1).astype(mx.int32)
                told = mx.concatenate([told, own[told.size : n]])
            out.append((it, told, d[2]))
        if live > 1:
            rec.note("rows_shared_steps")
        return out or draws

    rd.RoundDriver._logits = logits_hook
    rd.RoundDriver._draw = draw_hook

    # spec windows: the oracle draft, and the non-pipelined (verify) step
    forced_window = rd.RoundDriver._forced_window
    pipeline_ok = rd.RoundDriver._pipeline_ok

    def oracle(self, row, width):
        tap = tap_of(row)
        if tap is None or not tap.spec or tap.done:
            return forced_window(self, row, width)
        return tap.draft()

    def no_pipeline(self):
        if any(
            (t := getattr(r, "_qtap", None)) is not None and t.spec and not t.done
            for r in self.rows
        ):
            return False
        return pipeline_ok(self)

    rd.RoundDriver._forced_window = oracle
    rd.RoundDriver._pipeline_ok = no_pipeline


# ---- arm modes ----------------------------------------------------------------------------------------------------------------------


def round_mantissa(x, bits: int):
    """``x`` rounded to ``bits`` mantissa bits (round to nearest), the dtype kept."""
    import mlx.core as mx

    f = x.astype(mx.float32)
    e = mx.floor(mx.log2(mx.maximum(mx.abs(f), 1e-30)))
    step = mx.power(2.0, e - bits)
    return mx.where(f == 0, f, mx.round(f / step) * step).astype(x.dtype)


def flip_ulps(x, seed: int, share: float = 1 / 64):
    """A 16-bit float array with the last mantissa bit of a random ``share`` of its entries flipped (one unit in the last place, up or down)."""
    import mlx.core as mx

    hit = mx.random.bernoulli(share, x.shape, key=mx.random.key(seed))
    return mx.bitwise_xor(x.view(mx.uint16), hit.astype(mx.uint16)).view(x.dtype)


def _dump_hyper_connections(
    rec: Recorder, layers: tuple[int, ...], spans: int = 4
) -> None:
    """The first ``spans`` prompt spans of 2,048 rows, as they are served: ``hc-<layer>-<module>-<span>.npz`` (bf16 as uint16)."""
    import mlx.core as mx

    names: dict[int, str] = {}
    seen: dict[str, int] = {}

    def index(lm):
        from yunshu_engine.arch.qwen4.family import qwen4_first_module

        for i in layers:
            for n in ("attn_hyper_connection", "mlp_hyper_connection"):
                names[id(getattr(lm.model.layers[i], n))] = f"{i}-{n}"
        cls = qwen4_first_module("language").Qwen4ExpGatedResidual
        original = cls.__call__

        def called(self, hyper_input):
            out = original(self, hyper_input)
            name = names.get(id(self))
            k = seen.get(name, 0) if name else spans
            if hyper_input.shape[1] == 2048 and k < spans and rec.plan.group() == "long":  # fmt: skip
                seen[name] = k + 1
                got = dict(input=hyper_input, mixed=out[0], injection=out[2])
                mx.eval(got)
                np.savez(
                    rec.outdir / f"hc-{name}-{k}.npz",
                    **{a: np.array(b.view(mx.uint16)) for a, b in got.items()},
                )
                rec.note("hyper_connections_dumped")
            return out

        cls.__call__ = called

    _lm_of_first_prefill(index)


def _lm_of_first_prefill(fn):
    """Run ``fn(language_model)`` once, at the first prompt segment (the model is loaded and converted by then)."""
    from yunshu_engine.arch.qwen35 import forward as fwd

    done = [False]

    def wrap(original):
        def run(lm, seg, **kw):
            if not done[0]:
                done[0] = True
                fn(lm)
            return original(lm, seg, **kw)

        return run

    fwd.lane_forward = wrap(fwd.lane_forward)
    try:
        from yunshu_engine.arch.qwen4 import flashnext as flash

        flash.prefill = wrap(flash.prefill)
    except ImportError:
        pass


def apply_mode(mode: str, rec: Recorder) -> None:
    """Engine patches of an arm. Neutral variants only reorder arithmetic; ``c-*`` are engine-level positive controls."""
    if mode in ("base", ""):
        return
    name, _, arg = mode.partition("=")
    if name == "n-rms":
        from kldcap import qneutral

        qneutral.install(int(arg), rec)
    elif name in ("n-ragged", "n-ragged64", "n-ragged256"):
        from yunshu_engine.kernels import ragged_attention as ra

        ra.CHUNK = int(arg or name[len("n-ragged") :] or 128)
    elif name == "n-chunk":
        rec.chunk = int(arg)  # read by ``install_chunk``
    elif name == "n-hc-stock":
        # upstream's hyper-connection loop in the place of the three-dispatch one (the hook asks ``install`` when the model is loaded)
        from yunshu_engine.arch.qwen4.kernels import hc_prefill

        hc_prefill.install = lambda: False
    elif name == "x-hc-dump":
        # ``n-hc-stock`` that also writes what upstream's hyper-connections were given and returned (scripts/research/hc_exactness.py)
        apply_mode("n-hc-stock", rec)
        _dump_hyper_connections(rec, tuple(int(x) for x in arg.split(",")))
    elif name == "n-lanesk":
        from yunshu_engine.blocks import linear as lin

        lin.LaneLinear.sk = int(arg)
    elif name == "n-ulp":
        # rounding noise in every layer: it moves most tokens a little, where a lane split or a chunk size moves a handful
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_unflatten

        seed = int(arg or 1)

        def patch(lm):
            n = 0
            for i, layer in enumerate(lm.model.layers):
                changed = [
                    (k, flip_ulps(v, seed * 1_000_003 + i * 1009 + j))
                    for j, (k, v) in enumerate(tree_flatten(layer.parameters()))
                    if k.split(".")[-1] in ("scales", "biases")
                    and v.dtype in (mx.bfloat16, mx.float16)
                ]
                layer.update(tree_unflatten(changed))
                mx.eval([v for _, v in changed])
                n += len(changed)
            rec.note("ulp_arrays_flipped", n)

        _lm_of_first_prefill(patch)
    elif name == "c-eps":
        value = float(arg or 1e-3)

        def patch(lm):
            n = 0
            for _, m in lm.named_modules():
                if isinstance(getattr(m, "eps", None), float) and hasattr(m, "weight"):
                    m.eps = value  # every norm module: nn.RMSNorm, the gated GDN norm, the head norms
                    n += 1
            rec.note("eps_patched_modules", n)

        _lm_of_first_prefill(patch)
    elif name == "c-layer":
        from mlx.utils import tree_flatten, tree_unflatten

        bits = int(arg or 3)

        def patch(lm):
            layers = lm.model.layers
            layer = layers[int(os.environ.get("QG_LAYER", len(layers) // 2))]
            changed = [
                (k, round_mantissa(v, bits))
                for k, v in tree_flatten(layer.parameters())
                if k.split(".")[-1] in ("scales", "biases", "sbt")
            ]
            layer.update(tree_unflatten(changed))
            rec.note("layer_arrays_rounded", len(changed))

        _lm_of_first_prefill(patch)
    elif name == "c-proj":
        # a loss of a few per cent: the output projection of the mixer in every fourth layer, its scales and biases rounded a second time (bf16 has 7 bits)
        from mlx.utils import tree_flatten, tree_unflatten

        bits = int(arg or 6)

        def patch(lm):
            n = 0
            for layer in lm.model.layers[::4]:
                changed = [
                    (k, round_mantissa(v, bits))
                    for k, v in tree_flatten(layer.parameters())
                    if k.split(".")[-1] in ("scales", "biases", "sbt")
                    and {"out_proj", "o_proj"} & set(k.split("."))
                ]
                if not changed:
                    raise RuntimeError("c-proj: a layer without an output projection")
                layer.update(tree_unflatten(changed))
                n += len(changed)
            rec.note("projection_arrays_rounded", n)

        _lm_of_first_prefill(patch)
    elif name == "sdpa1row":
        patches = os.environ["QG_PATCH_FILE"]
        sys.path.insert(0, str(Path(patches).parent))
        import plain_probe_patches

        plain_probe_patches.apply(["sdpa"])
    else:
        raise RuntimeError(f"unknown capture mode {mode!r}")


def serve_main(argv: list[str]) -> int:
    """``qhooks serve ARM ARCH MODE VARIANTS <yunshu serve args>``: the hooked server."""
    _hermetic.scrub(in_place=True)
    arm, arch, mode, variants = argv[:4]
    outdir = Path(os.environ["QG_DIR"])
    import ran  # this file's directory is sys.path[0] of the server process

    tracer = ran.Tracer(Path(os.environ["QG_TREE"]), outdir)
    tracer.start()  # before the engine is imported: its import is phase "load"
    try:
        install(arm, arch, outdir, tuple(variants.split(",")), mode)
        from yunshu_cli import main as cli

        sys.argv = [sys.argv[0], *argv[4:]]
        cli()
    finally:
        tracer.flush()  # what the shutdown ran (checkpoints persisted at the stop)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        sys.exit(serve_main(sys.argv[2:]))
    sys.exit("qhooks: only `serve`")
