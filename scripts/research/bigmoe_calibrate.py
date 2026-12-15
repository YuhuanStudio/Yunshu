"""Calibrate expert pruning on a large mixed corpus: pick counts AND REAP saliency of every routed expert, prefill and decode.

  bigmoe_calibrate.py MODEL OUT.npz [--tokens 1050000] [--window 16384] [--decode 64] [--fraction 0.5] [--plan-only]

The old calibration profile was ~3.3K decode tokens; REAP calibrates on ~2.1M tokens. This script routes about a million
tokens of diverse text (agent transcripts, code in several languages, English prose, Chinese text, QA / math / tool
schemas) through the lossless streamed model and records, per layer, per expert and per source category, for prefill rows
and for decode steps separately:

  c/<cat>/<kind>/<layer>   how often the expert was picked
  s/<cat>/<kind>/<layer>   sum over those picks of  router weight x ||expert output||   (REAP saliency numerator)

``bigmoe_make_profile.py --calib OUT.npz`` turns that into an engine profile (counts + mean saliency).

The text is decontaminated against the KLD corpus (no 80-character run of a KLD window appears in a calibration window),
so every KLD window is held out. The run is resumable: the accumulator is written to OUT.npz.partial every few windows
with the ids of the windows done; run it again with the same arguments to continue. A heartbeat prints every minute.
Fails closed: a run whose tap did not see every call, or whose plan is short of tokens, exits 1. GPU: submit through gpuq.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

REPO = Path(host.MAIN_CHECKOUT)
KLD_DIR = host.BUILD_ROOT / "kld-corpus/v1"
DATASETS = host.DATASETS
AGENTBENCH = host.BUILD_ROOT / "agentbench/runs"
MIX = {"agent": 0.35, "code": 0.25, "prose": 0.15, "zh": 0.15, "qa": 0.10}
CJK = re.compile(r"[㐀-鿿]")
SHINGLE, STRIDE = 80, 40
PROMPT_HEAD = "Here is a fragment of a working session:\n\n"
PROMPT_TAIL = "\n\nContinue the work: write the next step."


def heartbeat() -> None:
    def beat():
        while True:
            time.sleep(60)
            print("heartbeat", time.strftime("%H:%M:%S"), flush=True)

    threading.Thread(target=beat, daemon=True).start()


# ---- corpus (numpy / stdlib only) -------------------------------------------------------------------------------


def _h(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8", "ignore"), digest_size=12).digest()


def kld_shingles(directory: Path = KLD_DIR) -> set[bytes]:
    """Hashes of every ``SHINGLE``-character substring of the KLD corpus windows (stride 1)."""
    out: set[bytes] = set()
    for path in sorted(directory.glob("*.txt")):
        text = path.read_text(errors="ignore")
        out.update(
            _h(text[i : i + SHINGLE]) for i in range(0, max(len(text) - SHINGLE, 0) + 1)
        )
    return out


def clean_text(
    text: str, seen: set[bytes], banned: set[bytes], min_dedupe: int = 120
) -> str:
    """Paragraphs of ``text`` that are new (long paragraphs are deduplicated across the whole corpus: agent captures repeat
    the same system prompt and tool list) and do not share an 80-character run with a KLD window."""
    keep = []
    for para in text.split("\n\n"):
        if len(para) >= SHINGLE and any(
            _h(para[i : i + SHINGLE]) in banned
            for i in range(0, len(para) - SHINGLE + 1, STRIDE)
        ):
            continue
        if len(para) >= min_dedupe:
            key = _h(para)
            if key in seen:
                continue
            seen.add(key)
        keep.append(para)
    return "\n\n".join(keep)


def _render_request(path: Path) -> str:
    body = json.loads(path.read_text(errors="ignore"))
    parts = []
    for message in body.get("messages", []):
        content = message.get("content")
        if isinstance(content, list):
            content = "\n".join(
                str(c.get("text", c)) if isinstance(c, dict) else str(c)
                for c in content
            )
        parts.append(f"[{message.get('role', '?')}]\n{content}")
    system = body.get("system")
    if isinstance(system, list):
        system = "\n".join(
            str(c.get("text", c)) if isinstance(c, dict) else str(c) for c in system
        )
    return (f"[system]\n{system}\n\n" if system else "") + "\n\n".join(parts)


def category_texts(cat: str, rng: random.Random) -> list[tuple[str, str]]:
    """(name, text) of every source file of a category, shuffled."""
    items: list[tuple[str, str]] = []

    def files(*globs: str, root: Path = REPO, skip: tuple[str, ...] = ()) -> list[Path]:
        found: list[Path] = []
        for g in globs:
            found += [
                p
                for p in sorted(root.glob(g))
                if p.is_file() and not any(s in p.parts for s in skip)
            ]
        return [p for p in found if 200 < p.stat().st_size < 600_000]

    def read(p: Path) -> str:
        return f"\n\n### {p.name}\n" + p.read_text(errors="ignore")

    if cat == "agent":
        # every recorded request (a conversation at that point; paragraph deduplication drops what repeats), the replies,
        # and the agent-bench transcripts (opencode / Claude Code runs: tool calls, tool output, reasoning)
        runs = REPO / "docs/research/runs"
        for f in sorted(runs.glob("*/artifacts/*/bodies/*-req.json")):
            if 1500 < f.stat().st_size < 3_000_000:
                items.append((f.parent.parent.name, _render_request(f)))
        for f in sorted(runs.glob("*/artifacts/*/bodies/*-resp.txt")):
            if 500 < f.stat().st_size < 3_000_000:
                items.append(
                    (
                        f.parent.parent.name,
                        "\n\n[assistant]\n" + f.read_text(errors="ignore"),
                    )
                )
        for f in sorted((AGENTBENCH).glob("*/*.jsonl")):
            if 1500 < f.stat().st_size < 3_000_000:
                items.append(
                    (
                        f.name,
                        "\n\n" + f.read_text(errors="ignore").replace("\\n", "\n\n"),
                    )
                )
    elif cat == "code":
        paths = files(
            "python/**/*.py",
            "tests/**/*.py",
            "scripts/**/*.py",
            "frontend/src/**/*.ts",
            "frontend/src/**/*.tsx",
            skip=("node_modules", ".venv"),
        )
        paths += files(
            "**/*.py",
            "**/*.js",
            "**/*.go",
            "**/*.rs",
            "**/*.cpp",
            "**/*.java",
            root=DATASETS / "agentic/polyglot-benchmark",
        )
        items = [(p.name, read(p)) for p in paths]
    elif cat == "prose":
        paths = files(
            "docs/**/*.md", "*.md", skip=("research", "archive", "node_modules")
        )
        paths += files("frontend/docs/guides/*.mdx")
        items = [
            (p.name, read(p))
            for p in paths
            if not CJK.search(p.read_text(errors="ignore")[:2000])
        ]
    elif cat == "zh":
        paths = files(
            "frontend/docs/**/*zh*.mdx",
            "frontend/src/i18n/locales/zh-*/*.ts",
            "docs/research/**/*.md",
            skip=("node_modules",),
        )
        for p in paths:
            t = p.read_text(errors="ignore")
            if len(CJK.findall(t)) > 0.15 * max(len(t), 1):
                items.append((p.name, read(p)))
    elif cat == "qa":
        for line in (DATASETS / "gsm8k/gsm8k_test.jsonl").read_text().splitlines():
            r = json.loads(line)
            items.append(
                ("gsm8k", f"\n\nQuestion: {r['question']}\nAnswer: {r['answer']}")
            )
        mm = (DATASETS / "mmlu_pro/mmlu_pro_test.jsonl").read_text().splitlines()
        random.Random(7).shuffle(mm)
        for line in mm[:3000]:
            r = json.loads(line)
            opts = "\n".join(
                f"{chr(65 + i)}. {o}" for i, o in enumerate(r.get("options", []))
            )
            items.append(
                (
                    "mmlu_pro",
                    f"\n\nQuestion ({r.get('category', '')}): {r['question']}\n{opts}\nAnswer: {r.get('answer', '')}\n{r.get('cot_content', '')}",
                )
            )
        for p in sorted((DATASETS / "bfcl").glob("*.json")):
            items.append((p.name, "\n\n" + p.read_text(errors="ignore")[:400_000]))
    else:
        raise ValueError(cat)
    rng.shuffle(items)
    return items


def build_plan(
    tokenizer,
    total_tokens: int,
    window: int,
    seed: int = 20261126,
    mix: dict[str, float] = MIX,
    sources=category_texts,
    banned: set[bytes] | None = None,
) -> list[dict]:
    """Windows of exactly ``window`` tokens, categories interleaved so that a partial run is already mixed. Every window
    is cut at a token boundary from deduplicated, decontaminated text. Raises when a category cannot fill its share."""
    banned = kld_shingles() if banned is None else banned
    seen: set[bytes] = set()
    per_cat: dict[str, list[dict]] = {}
    for cat, share in mix.items():
        want = int(total_tokens * share) // window
        rng = random.Random(f"{seed}:{cat}")
        ids: list[int] = []
        wins: list[dict] = []
        for _, text in sources(cat, rng):
            if len(wins) >= want:
                break
            text = clean_text(text, seen, banned)
            if text.strip():
                ids += tokenizer.encode(text)
            while len(ids) >= window and len(wins) < want:
                chunk, ids = ids[:window], ids[window:]
                wins.append(
                    dict(
                        id=f"{cat}-{len(wins)}",
                        cat=cat,
                        text=tokenizer.decode(chunk),
                        tokens=window,
                    )
                )
        if len(wins) < want:
            raise RuntimeError(
                f"category {cat}: only {len(wins)} of {want} windows of {window} tokens of clean text"
            )
        per_cat[cat] = wins
    plan: list[dict] = []
    for i in range(max(len(v) for v in per_cat.values())):
        for cat in mix:
            if i < len(per_cat[cat]):
                plan.append(per_cat[cat][i])
    return plan


# ---- accumulation (numpy only) ----------------------------------------------------------------------------------


class Calib:
    """Pick counts and saliency sums per (category, kind, layer); kind is ``p`` (prefill rows) or ``d`` (decode steps)."""

    def __init__(self, experts: dict[int, int]) -> None:
        self.experts = experts
        self.c: dict[tuple[str, str, int], np.ndarray] = {}
        self.s: dict[tuple[str, str, int], np.ndarray] = {}
        self.rows: dict[tuple[str, str, int], int] = {}
        self.done: list[str] = []
        self.windows: dict[str, dict] = {}

    def add(
        self, cat: str, kind: str, layer: int, picks: np.ndarray, sal: np.ndarray
    ) -> None:
        """``picks`` / ``sal``: [rows, k] expert ids and router weight x output norm of each pick."""
        n = self.experts[layer]
        key = (cat, kind, layer)
        flat = picks.reshape(-1).astype(np.int64)
        self.c[key] = self.c.get(key, 0.0) + np.bincount(flat, minlength=n)[:n].astype(
            np.float64
        )
        self.s[key] = (
            self.s.get(key, 0.0)
            + np.bincount(
                flat, weights=sal.reshape(-1).astype(np.float64), minlength=n
            )[:n]
        )
        self.rows[key] = self.rows.get(key, 0) + picks.shape[0]

    def save(self, path: str, meta: dict) -> None:
        arrays = {f"c/{c}/{k}/{layer}": v for (c, k, layer), v in self.c.items()}
        arrays.update({f"s/{c}/{k}/{layer}": v for (c, k, layer), v in self.s.items()})
        arrays.update(
            {
                f"n/{c}/{k}/{layer}": np.array(v)
                for (c, k, layer), v in self.rows.items()
            }
        )
        meta = dict(
            meta,
            num_experts={str(k): v for k, v in self.experts.items()},
            done=self.done,
            windows=self.windows,
        )
        tmp = path + ".tmp.npz"
        np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "Calib":
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            self = cls({int(k): v for k, v in meta["num_experts"].items()})
            self.done, self.windows = meta["done"], meta["windows"]
            for key in z.files:
                if key == "meta":
                    continue
                t, cat, kind, layer = key.split("/")
                k = (cat, kind, int(layer))
                {"c": self.c, "s": self.s, "n": self.rows}[t][k] = (
                    z[key].astype(np.float64) if t != "n" else int(z[key])
                )
        return self


# ---- the run (needs the engine) ---------------------------------------------------------------------------------


def install_saliency(model, arenas, cal: Calib, state: dict) -> None:
    """Tap every routed layer's router (it returns (picks, weights)) and hook every arena: each streamed call then adds
    its picks and router weight x ||expert output|| to ``cal`` under ``state["cat"]`` (None: not recording). A hook call is
    matched to its router result by the identity of the picks array (the router's own output goes to the switch
    unchanged): layer-major prefill interleaves several spans' calls on one layer, so "the last router call" is not
    this call's. The weights and the expert outputs of one call must line up with its picks, else the run fails."""
    import mlx.core as mx

    from yunshu_engine.expert_stream import StreamedSwitch

    pending: dict[
        int, list[tuple]
    ] = {}  # layer -> router results (picks, weights) not yet seen by the arena hook
    busy: set[int] = set()
    tapped = 0
    for _, mod in model.named_modules():
        sw = getattr(mod, "switch_mlp", None)
        if isinstance(sw, StreamedSwitch) and getattr(mod, "gate", None) is not None:
            gate, base = mod.gate, type(mod.gate)

            def call(self, *args, _layer=sw.arena.layer, _base=base, **kw):
                # DeepSeek's gate (hash layers 0-2 included) answers a short chunk (1 < L <= DECODE_BLOCK_SIZE) by calling
                # itself once per token (mlx_vlm ``tokenwise``): only the outermost call holds the whole chunk's picks.
                if _layer in busy:
                    return _base.__call__(self, *args, **kw)
                busy.add(_layer)
                try:
                    r = _base.__call__(self, *args, **kw)
                finally:
                    busy.discard(_layer)
                lst = pending.setdefault(_layer, [])
                lst.append(r)
                del lst[
                    :-256
                ]  # a router call that never reaches its switch (probes) must not pile up
                return r

            gate.__class__ = type(base.__name__, (base,), {"__call__": call})
            tapped += 1
    if tapped != len(arenas):
        raise RuntimeError(f"gates tapped {tapped} != arenas {len(arenas)}")

    def hook(layer, inds, out):
        lst = pending.get(layer, [])
        at = next((j for j, q in enumerate(lst) if q[0] is inds), None)
        r = (
            None if at is None else lst.pop(at)
        )  # recorded or not, this router result is consumed
        if state["cat"] is None:
            return
        if r is None or r[1].shape != inds.shape:
            raise RuntimeError(
                f"layer {layer}: the router tap did not see this call (picks {tuple(inds.shape)}, "
                f"{len(lst)} router results pending, matched: {r is not None})"
            )
        k = inds.shape[-1]
        n = inds.size // k
        w = r[1].reshape(n, k)
        flat_out = out.reshape(n, k, out.shape[-1])
        parts = []
        for i in range(
            0, n, 2048
        ):  # the float32 square of a 16K-token chunk would be GBs
            norm = mx.sqrt(
                mx.sum(mx.square(flat_out[i : i + 2048].astype(mx.float32)), axis=-1)
            )
            parts.append(w[i : i + 2048].astype(mx.float32) * norm)
            mx.eval(parts[-1])
        sal = np.concatenate([np.asarray(q) for q in parts])
        cal.add(
            state["cat"],
            "p" if n > 1 else "d",
            layer,
            np.asarray(inds).reshape(n, k),
            sal,
        )
        state["calls"] += 1

    for x in arenas:
        x.saliency = hook


async def run(a) -> Calib:
    os.environ["YUNSHU_ESTREAM_RESIDENT"] = str(a.fraction)
    os.environ["YUNSHU_DRAFT"] = "off"
    os.environ["YUNSHU_GENERIC_HEAD"] = "off"
    from yunshu_engine.engine import Engine

    eng = Engine(a.model)
    await (
        eng.start()
    )  # (--plan-only never gets here: main() plans with the bare tokenizer)
    try:
        arenas = getattr(eng, "_estream_arenas", None)
        if not arenas:
            raise SystemExit("the engine did not stream experts (no arenas)")
        t0 = time.time()
        plan = build_plan(eng._tokenizer, a.tokens, a.window)
        print(
            f"plan: {len(plan)} windows, {sum(w['tokens'] for w in plan)} tokens, built in {time.time() - t0:.0f} s",
            flush=True,
        )
        experts = {x.layer: x.num_experts for x in arenas}
        cal = (
            Calib.load(a.out + ".partial")
            if os.path.exists(a.out + ".partial")
            else Calib(experts)
        )
        print(
            f"resuming with {len(cal.done)} windows done" if cal.done else "fresh run",
            flush=True,
        )

        state = {"cat": None, "calls": 0}
        install_saliency(eng._model, arenas, cal, state)
        for i, win in enumerate(plan):
            if win["id"] in cal.done:
                continue
            state["cat"], t0 = win["cat"], time.time()
            snap = (dict(cal.c), dict(cal.s), dict(cal.rows))
            try:
                out = await eng.generate(
                    messages=[
                        {
                            "role": "user",
                            "content": PROMPT_HEAD + win["text"] + PROMPT_TAIL,
                        }
                    ],
                    max_tokens=a.decode,
                    temperature=0.0,
                )
            finally:
                state["cat"] = None
            rows_p = sum(
                v for (c, k, ly), v in cal.rows.items() if k == "p" and c == win["cat"]
            ) - sum(
                v for (c, k, ly), v in snap[2].items() if k == "p" and c == win["cat"]
            )
            layers_seen = len({ly for (c, k, ly) in cal.rows if c == win["cat"]})
            if layers_seen != len(arenas) or rows_p < win["tokens"] * len(arenas):
                raise SystemExit(
                    f"{win['id']}: tap saw {rows_p} prefill rows over {layers_seen} layers, expected >= {win['tokens'] * len(arenas)}"
                )
            cal.done.append(win["id"])
            cal.windows[win["id"]] = dict(
                cat=win["cat"],
                tokens=win["tokens"],
                completion=out.get("completion_tokens"),
                s=round(time.time() - t0, 1),
            )
            print(i, win["id"], cal.windows[win["id"]], flush=True)
            if len(cal.done) % 4 == 0:
                cal.save(
                    a.out + ".partial",
                    dict(model=a.model, window=a.window, decode=a.decode),
                )
        return cal
    finally:
        await eng.stop()


def main() -> int:
    import asyncio

    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--tokens", type=int, default=1_050_000)
    ap.add_argument("--window", type=int, default=16384)
    ap.add_argument("--decode", type=int, default=64)
    ap.add_argument("--fraction", type=float, default=0.5)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]
    heartbeat()
    if a.plan_only:  # tokenizer only: counts per category, no model load
        from collections import Counter

        from transformers import AutoTokenizer

        plan = build_plan(AutoTokenizer.from_pretrained(a.model), a.tokens, a.window)
        print(
            len(plan),
            "windows",
            dict(Counter(w["cat"] for w in plan)),
            sum(w["tokens"] for w in plan),
            "tokens",
        )
        Path(a.out).write_text(
            json.dumps([{k: w[k] for k in ("id", "cat", "tokens")} for w in plan])
        )
        for cat in MIX:
            w = next(w for w in plan if w["cat"] == cat)
            print("-----", w["id"], repr(w["text"][:200]))
        return 0
    cal = asyncio.run(run(a))
    total = sum(w["tokens"] for w in cal.windows.values())
    if total < 0.95 * a.tokens:
        print(
            f"FAILED: {total} calibration tokens < 95% of {a.tokens}", file=sys.stderr
        )
        return 1
    cal.save(a.out, dict(model=a.model, window=a.window, decode=a.decode, tokens=total))
    print(
        f"complete: {len(cal.done)} windows, {total} prefill tokens -> {a.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
