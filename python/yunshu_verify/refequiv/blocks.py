"""MS-138 per-block contracts: raw capture job per model, block attribution of a captured round, and the contract check.

Capture. A job loads the model once per cell of its plan (mode, context) with one op per command buffer and writes the raw dispatch trace, bound-byte
and command-buffer dumps of one decode round and one prefill span per cell. Raw dumps are kept (verify-results/blocks/<commit>/<model>/) so the
attribution can be improved on the CPU without another GPU job.

    python -m yunshu_verify.refequiv.blocks capture --tree <checkout> --model <checkpoint dir> --plan mtp:1024:1,off:32768:8 --out-dir <dir>

Attribution. A command buffer holds one op, so every dispatch has its own GPU interval. Kernel names of the quantized matmuls are opaque hashes, so a
dispatch is assigned to a block by its position in the layer: the norm / core-kernel / norm sequence of every decoder layer splits it into the
mixer (attention or gated-delta-net: input projection, core kernel, output projection), the MLP or MoE, the norm + residual adds, and the tail of
the round (the head matmul and the sampler). ``attribute`` fails closed when no core kernel is recognised or more than ``MAX_OTHER_PCT`` of the time stays
outside a named block; the layer count of each kind is part of the contract (a mixer whose kernel name is not recognised is absorbed into its
neighbour, and the layer count is what shows it).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import cast

from . import cost, perop
from . import trace_diff as td

# Per catalog model: (mode, ctx, prefill_nth) cells. mode "mtp" = the checkpoint MTP head (a 2-row verify window per round), "off" = drafting off
# (a 1-row decode round); prefill_nth picks the n-th prefill step of the request, so a long context measures a chunk that attends a non-empty KV.
PLANS: dict[str, tuple[tuple[str, int, int], ...]] = {
    "qwen3.8-27b-oq4e-mtp": (
        ("mtp", 1024, 1),
        ("mtp", 32768, 8),
        ("off", 1024, 1),
        ("off", 32768, 8),
    ),
    "qwen3.8-flash-next-oq2.5e-mtp": (
        ("mtp", 1024, 1),
        ("mtp", 32768, 8),
        ("off", 1024, 1),
        ("off", 32768, 8),
    ),
    "llama-3.1-8b-instruct-4bit": (
        ("off", 1024, 1),
        ("off", 16384, 4),
    ),  # the generic dense family; 16K keeps prompt + reply inside its 32K window
}


# Phases whose per-block attribution holds. Flash-Next's prefill splits into layers by their norms, and its prefill graph has none per layer (the
# norms are inlined into fused elementwise kernels: 19 of 48 layers were found), so its prefill is not attributed rather than recorded with wrong layers.
PHASES: dict[str, tuple[str, ...]] = {"qwen3.8-flash-next-oq2.5e-mtp": ("decode",)}
ALL_PHASES = ("decode", "prefill")


def phases(model: str) -> tuple[str, ...]:
    return PHASES.get(model, ALL_PHASES)


def expected_layers(cfg: dict, mode: str, phase: str) -> dict:
    """{attention, gdn} layer counts a captured window must show, from the checkpoint's config.json (text_config nested or flat): ``layer_types``
    (linear_attention = gdn, any other = attention), else every layer is attention; an ``mtp`` decode round also runs the MTP head's layers."""
    c = cfg.get("text_config") or cfg
    types = c.get("layer_types") or ["full_attention"] * int(c["num_hidden_layers"])
    out = {"attention": 0, "gdn": 0}
    for t in types:
        out["gdn" if t == "linear_attention" else "attention"] += 1
    if mode == "mtp" and phase == "decode":
        out["attention"] += int(c.get("mtp_num_hidden_layers") or 0)
    return out


def load_config(model_dir: str | Path) -> dict | None:
    try:
        cfg: dict = json.loads((Path(model_dir) / "config.json").read_text())
    except (OSError, ValueError):
        return None
    return cfg


MEM_GB: dict[str, float] = {
    "qwen3.8-flash-next-oq2.5e-mtp": 72.0
}  # gpuq reservation where the catalog default is too small (Flash-Next peaked at 64.6 GB against 60)


def parse_plan(text: str) -> list[tuple[str, int, int]]:
    out = []
    for cell in text.split(","):
        mode, ctx, nth = cell.split(":")
        if mode not in ("mtp", "off"):
            raise ValueError(f"plan cell {cell!r}: mode must be mtp or off")
        out.append((mode, int(ctx), int(nth)))
    return out


def cell_name(mode: str, ctx: int) -> str:
    return f"{mode}-{ctx}"


def capture_cell(
    tree: str, model: str, mode: str, ctx: int, nth: int, logdir: Path, spawn=None
) -> dict:
    """The worker's ready dict (raw dumps) of one cell; ``off`` pins YUNSHU_DRAFT=off on the plain worker mode."""
    from . import runner

    env = dict(perop.ENV)
    if mode == "off":
        env["YUNSHU_DRAFT"] = "off"
    w = (spawn or runner.Worker)(
        tree,
        model,
        "mtp" if mode == "mtp" else "plain",
        ctx,
        logdir / f"blocks-{cell_name(mode, ctx)}.log",
        extra_env=env,
        prefill_nth=nth,
    )
    try:
        ready = dict(w.ready)
    finally:
        w.quit()
    ready["cell"] = {"mode": mode, "ctx": ctx, "prefill_nth": nth}
    return ready


def capture_main(a) -> int:
    a.out_dir.mkdir(parents=True, exist_ok=True)
    bad = 0
    for mode, ctx, nth in parse_plan(a.plan):
        done = a.out_dir / f"{cell_name(mode, ctx)}.json"
        if (
            done.exists() and not a.fresh
        ):  # resumable: a cell a failed or preempted job already wrote is kept
            print(f"{mode}:{ctx}: kept {done.name}", flush=True)
            continue
        try:
            ready = capture_cell(a.tree, a.model, mode, ctx, nth, a.out_dir)
        except Exception as exc:  # a failed cell is reported and the rest still run; the job fails at the end
            print(f"{mode}:{ctx}: FAILED {exc!r}", file=sys.stderr, flush=True)
            bad += 1
            continue
        tmp = done.with_suffix(".tmp")
        tmp.write_text(json.dumps(ready))
        tmp.replace(
            done
        )  # atomic: a killed job never leaves a half-written cell that the resume would keep
        print(
            f"{mode}:{ctx}: captured decode {len(ready['decode_trace'].splitlines())} / prefill {len(ready['prefill_trace'].splitlines())} dispatches",
            flush=True,
        )
    return 1 if bad else 0


# ── attribution ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
BLOCKS = (
    "embed",
    "attention",
    "gdn",
    "mlp",
    "moe",
    "norm_residual",
    "head",
    "sampler",
    "other",
)
MAX_OTHER_PCT = 3.0  # share of the round's GPU time that may stay in "other" before the attribution is refused
NORM = re.compile(
    r"(^|_)rms|layer_?norm|hc_norm"
)  # rms_looped, the fused verify_add_rms, the hyper-connection norms of Flash-Next
ADD = re.compile(r"^(vv|vs|sv)_?add")
CORE_ATTN = re.compile(
    r"sdpa|ragged_attn|attn_qk_norm|attn_gate|attention|rope|flash_attn|qsa|sparse_attn|indexer"
)
CORE_GDN = re.compile(r"gdn|gated_delta|delta_rule|conv1d|ssm|mamba|linear_attn")
MOE_KERNEL = re.compile(
    r"expert|gather_qmm|gather_mm|gather_qmv|moe_|router|argpartition|topk"
)
MATMUL = re.compile(r"qmm|qmv|gemv|gemm|matmul|quantized|nax|steel")


def dispatch_us(n: int, cbs_text: str) -> list[float | None]:
    """GPU microseconds of each of ``n`` dispatches (a command buffer's time is split evenly over the dispatches it encoded; None = unfinished)."""
    out: list[float | None] = [None] * n
    for first, last, s, e in perop.parse_cbs(cbs_text):
        if s < 0 or last <= first:
            continue
        us = max(0.0, e - s) / (last - first)
        for i in range(first, min(last, n)):
            out[i] = us
    return out


def _kind(name: str) -> str:
    n = name.lower()
    if NORM.search(n):
        return "norm"
    if ADD.search(n):
        return "add"
    if "replay" in n:
        return "replay"
    if CORE_GDN.search(n):
        return "core_gdn"
    if CORE_ATTN.search(n):
        return "core_attn"
    return "mm" if MATMUL.search(n) else "other"


def label_dispatches(names: list[str]) -> tuple[list[str], dict]:
    """(block of each dispatch, {layers: {attention, gdn}, headless}). A layer is split by its norms and its first core kernel: PRE (input
    projection, before the core kernel), POST (core kernel and output projection, up to the norm that precedes the MLP), MLP (up to the next layer's
    norm). Raises ValueError when the round does not split into layers."""

    def new() -> dict:
        return {"state": "PRE", "kind": None, "mixer": [], "mlp": [], "mlp_seen": False}

    block: list[str] = [""] * len(names)
    cur = new()
    segs = [cur]
    for i, name in enumerate(names):
        k = _kind(name)
        st = cur["state"]
        if (
            k == "replay"
        ):  # the GDN state replay after the verify pass: its own tail, no layer boundary
            block[i] = "gdn"
            continue
        if k in ("norm", "add"):
            block[i] = "norm_residual"
            if k == "norm" and st == "POST":
                cur["state"] = "MLP"
            elif k == "norm" and st == "MLP" and cur["mlp_seen"]:
                cur = new()
                segs.append(cur)
            continue
        if k in ("core_attn", "core_gdn"):
            kind = "attention" if k == "core_attn" else "gdn"
            if st == "PRE":
                cur["state"] = "POST"
            if cur["kind"] is None:
                cur["kind"] = kind
            cur["mixer"].append(i)
            continue
        if cur["state"] == "MLP":
            cur["mlp"].append(i)
            cur["mlp_seen"] = True
        else:
            cur["mixer"].append(i)
    first_norm = next((i for i, n in enumerate(names) if _kind(n) == "norm"), 0)
    layers = {"attention": 0, "gdn": 0}
    headless = 0
    for seg in segs:
        if seg["kind"] is not None:
            layers[seg["kind"]] += 1
            for i in seg["mixer"]:
                block[i] = seg["kind"]
            moe = any(MOE_KERNEL.search(names[i].lower()) for i in seg["mlp"])
            for i in seg["mlp"]:
                block[i] = "moe" if moe else "mlp"
            continue
        idx = sorted(
            seg["mixer"] + seg["mlp"]
        )  # no core kernel: the head matmul and the sampler (the norm in front of them is norm_residual already)
        if not idx:
            continue
        headless += 1
        seen_mm = False
        for i in idx:
            if _kind(names[i]) == "mm":
                block[i], seen_mm = "head", True
            else:
                block[i] = "sampler" if seen_mm else "head"
    for i in range(first_norm):
        block[i] = (
            "embed"  # the embedding lookup (and PLE / position bookkeeping) in front of the first layer's norm
        )
    if not layers["attention"] and not layers["gdn"]:
        raise ValueError(
            "no core kernel recognised: the dispatch names do not match CORE_ATTN / CORE_GDN"
        )
    return block, {"layers": layers, "headless": headless}


def attribute(
    trace: str, bytes_text: str, cbs: str, routed: float | None = None
) -> dict:
    """Per-block {dispatches, gpu_us, bytes, predicted_us, roofline_pct, share_pct} of one captured window, plus ``layers`` and ``unfinished``.
    ``routed``: the share of the expert weights a decode round reads (bound bytes of expert kernels are scaled by it, as in ``cost.routed_cost``).
    predicted_us prices each dispatch at max(bytes / bandwidth, launch floor), so roofline_pct = predicted / measured (100 = at the byte roofline)."""
    names = [d.name for d in td.parse_dump(trace)]
    lines = cost.parse_bytes(bytes_text)
    if len(names) != len(lines):
        raise ValueError(f"{len(names)} dispatches but {len(lines)} byte lines")
    us = dispatch_us(len(names), cbs)
    block, info = label_dispatches(names)
    rows = {
        b: {"dispatches": 0, "gpu_us": 0.0, "bytes": 0, "predicted_us": 0.0}
        for b in BLOCKS
    }
    unfinished = 0
    for nm, ln, u, b in zip(names, lines, us, block, strict=True):
        nbytes = ln.bound
        if (
            routed is not None
            and routed < 1.0
            and any(x in nm for x in cost.EXPERT_KERNELS)
        ):
            nbytes = int(nbytes * routed)
        r = rows[b or "other"]
        r["dispatches"] += 1
        r["bytes"] += nbytes
        r["predicted_us"] += max(nbytes / (cost.BW_GBPS * 1e3), cost.FLOOR_US)
        if u is None:
            unfinished += 1
        else:
            r["gpu_us"] += u
    total = sum(r["gpu_us"] for r in rows.values())
    out = {}
    for b, r in rows.items():
        if not r["dispatches"]:
            continue
        out[b] = {
            "dispatches": r["dispatches"], "gpu_us": round(r["gpu_us"], 1), "bytes": r["bytes"], "predicted_us": round(r["predicted_us"], 1),
            "roofline_pct": round(100.0 * r["predicted_us"] / r["gpu_us"], 1) if r["gpu_us"] > 0 else None,
            "share_pct": round(100.0 * r["gpu_us"] / total, 1) if total > 0 else None,
        }  # fmt: skip
    other = out.get("other", {}).get("share_pct") or 0.0
    if other > MAX_OTHER_PCT:
        raise ValueError(
            f"{other}% of the GPU time is in no named block (limit {MAX_OTHER_PCT}%): the attribution does not cover this model"
        )
    return {
        "blocks": out,
        "layers": info["layers"],
        "headless": info["headless"],
        "unfinished": unfinished,
        "gpu_us": round(total, 1),
    }


# ── the contract file and its check ────────────────────────────────────────────────────────────────────────────────────────────────────────────
SCHEMA = 1
FILE = Path(__file__).resolve().parents[1] / "block_contracts.json"
DOC = Path(__file__).resolve().parents[3] / "docs" / "reports" / "BLOCK_ROOFLINE.md"
GPU_TOL_PCT = 10.0  # perop's A/A floor is 5 % per kernel; a block sums many kernels
GPU_ABS_US = 30.0  # a block this small moves more than 10 % on noise alone
BYTES_TOL_PCT = 5.0
DECODE_ROWS = {
    "mtp": 2,
    "off": 1,
}  # rows of one round's window: the upper bound of the experts each layer routes to


def key(model: str, mode: str, ctx: int) -> str:
    return f"{model}:{mode}:{ctx}"


def row_from_ready(
    ready: dict,
    moe: tuple[int, int] | None = None,
    cfg: dict | None = None,
    phase_names: tuple[str, ...] = ALL_PHASES,
) -> dict:
    """The per-block row of one cell's raw capture (fails closed on a missing dump, an unattributable round, or, with ``cfg``, a layer count that is
    not the checkpoint's: kernel names this attribution does not know show up as missing layers)."""
    cell = ready["cell"]
    out = {"mode": cell["mode"], "ctx": cell["ctx"]}
    for what in phase_names:
        for k in (f"{what}_trace", f"{what}_bytes", f"{what}_cbs"):
            if not ready.get(k):
                raise RuntimeError(
                    f"{k}: empty (the interposer build lacks the export, or nothing was captured)"
                )
        frac = (
            cost.routed_fraction(moe[0], moe[1], DECODE_ROWS[cell["mode"]])
            if moe and what == "decode"
            else None
        )
        out[what] = attribute(
            ready[f"{what}_trace"], ready[f"{what}_bytes"], ready[f"{what}_cbs"], frac
        )
        if cfg is not None:
            want = expected_layers(cfg, cell["mode"], what)
            if out[what]["layers"] != want:
                raise ValueError(
                    f"{what}: attributed layers {out[what]['layers']} != the checkpoint's {want} (a kernel name the attribution does not know, or a layer boundary it misses)"
                )
    return out


def baseline(row: dict, commit: str) -> dict:
    return {"commit": commit, "mode": row["mode"], "ctx": row["ctx"]} | {
        p: row[p] for p in ALL_PHASES if p in row
    }


def check(contract: dict, fresh: dict) -> list[str]:
    """The blocks of a freshly captured row that regress past the stored contract ([] = holds). Dispatches and layer counts are exact; GPU time
    carries GPU_TOL_PCT (plus GPU_ABS_US) and bound bytes BYTES_TOL_PCT. A block that did not exist in the contract is a regression."""
    out = []
    for phase in (p for p in ALL_PHASES if p in contract):
        if phase not in fresh:
            out.append(f"{phase}: not captured (the contract has it)")
            continue
        c, f = contract[phase], fresh[phase]
        if f.get("unfinished"):
            out.append(
                f"{phase}: {f['unfinished']} command buffers never finished: the GPU time is not complete"
            )
        if c["layers"] != f["layers"]:
            out.append(
                f"{phase}: layers {f['layers']} != contract {c['layers']} (a mixer kernel renamed or a layer added / removed)"
            )
        for b, fb in sorted(f["blocks"].items()):
            cb = c["blocks"].get(b)
            if cb is None:
                out.append(
                    f"{phase}/{b}: a block the contract does not have ({fb['dispatches']} dispatches, {fb['gpu_us']:.0f} us)"
                )
                continue
            if fb["dispatches"] > cb["dispatches"]:
                out.append(
                    f"{phase}/{b}: dispatches {fb['dispatches']} > contract {cb['dispatches']}"
                )
            if fb["gpu_us"] > cb["gpu_us"] * (1 + GPU_TOL_PCT / 100) + GPU_ABS_US:
                out.append(
                    f"{phase}/{b}: GPU {fb['gpu_us']:.0f} us > contract {cb['gpu_us']:.0f} us (+{GPU_TOL_PCT:.0f} % tolerance)"
                )
            if fb["bytes"] > cb["bytes"] * (1 + BYTES_TOL_PCT / 100):
                out.append(
                    f"{phase}/{b}: bound bytes {fb['bytes']} > contract {cb['bytes']}"
                )
    return out


def improvements(contract: dict, fresh: dict) -> list[str]:
    """Blocks that got cheaper than the contract by more than its tolerance (a reason to re-baseline, so the contract keeps biting)."""
    out = []
    for phase in (p for p in ALL_PHASES if p in contract and p in fresh):
        for b, cb in contract[phase]["blocks"].items():
            fb = fresh[phase]["blocks"].get(b)
            if (
                fb
                and fb["gpu_us"] * (1 + GPU_TOL_PCT / 100) + GPU_ABS_US < cb["gpu_us"]
            ):
                out.append(
                    f"{phase}/{b}: GPU {cb['gpu_us']:.0f} -> {fb['gpu_us']:.0f} us"
                )
    return out


def problems(doc: dict) -> list[str]:
    """Structural faults of the stored file (T0): every row has both phases, every block its five numbers, and the shares add up."""
    out = []
    if doc.get("schema") != SCHEMA:
        out.append(f"schema {doc.get('schema')!r}, want {SCHEMA}")
    for k, row in sorted((doc.get("rows") or {}).items()):
        try:
            if "decode" not in row:
                out.append(f"{k}: no decode phase")
            for phase in (x for x in ALL_PHASES if x in row):
                p = row[phase]
                if p.get("unfinished"):
                    out.append(f"{k}/{phase}: recorded with unfinished command buffers")
                for b, v in p["blocks"].items():
                    if b not in BLOCKS or any(
                        x not in v
                        for x in (
                            "dispatches",
                            "gpu_us",
                            "bytes",
                            "predicted_us",
                            "roofline_pct",
                            "share_pct",
                        )
                    ):
                        out.append(f"{k}/{phase}/{b}: malformed block")
                if abs(sum(v["share_pct"] for v in p["blocks"].values()) - 100) > 1.0:
                    out.append(f"{k}/{phase}: block shares do not add up to 100 %")
        except (KeyError, TypeError) as exc:
            out.append(f"{k}: malformed ({exc!r})")
    return out


def render_table(doc: dict) -> str:
    """The doc page: one table per row and phase, then the blocks furthest from the roofline ranked by the time they could give back."""
    lines = [
        "# Per-block performance contracts",
        "",
        "Generated from `python/yunshu_verify/block_contracts.json` by `yunshu-verify blocks --write` (do not edit by hand). One row is one decode round",
        "(`mtp` = the 2-row verify window of an MTP round, `off` = 1-row decode without drafting) or one prefill span (a 2048-token chunk; at 16K / 32K the 4th / 8th chunk,",
        "which attends a non-empty KV). Times are one op per command buffer: attribution time, not the served round time. `roofline %` = predicted / measured, where",
        "predicted prices every dispatch at max(bound bytes / 540 GB/s, 3 us launch floor): 100 = at the byte roofline; a low value is time the bytes do not explain",
        "(compute, latency, serialisation). Bound bytes count an allocated KV buffer whole and, for MoE decode, only the routed experts. Prefill is compute-bound, so",
        "its byte roofline is a floor, not a target. One op per command buffer adds a fixed launch / drain cost (~20 us) to every dispatch, so blocks of many tiny dispatches (norm_residual, sampler, embed) read far from the roofline here while the served round fuses them into few command buffers: read their gap as a dispatch-count cost. roofline % above 100 means the bound-byte range overstates what the kernel touches (an allocated KV or weight range counts whole). Contract tolerance: dispatches and layer counts exact, GPU time +10 % (+30 us), bytes +5 %.",
        "",
        "Flash-Next has no prefill rows: its prefill graph has no per-layer norm dispatches to split the layers by (19 of 48 layers were found), and a layer count that is not",
        "the checkpoint's is an error (`blocks.PHASES`).",
        "",
    ]
    gaps = []
    for k, row in sorted(doc["rows"].items()):
        for phase in (x for x in ALL_PHASES if x in row):
            p = row[phase]
            lines += [f"## {k} {phase} ({p['gpu_us'] / 1000:.1f} ms, layers {p['layers']}, commit {row['commit'][:8]})", "",
                      "| block | dispatches | GPU ms | share % | MB | predicted ms | roofline % |", "|---|---|---|---|---|---|---|"]  # fmt: skip
            for b in BLOCKS:
                v = p["blocks"].get(b)
                if not v:
                    continue
                lines.append(
                    f"| {b} | {v['dispatches']} | {v['gpu_us'] / 1000:.2f} | {v['share_pct']} | {v['bytes'] / 1e6:.0f} | {v['predicted_us'] / 1000:.2f} | {v['roofline_pct']} |"
                )
                if phase == "decode":
                    gaps.append((v["gpu_us"] - v["predicted_us"], k, b, v))
            lines.append("")
    lines += ["## Decode blocks furthest from the roofline (time the byte model does not explain, largest first)", "",
              "| row | block | GPU ms | predicted ms | gap ms | roofline % |", "|---|---|---|---|---|---|"]  # fmt: skip
    for gap, k, b, v in sorted(gaps, key=lambda g: -g[0])[:15]:
        lines.append(
            f"| {k} | {b} | {v['gpu_us'] / 1000:.2f} | {v['predicted_us'] / 1000:.2f} | {gap / 1000:.2f} | {v['roofline_pct']} |"
        )
    return "\n".join(lines) + "\n"


def load(path: Path | None = None) -> dict:
    path = path or FILE
    return (
        json.loads(path.read_text())
        if path.exists()
        else {"schema": SCHEMA, "rows": {}}
    )


def harvest(
    root: Path, moe_of=lambda model: None, cfg_of=lambda model: None
) -> tuple[dict, list[str]]:
    """({key: row}, errors) of every raw capture under ``root`` (<root>/<model>/<mode>-<ctx>.json); one bad cell does not hide the others.
    ``cfg_of(model)`` is the checkpoint's config.json: with it every row's layer counts are checked against the checkpoint."""
    rows, errs = {}, []
    for f in sorted(root.glob("*/*.json")):
        try:
            ready = json.loads(f.read_text())
            cell = ready["cell"]
            model = f.parent.name
            rows[key(model, cell["mode"], cell["ctx"])] = row_from_ready(
                ready, moe_of(model), cfg_of(model), phases(model)
            )
        except (KeyError, ValueError, RuntimeError) as exc:
            errs.append(f"{f.parent.name}/{f.name}: {exc}")
    return rows, errs


def planned_keys(models) -> list[str]:
    """Every (model, mode, ctx) key the plans of ``models`` capture: a capture set that lacks one is incomplete, not a pass."""
    return [key(m, mode, ctx) for m in models for mode, ctx, _ in PLANS[m]]


# ── noise of the capture ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def noise(a: dict, b: dict) -> list[dict]:
    """Per (phase, block) spread of the GPU time between two captures of one cell: [{phase, block, a_us, b_us, spread_us, spread_pct}], where
    spread_pct is |a - b| / min(a, b), the largest relative step either capture could take to reach the other. Dispatch counts and layers are
    compared too: a difference there is a fault (the same commit must give the same graph) and is returned as ``{"fault": ...}``."""
    out: list[dict] = []
    for phase in (p for p in ALL_PHASES if p in a and p in b):
        pa, pb = a[phase], b[phase]
        if pa["layers"] != pb["layers"]:
            out.append({"fault": f"{phase}: layers {pa['layers']} != {pb['layers']}"})
        for blk in sorted(set(pa["blocks"]) | set(pb["blocks"])):
            x, y = pa["blocks"].get(blk), pb["blocks"].get(blk)
            if x is None or y is None:
                out.append({"fault": f"{phase}/{blk}: in one capture only"})
                continue
            if x["dispatches"] != y["dispatches"]:
                out.append(
                    {
                        "fault": f"{phase}/{blk}: dispatches {x['dispatches']} != {y['dispatches']}"
                    }
                )
            lo = min(x["gpu_us"], y["gpu_us"])
            out.append({
                "phase": phase, "block": blk, "a_us": x["gpu_us"], "b_us": y["gpu_us"],
                "spread_us": round(abs(x["gpu_us"] - y["gpu_us"]), 1),
                "spread_pct": round(100.0 * abs(x["gpu_us"] - y["gpu_us"]) / lo, 1) if lo > 0 else None,
            })  # fmt: skip
    return out


def noise_uncovered(rows: list[dict]) -> list[str]:
    """Blocks whose spread between two captures exceeds the contract's tolerance (GPU_TOL_PCT + GPU_ABS_US): the tolerance would fail an unchanged tree."""
    out = []
    for r in rows:
        if "fault" in r:
            out.append(r["fault"])
        elif (
            r["spread_us"] > min(r["a_us"], r["b_us"]) * GPU_TOL_PCT / 100 + GPU_ABS_US
        ):
            out.append(
                f"{r['phase']}/{r['block']}: {r['a_us']:.0f} vs {r['b_us']:.0f} us ({r['spread_pct']} %) is wider than the tolerance"
            )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--tree", required=True)
    c.add_argument("--model", required=True, help="checkpoint directory")
    c.add_argument(
        "--plan", required=True, help="mode:ctx:prefill_nth,... (mode mtp|off)"
    )
    c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument(
        "--fresh",
        action="store_true",
        help="capture every cell again (default: keep the cells already written)",
    )
    c.set_defaults(fn=capture_main)
    a = ap.parse_args(argv)
    return cast(int, a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
