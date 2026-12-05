"""Which routed experts a streamed layer keeps resident: the routing profile and the per-layer slot allocation.

A profile is the per-layer expert use counts of real decode traffic. One prepared for the checkpoint may ship beside it
(``<model>.estream-profile.npz``, read-only for the engine); what an engine learns while serving goes under its own
state dir keyed by the checkpoint (``<home>/cache/estream/<key>.npz``), so separate jobs never share it. It seeds each layer's arena with the experts the traffic uses most and sizes the
layers (a layer whose traffic concentrates on few experts needs fewer slots, so the freed slots go to the layers
that spread). Replacement stays LRU: on recorded Flash-Next decode traces (replay, ``scripts/research/estream_replay.py``)
the seeded, per-layer-sized arena with LRU replacement had the fewest misses at 25 / 50 / 75 percent resident, cold
and warm, while a heat-decay rule with a swap-in margin lost to plain LRU at 25 percent. Numpy only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

PROFILE_SUFFIX = ".estream-profile.npz"
COVER = 0.9  # a layer needs the experts that cover this share of its traffic


def profile_path(model_dir: str | Path) -> Path:
    """A profile prepared for a checkpoint and shipped beside it: read-only for the engine."""
    d = Path(model_dir)
    return d.with_name(d.name + PROFILE_SUFFIX)


def checkpoint_key(model_dir: str | Path) -> str:
    """Names a checkpoint for learned state: its resolved path and what its files are (names and sizes of the
    safetensors, the config bytes), so a different or changed checkpoint never reads another's profile."""
    d = Path(model_dir).resolve()
    h = hashlib.sha256(str(d).encode())
    for p in sorted(d.glob("*.safetensors")):
        h.update(f"{p.name}:{p.stat().st_size}".encode())
    cfg = d / "config.json"
    if cfg.exists():
        h.update(cfg.read_bytes())
    return h.hexdigest()[:24]


def learned_profile_path(model_dir: str | Path, home: str | Path) -> Path:
    """Where this engine's own learned profile lives: under its state dir (``home`` is YUNSHU home, which tests and
    verify jobs isolate), never beside the model, so two jobs on one checkpoint never share what either learned."""
    return Path(home) / "cache" / "estream" / f"{checkpoint_key(model_dir)}.npz"


def _read(path: Path) -> dict[int, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path) as z:
        return {
            int(k[2:]): z[k].astype(np.float64) for k in z.files if k.startswith("c/")
        }


def _read_saliency(path: Path) -> dict[int, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path) as z:
        out = {
            int(k[2:]): z[k].astype(np.float64) for k in z.files if k.startswith("r/")
        }
    return out or None


def load_saliency(
    model_dir: str | Path, home: str | Path | None = None
) -> dict[int, np.ndarray] | None:
    """Per-layer mean expert saliency ``{layer: float64 [E]}`` (REAP: the mean over the calibration picks of an expert of
    router weight x norm of the expert's output) stored beside the counts of the profile the engine uses (the learned
    one when there is one, else the shipped one), or None when that profile carries none."""
    if home is not None and learned_profile_path(model_dir, home).exists():
        return _read_saliency(learned_profile_path(model_dir, home))
    return _read_saliency(profile_path(model_dir))


def load_profile(
    model_dir: str | Path, home: str | Path | None = None
) -> dict[int, np.ndarray] | None:
    """Per-layer use counts ``{layer: float64 [E]}``: this engine's learned profile when it has one, else the one
    shipped beside the checkpoint, else None."""
    if home is not None:
        learned = _read(learned_profile_path(model_dir, home))
        if learned is not None:
            return learned
    return _read(profile_path(model_dir))


def _write(
    path: Path,
    counts: dict[int, np.ndarray],
    source: str,
    saliency: dict[int, np.ndarray] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    arrays: dict[str, Any] = {f"c/{k}": v for k, v in counts.items()}
    arrays.update({f"r/{k}": v for k, v in (saliency or {}).items()})
    np.savez(
        tmp,
        meta=np.array(json.dumps({"version": 1, "source": source})),
        **arrays,
    )
    tmp.replace(path)
    return path


def write_shipped_profile(
    model_dir: str | Path,
    counts: dict[int, np.ndarray],
    source: str = "",
    saliency: dict[int, np.ndarray] | None = None,
) -> Path:
    """The prepare step's output beside the checkpoint (never called by a serving engine)."""
    return _write(profile_path(model_dir), counts, source, saliency)


def save_learned_profile(
    model_dir: str | Path,
    counts: dict[int, np.ndarray],
    home: str | Path,
    saliency: dict[int, np.ndarray] | None = None,
) -> Path:
    return _write(learned_profile_path(model_dir, home), counts, "online", saliency)


def merge_counts(
    old: dict[int, np.ndarray] | None, new: dict[int, np.ndarray], keep: float = 0.5
) -> dict[int, np.ndarray]:
    """The profile after a session: each layer's old counts and the session's, both normalised to the same total, then
    mixed ``keep : 1 - keep`` (traffic drifts, the older use fades). A layer with no old counts takes the session's."""
    out = {}
    for layer, cur in new.items():
        prev = None if old is None else old.get(layer)
        if prev is None or prev.sum() <= 0 or cur.sum() <= 0:
            out[layer] = (
                cur.astype(np.float64) if cur.sum() > 0 or prev is None else prev
            )
            continue
        out[layer] = keep * prev * (cur.sum() / prev.sum()) + (1.0 - keep) * cur
    for layer, prev in (old or {}).items():
        out.setdefault(layer, prev)
    return out


# picks per layer the learned profile remembers; older use fades past it
PROFILE_HORIZON = 1_000_000.0


def accumulate_counts(
    old: dict[int, np.ndarray] | None,
    delta: dict[int, np.ndarray],
    horizon: float = PROFILE_HORIZON,
) -> dict[int, np.ndarray]:
    """The profile after one more periodic fold: ``old + delta`` per layer (a small delta barely moves a large history,
    ``merge_counts`` would give it half the weight), the whole layer scaled down to ``horizon`` picks once it is larger
    so the profile still follows drifting traffic."""
    out = {}
    for layer, cur in delta.items():
        prev = None if old is None else old.get(layer)
        tot = cur.astype(np.float64) if prev is None else prev.astype(np.float64) + cur
        if tot.sum() > horizon:
            tot = tot * (horizon / tot.sum())
        out[layer] = tot
    for layer, prev in (old or {}).items():
        out.setdefault(layer, prev)
    return out


def profile_from_trace(path: str | Path) -> dict[int, np.ndarray]:
    """Per-layer counts of a decode routing trace (``d/<prompt>/<layer>`` int arrays [steps, top_k])."""
    counts: dict[int, np.ndarray] = {}
    meta = None
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        experts = {int(k): int(v) for k, v in meta["num_experts"].items()}
        for k in z.files:
            if not k.startswith("d/"):
                continue
            _, _, layer = k.split("/", 2)
            layer = int(layer)
            c = np.bincount(z[k].reshape(-1), minlength=experts[layer])[
                : experts[layer]
            ].astype(np.float64)
            counts[layer] = counts.get(layer, 0) + c
    return counts


def cover_k(counts: np.ndarray, lo: int, hi: int) -> int:
    """Experts needed to cover COVER of the traffic, clipped to [lo, hi]."""
    total = float(counts.sum())
    if total <= 0:
        return lo
    cum = np.cumsum(np.sort(counts)[::-1])
    k = int(np.searchsorted(cum, COVER * total)) + 1
    return min(max(k, lo), hi)


PRUNE_CRITERIA = ("frequency", "reap", "contribution")


def prune_scores(
    counts: np.ndarray, saliency: np.ndarray | None, criterion: str
) -> np.ndarray | None:
    """What ranks a layer's experts for pruning: None = by pick count (``frequency``); ``reap`` = mean saliency
    (router weight x output norm per pick, Cerebras REAP); ``contribution`` = mean saliency x picks (the total output
    mass the expert adds). A never-picked expert scores 0 in every criterion."""
    if criterion == "frequency":
        return None
    if criterion not in PRUNE_CRITERIA:
        raise ValueError(
            f"prune criterion must be one of {PRUNE_CRITERIA}, not {criterion!r}"
        )
    if saliency is None:
        raise ValueError(f"criterion {criterion} needs the profile's saliency")
    s = np.where(counts > 0, saliency, 0.0)
    return s * counts if criterion == "contribution" else s


def prune_keep(
    counts: np.ndarray, coverage: float, floor: int, score: np.ndarray | None = None
) -> list[int]:
    """Experts a pruned layer keeps (lossy, ``YUNSHU_ESTREAM_PRUNE_COVERAGE``): how many is set by traffic, the
    smallest number of most-used experts that together cover ``coverage`` of the layer's profiled picks, at least
    ``floor`` (one row's top-k must exist); which ones is set by ``score`` when given (``prune_scores``: the same count
    of experts, ranked by saliency instead of by picks), else the most used. Sorted by expert id. A layer without
    traffic keeps everything."""
    n = len(counts)
    total = float(counts.sum())
    if total <= 0 or not 0.0 < coverage < 1.0:
        return list(range(n))
    order = np.argsort(-counts, kind="stable")
    k = min(
        max(
            int(np.searchsorted(np.cumsum(counts[order]), coverage * total)) + 1, floor
        ),
        n,
    )
    if score is not None:
        order = np.lexsort((-counts, -score))  # score first, picks break ties
    return sorted(int(e) for e in order[:k])


def alias_nearest(rows: np.ndarray, keep: list[int]) -> np.ndarray:
    """int32 [E]: every kept expert maps to itself, every other expert to the kept expert whose router row has the highest
    cosine similarity with its own (experts the router sends the same inputs to are the best stand-ins that need no
    training and no extra weights). ``YUNSHU_ESTREAM_PRUNE_MODE=alias``."""
    n = rows.shape[0]
    unit: np.ndarray = rows.astype(np.float32)
    unit = unit / np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-12)
    out = np.arange(n, dtype=np.int32)
    gone = np.setdiff1d(np.arange(n), np.asarray(keep, dtype=np.int64))
    if gone.size and len(keep):
        kept = np.asarray(sorted(keep), dtype=np.int64)
        out[gone] = kept[np.argmax(unit[gone] @ unit[kept].T, axis=1)]
    return out


def allocate(
    total: int, weights: list[float], lo: list[int], hi: list[int]
) -> list[int]:
    """Integer slots per layer summing to ``total``, proportional to ``weights``, within [lo, hi]."""
    n = len(weights)
    lo = [min(a, b) for a, b in zip(lo, hi, strict=False)]
    total = min(max(total, sum(lo)), sum(hi))
    fixed: dict[int, float] = {}
    while True:
        free = [i for i in range(n) if i not in fixed]
        if not free:
            break
        rem = total - sum(fixed.values())
        wsum = sum(weights[i] for i in free)
        raw = {i: rem * weights[i] / wsum for i in free}
        over = [i for i in free if raw[i] > hi[i]]
        under = [i for i in free if raw[i] < lo[i]]
        if not over and not under:
            break
        for i in over:
            fixed[i] = hi[i]
        for i in under:
            fixed[i] = lo[i]
    out = [0] * n
    for i, v in fixed.items():
        out[i] = int(v)
    free = [i for i in range(n) if i not in fixed]
    if free:
        rem = total - sum(fixed.values())
        wsum = sum(weights[i] for i in free)
        raw = {i: rem * weights[i] / wsum for i in free}
        for i in free:
            out[i] = int(np.floor(raw[i]))
        left = int(round(rem - sum(out[i] for i in free)))
        for i in sorted(free, key=lambda i: (-(raw[i] - np.floor(raw[i])), i))[:left]:
            out[i] += 1
    return out


def layer_slots(
    counts: dict[int, np.ndarray],
    layers: list[int],
    experts: dict[int, int],
    floors: dict[int, int],
    total: int,
) -> dict[int, int]:
    """Slots per layer for ``total`` slots across ``layers``, from each layer's traffic concentration (a layer without a
    profile entry is weighted as if it needed every expert)."""
    lo = [min(floors[layer], experts[layer]) for layer in layers]
    hi = [experts[layer] for layer in layers]
    need: list[float] = [
        max(1, cover_k(counts[layer], lo[i], hi[i])) if layer in counts else hi[i]
        for i, layer in enumerate(layers)
    ]
    return dict(zip(layers, allocate(total, need, lo, hi), strict=False))


def seed_order(counts: np.ndarray) -> list[int]:
    """Experts of a layer by descending use (the ones that were never used are left out)."""
    order = np.argsort(-counts, kind="stable")
    return [int(e) for e in order if counts[e] > 0]


class OnlineProfile:
    """Folds routing counts into the engine's learned profile while serving, not only at shutdown: ``fold`` takes the
    cumulative per-layer counts of a session and merges only what is new since the last fold (so a periodic fold and the
    final one never count a pick twice); ``due`` says when ``interval_s`` has passed since the last fold. Numpy only, the
    clock is injectable."""

    def __init__(
        self,
        model_dir: str | Path,
        home: str | Path,
        interval_s: float = 300.0,
        clock: Any = None,
    ) -> None:
        import time

        self.model_dir, self.home = Path(model_dir), Path(home)
        self.interval_s = interval_s
        self._clock = clock or time.monotonic
        self._base: dict[int, np.ndarray] = {}
        self._last = self._clock()
        self.saves = 0

    def due(self) -> bool:
        return self._clock() - self._last >= self.interval_s

    def fold(self, counts: dict[int, np.ndarray]) -> Path | None:
        delta = {}
        for layer, cur in counts.items():
            d = cur - self._base.get(layer, 0.0)
            if d.sum() > 0:
                delta[layer] = d.astype(np.float64)
        self._last = self._clock()
        if not delta:
            return None
        merged = accumulate_counts(load_profile(self.model_dir, self.home), delta)
        path = save_learned_profile(
            self.model_dir, merged, self.home, load_saliency(self.model_dir, self.home)
        )  # the calibrated mean saliencies stay (they are means, not counts)
        for layer in delta:
            self._base[layer] = counts[layer].astype(np.float64).copy()
        self.saves += 1
        return path
