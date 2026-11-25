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


def _write(path: Path, counts: dict[int, np.ndarray], source: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    arrays: dict[str, Any] = {f"c/{k}": v for k, v in counts.items()}
    np.savez(
        tmp,
        meta=np.array(json.dumps({"version": 1, "source": source})),
        **arrays,
    )
    tmp.replace(path)
    return path


def write_shipped_profile(
    model_dir: str | Path, counts: dict[int, np.ndarray], source: str = ""
) -> Path:
    """The prepare step's output beside the checkpoint (never called by a serving engine)."""
    return _write(profile_path(model_dir), counts, source)


def save_learned_profile(
    model_dir: str | Path, counts: dict[int, np.ndarray], home: str | Path
) -> Path:
    return _write(learned_profile_path(model_dir, home), counts, "online")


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


def warm_slots(
    counts: dict[int, np.ndarray],
    layers: list[int],
    experts: dict[int, int],
    floors: dict[int, int],
    total: int,
    warm: int,
) -> dict[int, int]:
    """Slots per layer for ``total`` slots with up to ``warm`` layers filled completely. A full arena never waits for the
    host (every expert is resident, slot ids come from the device map), so these layers cost what a resident layer costs.
    The filled ones are the layers whose traffic is most spread out (most experts needed to cover it: they miss most when
    sized by concentration); the other layers are sized by ``layer_slots`` over the remaining slots. The total never
    exceeds ``total``: when the remaining layers could not keep their floors, fewer layers are filled."""
    lo = {layer: min(floors[layer], experts[layer]) for layer in layers}
    spread = sorted(
        layers,
        key=lambda ly: (
            -(cover_k(counts[ly], lo[ly], experts[ly]) if ly in counts else experts[ly]),
            ly,
        ),
    )
    n = max(0, min(warm, len(layers)))
    while n > 0:
        full = spread[:n]
        left = total - sum(experts[ly] for ly in full)
        if left >= sum(lo[ly] for ly in layers if ly not in full):
            break
        n -= 1
    out = {ly: experts[ly] for ly in spread[:n]}
    rest = [ly for ly in layers if ly not in out]
    if rest:
        out.update(layer_slots(counts, rest, experts, floors, total - sum(out.values())))
    return out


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
        merged = merge_counts(load_profile(self.model_dir, self.home), delta)
        path = save_learned_profile(self.model_dir, merged, self.home)
        for layer in delta:
            self._base[layer] = counts[layer].astype(np.float64).copy()
        self.saves += 1
        return path
