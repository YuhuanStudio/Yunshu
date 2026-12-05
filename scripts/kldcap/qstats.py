"""Statistics of the quality gate (CPU, numpy only): paired per-token comparison, block bootstrap, calibrated critical value.

The unit of evidence is one scored token: the arm's top-K logprob record at a position, joined by (window, absolute position) to the
reference's record of the same position. Per token and arm: KLD(ref || arm), the regret ``nll_arm - nll_ref`` of the true next token and
whether the arm's top-1 equals the reference's. A candidate is compared with the base on the SAME tokens; the difference of a cell
(a statistic of a path, optionally of one text domain) is a ratio of block sums, so it is a mean over tokens and bootstraps as one.

Cells (the worse direction is positive):
  kld, nll      mean paired difference of KLD / regret (nats)
  kld_p99, kld_p999, nll_p99, nll_p999
                paired difference of the EXCEEDANCE RATE above the base's own p99 / p99.9 threshold of that quantity: a mean of
                indicators (a handful of windows cannot own it the way they own a raw upper quantile), and the quantile itself is reported
  top1          base top-1 agreement with the reference minus the candidate's

Tokens inside a window are correlated, so the bootstrap resamples BLOCKS of ``BLOCK`` consecutive positions (never single tokens, stratified by
text domain): the same unit for 2K-token windows and for 64K-token windows. ``t = difference / bootstrap SE``.

Calibration (``calibrate``): arithmetic-only variants of the base (a different reduction split, chunking, accumulation) are equal-quality by
construction, so every ordered pair among {base, neutral arms} is a draw of "a change that only reorders arithmetic". The family-wide
critical value ``c`` is the largest ``max over cells of t`` among those pairs, inflated by the factor that makes every leave-one-arm-out
pair pass (``loo_inflation``); the family-wide maximum, not a per-cell level, is what is calibrated, so the number of cells does not create
false FAILs. A candidate passes a path when the maximum ``t`` of its cells is at most ``c`` (an improvement has negative ``t``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BLOCK = 256  # positions per bootstrap block (see ``autocorrelation`` for the measured decorrelation length)
BOOT = 1000  # bootstrap resamples
MEAN_MIN_TOKENS = 1500  # fewer tokens in a cell: the cell is not testable
P99_MIN_TOKENS = 8000  # >= 80 expected exceedances
P999_MIN_TOKENS = 50000  # >= 50 expected exceedances
MIN_BLOCKS = 6
STRATUM_MIN_BLOCKS = 8  # fewer blocks in some text domain: the bootstrap pools the domains
TOP_QUANTILES = (("p99", 0.99, P99_MIN_TOKENS), ("p999", 0.999, P999_MIN_TOKENS))
SE_FLOOR = 1e-15


@dataclass
class ArmScores:
    """One arm's per-token scores on one path. All arrays are aligned by position in a canonical (window, position) order."""

    kld: np.ndarray
    reg: np.ndarray  # nll_arm - nll_ref of the true next token
    top1: np.ndarray  # 1.0 where the arm's top-1 equals the reference's
    block: np.ndarray  # global block index of each token (blocks never span windows)
    stratum: np.ndarray  # integer text-domain label of each token
    keys: np.ndarray | None = (
        None  # structured (window, position) keys, for the join check
    )

    def __len__(self) -> int:
        return int(self.kld.shape[0])

    def identical(self, other: ArmScores) -> bool:
        return bool(
            np.array_equal(self.kld, other.kld)
            and np.array_equal(self.reg, other.reg)
            and np.array_equal(self.top1, other.top1)
        )


@dataclass
class CellSet:
    """Per-block sums of the cells of one (base, candidate) comparison on one path, ready for the bootstrap."""

    names: list[str]
    sums: np.ndarray  # [cells, blocks]
    counts: np.ndarray  # [blocks]
    block_stratum: np.ndarray  # [blocks]
    tokens: dict[str, int]  # tokens behind each cell
    thresholds: dict[str, float] = field(default_factory=dict)
    domain_counts: dict[str, np.ndarray] = field(
        default_factory=dict
    )  # tokens of each text domain per block


def cell_plan(strata: list[str]) -> list[tuple[str, str]]:
    """(cell name, scope): the pooled cells and the per-domain mean cells."""
    cells = [("kld", "all"), ("nll", "all"), ("top1", "all")]
    cells += [
        (f"{name}_{q}", "all") for name in ("kld", "nll") for q, _, _ in TOP_QUANTILES
    ]
    for s in strata:
        cells += [("kld", s), ("nll", s)]
    return cells


def _exceed(x: np.ndarray, thr: float) -> np.ndarray:
    return (x > thr).astype(np.float64)


def make_cells(base: ArmScores, cand: ArmScores, strata: list[str]) -> CellSet:
    """The paired per-block sums of every testable cell. ``strata[i]`` names stratum label ``i``."""
    if len(base) != len(cand):
        raise ValueError("arms cover different tokens")
    blocks, inv = np.unique(base.block, return_inverse=True)
    nb = len(blocks)
    counts = np.bincount(inv, minlength=nb).astype(np.float64)
    block_stratum = np.zeros(nb, dtype=np.int64)
    block_stratum[inv] = base.stratum
    n = len(base)
    paired = {
        "kld": cand.kld - base.kld,
        "nll": cand.reg - base.reg,
        "top1": base.top1 - cand.top1,
    }
    thr: dict[str, float] = {}
    for q, quant, min_tokens in TOP_QUANTILES:
        if n < min_tokens:
            continue
        for what, b, c in (("kld", base.kld, cand.kld), ("nll", base.reg, cand.reg)):
            t = float(np.quantile(b, quant))
            thr[f"{what}_{q}"] = t
            paired[f"{what}_{q}"] = _exceed(c, t) - _exceed(b, t)
    names, rows, tokens = [], [], {}
    for name, scope in cell_plan(strata):
        if name not in paired:
            continue
        mask = None if scope == "all" else (base.stratum == strata.index(scope))
        ntok = n if mask is None else int(mask.sum())
        floor = MEAN_MIN_TOKENS if name in ("kld", "nll", "top1") else P99_MIN_TOKENS
        if ntok < floor:
            continue
        values = paired[name] if mask is None else np.where(mask, paired[name], 0.0)
        rows.append(np.bincount(inv, weights=values, minlength=nb))
        if mask is not None:
            # a per-domain cell counts only its own tokens
            names.append(f"{name}[{scope}]")
        else:
            names.append(name)
        tokens[names[-1]] = ntok
    sums = np.vstack(rows) if rows else np.zeros((0, nb))
    cs = CellSet(names, sums, counts, block_stratum, tokens, thr)
    for i, s in enumerate(strata):
        cs.domain_counts[s] = np.bincount(
            inv, weights=(base.stratum == i).astype(np.float64), minlength=nb
        )
    return cs


def bootstrap_se(
    cs: CellSet, strata: list[str], seed: int = 20261205, boot: int = BOOT
) -> tuple[np.ndarray, np.ndarray]:
    """(difference, bootstrap SE) of every cell; blocks resampled within each text domain (stratified)."""
    rng = np.random.default_rng(seed)
    ncell = cs.sums.shape[0]
    denom_all = cs.counts.sum()
    est = np.zeros(ncell)
    for i, name in enumerate(cs.names):
        den = _denominator(name, cs, strata)
        est[i] = cs.sums[i].sum() / den.sum() if den.sum() else 0.0
    groups = [np.flatnonzero(cs.block_stratum == k) for k in range(len(strata))]
    groups = [g for g in groups if len(g)]
    if groups and min(len(g) for g in groups) < STRATUM_MIN_BLOCKS:
        # a stratum of a few blocks resampled on its own understates the variance: pool the blocks
        groups = [np.arange(cs.sums.shape[1])]
    if not groups or denom_all == 0:
        return est, np.full(ncell, np.inf)
    reps = np.zeros((boot, ncell))
    dens = [_denominator(n, cs, strata) for n in cs.names]
    for lo in range(0, boot, 250):
        hi = min(boot, lo + 250)
        m = hi - lo
        num = np.zeros((m, ncell))
        den = np.zeros((m, ncell))
        for g in groups:
            pick = g[rng.integers(0, len(g), size=(m, len(g)))]  # [m, blocks of g]
            num += cs.sums[:, pick].sum(axis=2).T
            for j in range(ncell):
                den[:, j] += dens[j][pick].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            reps[lo:hi] = np.where(den > 0, num / den, 0.0)
    return est, reps.std(axis=0, ddof=1)


def _denominator(name: str, cs: CellSet, strata: list[str]) -> np.ndarray:
    if "[" in name:
        return cs.domain_counts[name[name.index("[") + 1 : -1]]
    return cs.counts


def compare(
    base: ArmScores,
    cand: ArmScores,
    strata: list[str],
    seed: int = 20261205,
    boot: int = BOOT,
) -> dict:
    """The standardized cells of one comparison: {cell: dict(diff, se, t, n)} plus ``identical``."""
    if base.identical(cand):
        return dict(identical=True, cells={}, tmax=0.0, thresholds={}, tokens=len(base))
    cs = make_cells(base, cand, strata)
    if cs.sums.shape[1] < MIN_BLOCKS or not cs.names:
        return dict(
            identical=False,
            cells={},
            tmax=float("nan"),
            thresholds={},
            tokens=len(base),
        )
    est, se = bootstrap_se(cs, strata, seed, boot)
    cells = {}
    for i, name in enumerate(cs.names):
        s = max(float(se[i]), SE_FLOOR)
        cells[name] = dict(
            diff=float(est[i]), se=float(se[i]), t=float(est[i] / s), n=cs.tokens[name]
        )
    tmax = max(c["t"] for c in cells.values())
    return dict(
        identical=False,
        cells=cells,
        tmax=tmax,
        thresholds=cs.thresholds,
        tokens=len(base),
    )


def autocorrelation(
    x: np.ndarray, block: np.ndarray, lags=(1, 2, 4, 8, 16, 32, 64, 128, 256)
) -> dict[int, float]:
    """Mean lag-k autocorrelation of the within-window deviations of ``x`` (the evidence for the block length)."""
    out = {}
    z = x - x.mean()
    var = float((z * z).mean()) or 1.0
    for lag in lags:
        same = block[lag:] == block[:-lag] if len(x) > lag else np.zeros(0, bool)
        out[lag] = (
            float((z[lag:][same] * z[:-lag][same]).mean() / var)
            if same.any()
            else float("nan")
        )
    return out


# ---- calibration ----------------------------------------------------------------------------------------------------------------------


def _pair_tmax(comparisons: dict[str, dict]) -> float:
    """Family-wide statistic of one comparison over every path: the largest t of any cell."""
    vals = [
        c["tmax"]
        for c in comparisons.values()
        if not c["identical"] and c["tmax"] == c["tmax"]
    ]
    return max(vals) if vals else 0.0


def calibrate(
    pair_tmax: dict[tuple[str, str], float], arms: list[str], base: str
) -> dict:
    """The critical value from the null draws ``pair_tmax[(A, B)]`` (B compared against A as the base, B != A).

    ``c0`` is the largest family-wide maximum over all ordered pairs. ``loo_inflation``: a new candidate is one more neutral arm compared with the
    base, so each neutral arm in turn is left out (every pair that involves it) and the factor that lets its own comparison with the base pass
    at the remaining pairs' maximum is taken; ``c = c0 * max(1, loo)``."""
    draws = [v for v in pair_tmax.values() if v == v]
    if not draws:
        return dict(
            c=float("nan"), c0=float("nan"), loo_inflation=float("nan"), draws=0
        )
    c0 = max(draws)
    loo = 1.0
    for arm in arms:
        if arm == base:
            continue
        rest = [v for (a, b), v in pair_tmax.items() if arm not in (a, b) and v == v]
        mine = pair_tmax.get((base, arm))
        if rest and mine is not None and mine == mine and max(rest) > 0:
            loo = max(loo, mine / max(rest))
    return dict(
        c=float(max(c0, 0.5) * loo),
        c0=float(c0),
        loo_inflation=float(loo),
        draws=len(draws),
        mean=float(np.mean(draws)),
        sd=float(np.std(draws)),
    )


def verdict_path(cmp: dict, c: float) -> str:
    """PASS / FAIL / INCONCLUSIVE of one path's comparison against the critical value."""
    if cmp["identical"]:
        return "PASS"
    if not cmp["cells"] or cmp["tmax"] != cmp["tmax"]:
        return "INCONCLUSIVE"
    return "PASS" if cmp["tmax"] <= c else "FAIL"
