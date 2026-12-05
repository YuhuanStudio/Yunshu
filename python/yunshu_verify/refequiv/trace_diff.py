"""Pure logic of the refactor equivalence cell: compare two ordered Metal dispatch sequences, and the host-overhead statistics.

A dispatch line is what ``metalrt_cap_dump`` (scripts/research/metalrt_trace.mm) writes:
``name TAB gx,gy,gz TAB tx,ty,tz TAB T|G TAB barrier TAB bindings TAB threadgroup-bytes``.
"""

from __future__ import annotations

import random
import statistics
from collections import Counter
from typing import Any, NamedTuple, cast


class Dispatch(NamedTuple):
    name: str
    grid: tuple[int, int, int]
    tpg: tuple[int, int, int]
    kind: str
    barrier: int
    binds: int
    tg_bytes: int

    def show(self) -> str:
        return f"{self.name} grid={self.grid} tg={self.tpg} {self.kind} barrier={self.barrier} binds={self.binds} tgmem={self.tg_bytes}"


def parse_dump(text: str) -> list[Dispatch]:
    """Parse a ``metalrt_cap_dump`` text; a malformed line raises ValueError (fail closed, never skipped)."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line:
            continue
        f = line.split("\t")
        if len(f) != 7:
            raise ValueError(f"dump line {n}: {len(f)} fields, want 7: {line[:80]!r}")
        out.append(
            Dispatch(
                f[0],
                tuple(int(x) for x in f[1].split(",")),  # type: ignore[arg-type]
                tuple(int(x) for x in f[2].split(",")),  # type: ignore[arg-type]
                f[3],
                int(f[4]),
                int(f[5]),
                int(f[6]),
            )
        )
    return out


def diff_traces(base: list[Dispatch], cand: list[Dispatch], context: int = 2) -> dict:
    """{equal, first_index, first_base, first_cand, context, count_base, count_cand, only_base, only_cand, changed}.

    ``first_*`` is the first differing dispatch (one side None when a sequence ends early); ``only_base``/``only_cand`` are the
    per-pipeline count surpluses (the summary diff), ``changed`` the dispatches at equal positions whose launch shape differs."""
    n = min(len(base), len(cand))
    first = next((i for i in range(n) if base[i] != cand[i]), None)
    if first is None and len(base) != len(cand):
        first = n
    cb, cc = Counter(d.name for d in base), Counter(d.name for d in cand)
    res: dict[str, Any] = {
        "equal": first is None,
        "count_base": len(base),
        "count_cand": len(cand),
        "first_index": first,
        "only_base": dict((cb - cc).most_common(12)),
        "only_cand": dict((cc - cb).most_common(12)),
    }
    if first is not None:
        res["first_base"] = base[first].show() if first < len(base) else None
        res["first_cand"] = cand[first].show() if first < len(cand) else None
        lo = max(0, first - context)
        res["context"] = [d.show() for d in base[lo:first]]
        res["changed"] = sum(
            1 for i in range(n) if base[i] != cand[i] and base[i].name == cand[i].name
        )
    return res


def diff_streamed(
    base: list[Dispatch],
    cand: list[Dispatch],
    misses: tuple[int, int] | None = None,
    control: list[Dispatch] | None = None,
) -> dict:
    """``diff_traces`` for a PREFILL under expert streaming. Two processes of the SAME tree differ in the number of ``g1_copy`` dispatches
    (11-24 GLM-5.3 A/A twice: 856 vs 859, then 859 vs 856, with the arena loads and staged stacks EQUAL on both sides: the extra copies are
    three ``g1_copy`` of a 261x128 slice, not slot fills, so no load counter explains them). The copies are dropped from both sides and the
    rest is compared on name, grid, threadgroup and kind in order; binding counts and barrier flags are not compared in this mode (the
    dispatch after a copy inherits another encoder state).

    The copy COUNT is judged against what two processes of the base tree did: with ``control`` (the second base process) the candidate's
    count must equal the base's or the control's (the observed binary variation; a refactor that adds a copy per layer, ~78 more, lands
    outside both). Without a control (a base-cache hit) the old per-load rule applies: copies per arena load / staged stack equal on both
    sides, and a copy with no load behind it is a difference. ``ignored`` reports what was dropped."""

    def is_copy(d: Dispatch) -> bool:
        return d.name.startswith("g1_copy")

    def keep(t: list[Dispatch]) -> list[Dispatch]:
        return [d._replace(barrier=0, binds=0) for d in t if not is_copy(d)]

    res = diff_traces(keep(base), keep(cand))
    cb, cc = sum(map(is_copy, base)), sum(map(is_copy, cand))
    res["ignored"] = {"base": cb, "cand": cc}
    if control is not None:
        allowed = sorted({cb, sum(map(is_copy, control))})
        res["copies_allowed"] = allowed
        ok = cc in allowed
        res["copies_explained"] = ok
        if misses is not None:
            res["misses"] = {"base": misses[0], "cand": misses[1]}
    elif misses is None:
        res["copies_explained"] = (
            # an old worker record without the load count and no control: nothing proves the copies
            None
        )
        ok = False
    else:
        mb, mc = misses
        ok = (
            cb * mc == cc * mb and (mb > 0 or cb == 0) and (mc > 0 or cc == 0)
        )  # a copy with no load behind it is never explained
        res["copies_explained"] = ok
        res["misses"] = {"base": mb, "cand": mc}
    if not ok:
        res["equal"] = False
    return res


def describe(d: dict, label: str) -> str:
    if d.get("copies_explained") is False or (
        d.get("ignored") and d.get("copies_explained") is None
    ):
        if d.get("copies_allowed"):
            return f"{label}: g1_copy count {d['ignored']['cand']} is outside what two processes of the base tree did {d['copies_allowed']}: a copy was added or removed"
        return f"{label}: slot-fill copies NOT explained by arena loads (copies {d.get('ignored')}, loads {d.get('misses')}): a copy was added or removed"
    if d["equal"]:
        ign = d.get("ignored")
        extra = (
            f" (streamed prefill: slot-fill copies dropped, base {ign['base']} cand {ign['cand']}, arena loads {d.get('misses')})"
            if ign
            else ""
        )
        return f"{label}: identical, {d['count_base']} dispatches{extra}"
    parts = [
        f"{label}: DIFFERENT, {d['count_base']} base vs {d['count_cand']} cand dispatches, first difference at #{d['first_index']}"
    ]
    parts.append(f"  base: {d.get('first_base')}")
    parts.append(f"  cand: {d.get('first_cand')}")
    if d["only_base"]:
        parts.append(f"  only in base: {d['only_base']}")
    if d["only_cand"]:
        parts.append(f"  only in cand: {d['only_cand']}")
    return "\n".join(parts)


# ---------------------------------------------------------------- host overhead


def median_diff_ci(
    base: list[float],
    cand: list[float],
    resamples: int = 2000,
    seed: int = 0,
    conf: float = 0.95,
) -> dict:
    """Paired differences ``cand - base`` (same length, paired by index): median and a bootstrap CI of the median, in the inputs' unit."""
    if len(base) != len(cand) or not base:
        raise ValueError("paired samples must be non-empty and equally long")
    diffs = [c - b for b, c in zip(base, cand, strict=True)]
    rng = random.Random(seed)
    meds = sorted(
        statistics.median(rng.choices(diffs, k=len(diffs))) for _ in range(resamples)
    )
    lo = meds[int((1 - conf) / 2 * resamples)]
    hi = meds[min(resamples - 1, int((1 + conf) / 2 * resamples))]
    return {"n": len(diffs), "median": statistics.median(diffs), "lo": lo, "hi": hi}


def threshold_from_noise(aa_ci: dict, floor_us: float = 20.0, k: float = 2.0) -> float:
    """The smallest host-time difference worth a speed pair: k times the half-width of the base-vs-base CI, never below ``floor_us``.

    The base-vs-base run has no real difference, so the width of its CI is exactly this measurement's noise."""
    half = max(abs(aa_ci["hi"] - aa_ci["median"]), abs(aa_ci["median"] - aa_ci["lo"]))
    return cast("float", max(floor_us, k * half + abs(aa_ci["median"])))


def host_verdict(
    ci: dict, threshold_us: float, floor_us: float = 20.0, spread: dict | None = None
) -> str:
    """'slower'/'faster' when the whole CI sits beyond the small ``floor_us`` on one side of zero (a CI that excludes zero by more than the
    floor is a host-time change however loose the noise threshold is), unless ``spread`` (the CI of one tree against its own second
    process) reaches as far: then the difference is what two processes of one tree differ by and the verdict is 'unclear'. 'same' when the
    whole CI sits inside +-threshold, else 'unclear'."""
    reach = max(abs(spread["lo"]), abs(spread["hi"])) if spread else 0.0
    if ci["lo"] > floor_us:
        return "unclear" if ci["lo"] <= reach else "slower"
    if ci["hi"] < -floor_us:
        return "unclear" if -ci["hi"] <= reach else "faster"
    if ci["lo"] >= -threshold_us and ci["hi"] <= threshold_us:
        return "same"
    return "unclear"


def count_diff(base: dict[str, int], cand: dict[str, int], top: int = 12) -> dict:
    """Python call counts per hot function: ``{equal, changed: {fn: (base, cand)}, one_shot}``. The counts are exact, except a
    function called at most once in the whole window by both arms: that is a lazy or time-expired cache refresh (the settings
    ``user_config_path`` / ``_config_path`` pair) landing in one arm's window and not the other's; it is listed in ``one_shot``
    and never decides. A real per-round change is called once per counted round, far above this."""
    keys = set(base) | set(cand)
    ch: dict[Any, Any] = {}
    one_shot: dict[Any, Any] = {}
    for k in keys:
        b, c = base.get(k, 0), cand.get(k, 0)
        if b == c:
            continue
        (one_shot if max(b, c) <= ONE_SHOT_MAX else ch)[k] = (b, c)
    top_items = dict(sorted(ch.items(), key=lambda kv: -abs(kv[1][1] - kv[1][0]))[:top])
    return {
        "equal": not ch,
        "changed": top_items,
        "n_changed": len(ch),
        "one_shot": one_shot,
    }


ONE_SHOT_MAX = 1


def needs_speed_pairs(
    trace_equal: bool, counts_equal: bool, host_verdict_: str
) -> tuple[bool, str]:
    """Gate (3): speed pairs run only when the dispatch trace differs, or the host time clearly differs (or cannot be called)."""
    if not trace_equal:
        return True, "dispatch trace differs"
    if host_verdict_ in ("slower", "faster"):
        return True, f"host time per round is {host_verdict_}"
    if host_verdict_ == "unclear":
        return True, "host time per round unclear (CI crosses the threshold)"
    if not counts_equal:
        return (
            False,
            "Python call counts differ but host time is within noise (reported, no speed pair)",
        )
    return False, "dispatch trace identical and host time within noise"
