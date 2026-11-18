"""Speculative-decode proxy: mean accepted length per round, from a response's ``x_yunshu.spec`` block.

Field names read (python/yunshu_gateway/x_yunshu.py, the ``spec`` dict):
- ``drafted``: draft tokens proposed by the drafter (None when the row did not draft).
- ``accepted``: draft tokens the target accepted (None when the row did not draft).
- ``rounds``: verify rounds this request took part in (absent when zero).
- ``acceptance_rate``: accepted / drafted, rounded to 3 places (not used here).
- ``per_depth``, ``position_basis``, ``mode``, ``copy``: not used here.

Engine definition (round_driver/driver.py ``_observe``; dflash.py ``used - 1``): ``accepted`` excludes the
bonus token that every verify round commits after the accepted prefix. So the tokens the target commits per
round are ``accepted / rounds + 1``, and ``mean_accepted_length`` returns that value (bonus counted).
"""

from __future__ import annotations

import math


def mean_accepted_length(stats: dict | None) -> float | None:
    """Tokens committed per verify round, bonus token included: ``accepted / rounds + 1``.

    ``stats`` is the ``x_yunshu.spec`` dict of one response. Returns None when the row did not draft
    (``drafted`` missing or zero, or ``accepted`` missing) or when ``rounds`` is missing or zero.
    """
    if not stats:
        return None
    drafted = stats.get("drafted")
    accepted = stats.get("accepted")
    rounds = stats.get("rounds")
    if not drafted or accepted is None or not rounds:
        return None
    return float(accepted) / float(rounds) + 1.0


def judge(
    rows: dict[str, float | None],
    reference: dict[str, float],
    *,
    tol_rel: float = 0.02,
) -> list[str]:
    """Return one reason per failing prompt; an empty list means every row passes.

    ``rows`` maps prompt name to mean accepted length (None when the drafter did not engage).
    A row fails when its prompt is missing from ``reference``, when its value is None, or when it is
    below ``reference[name] * (1 - tol_rel)``.
    """
    reasons: list[str] = []
    for name, value in rows.items():
        if name not in reference:
            reasons.append(f"{name}: prompt missing from reference")
            continue
        if value is None or (isinstance(value, float) and math.isnan(value)):
            reasons.append(f"{name}: drafter did not engage (no mean accepted length)")
            continue
        floor = reference[name] * (1.0 - tol_rel)
        if value < floor:
            reasons.append(
                f"{name}: mean accepted length {value:.4f} below reference "
                f"{reference[name]:.4f} minus {tol_rel:.0%} (floor {floor:.4f})"
            )
    return reasons
