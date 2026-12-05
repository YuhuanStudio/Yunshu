"""Which registered settings have an engaged-evidence cell (MS-143).

A setting is covered when a cell spec (``env``, ``covers``, a request body) or an A/B stage names it. Every other setting is
listed with a reason in ``settings_evidence_allow.toml``; ``unaccounted()`` is what a test fails on."""

from __future__ import annotations

import re
import tomllib

from . import PACKAGE_DIR
from .sources.settings import _registry

ALLOW = PACKAGE_DIR / "settings_evidence_allow.toml"
_NAME = re.compile(r"\bYUNSHU_[A-Z0-9_]+\b")


def evidence_files():
    return [
        *sorted((PACKAGE_DIR / "specs").glob("*.toml")),
        *sorted(PACKAGE_DIR.glob("ab*.py")),
        PACKAGE_DIR / "optmatrix.py",
    ]


def covered() -> set[str]:
    names: set[str] = set()
    for f in evidence_files():
        names |= set(_NAME.findall(f.read_text(encoding="utf-8")))
    return names & set(_registry())


def load_allow() -> tuple[dict[str, str], dict[str, str]]:
    doc = tomllib.loads(ALLOW.read_text(encoding="utf-8"))
    return (
        {e["name"]: e["reason"] for e in doc.get("allow", [])},
        {e["category"]: e["reason"] for e in doc.get("allow_category", [])},
    )


def unaccounted() -> dict[str, list[str]]:
    """``missing``: settings with neither a cell nor an allow row; ``stale``: allow rows whose setting now has a cell or does not
    exist; ``empty_reason``: rows without a reason."""
    reg, cov = _registry(), covered()
    by_name, by_cat = load_allow()
    missing = sorted(
        n
        for n, s in reg.items()
        if n not in cov and n not in by_name and s.category not in by_cat
    )
    stale = sorted(
        [n for n in by_name if n not in reg or n in cov]
        + [
            f"category:{c}"
            for c in by_cat
            if not any(s.category == c for s in reg.values())
        ]
    )
    empty = sorted(
        [n for n, r in by_name.items() if not r.strip()]
        + [c for c, r in by_cat.items() if not r.strip()]
    )
    return {"missing": missing, "stale": stale, "empty_reason": empty}
