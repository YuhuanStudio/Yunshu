"""Family-branch guard for ``yunshu_engine/round_driver``.

``test_family_branch_guard.py`` exempts the whole round driver (it has its own adapter registry and family
forwards). This test guards it separately: every ``*.py`` under ``round_driver/`` is scanned with the same detector
and its total family-reference count is compared with ``ALLOW``. The allowlist may only shrink: a file above its
count fails, and a file below its count fails until the entry is lowered, so the list always matches the code.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.test_family_branch_guard import _known_stems, _scan

PY = Path(__file__).resolve().parents[2] / "python"
ROUND_DRIVER = PY / "yunshu_engine" / "round_driver"

LAYER_REASON = (
    "adapter registry: the layer classes name their families by design (MODV2 registry decision)"
)
MOVE_REASON = "family reference moves behind LoadHooks / Traits (REF-GUARD-RD)"

# "yunshu_engine/round_driver/<file>.py" -> (total references, reason). Files with zero references are not listed.
ALLOW: dict[str, tuple[int, str]] = {
    "yunshu_engine/round_driver/batch.py": (1, MOVE_REASON),
    "yunshu_engine/round_driver/draftlm.py": (5, MOVE_REASON),
    "yunshu_engine/round_driver/driver.py": (6, MOVE_REASON),
    "yunshu_engine/round_driver/dspark.py": (4, MOVE_REASON),
    "yunshu_engine/round_driver/layer.py": (22, LAYER_REASON),
    "yunshu_engine/round_driver/verify.py": (8, MOVE_REASON),
}


def _actual() -> dict[str, int]:
    stems = _known_stems()
    actual: dict[str, int] = {}
    for p in sorted(ROUND_DRIVER.rglob("*.py")):
        rel = p.relative_to(PY).as_posix()
        n = sum(_scan(p, stems).values())
        if n:
            actual[rel] = n
    return actual


def test_round_driver_family_references_only_shrink() -> None:
    pytest.importorskip("mlx_vlm")
    actual = _actual()
    allowed = {k: v[0] for k, v in ALLOW.items()}
    new = {k: n for k, n in actual.items() if n > allowed.get(k, 0)}
    stale = {k: n for k, n in allowed.items() if actual.get(k, 0) < n}
    assert not new, (
        "new family reference: ask the registry (declare it in yunshu_engine/arch, or allowlist with a reason): "
        f"{new}"
    )
    assert not stale, f"lower the entry (allowlist no longer matches the code): {stale}"


def test_every_allow_entry_has_a_reason() -> None:
    assert all(r.strip() for _, r in ALLOW.values())
