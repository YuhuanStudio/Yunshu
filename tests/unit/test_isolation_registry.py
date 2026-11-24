"""Every class-level patch of a shared object is registered with its isolation status; the open set only shrinks."""

import isolation_registry as reg
import isolation_scan as scan


def _scanned() -> set[str]:
    return {k.rsplit("::", 1)[0] for k in scan.scan()}


def test_every_patch_site_is_registered_with_a_rule():
    unknown = _scanned() - set(reg.OPEN) - set(reg.GATED)
    assert not unknown, (
        f"new class-level patch of a shared object: register it in tests/support/isolation_registry.py (GATED with its "
        f"dispatch rule, falling through to the previously installed implementation) and in ISOLATION.md: {sorted(unknown)}"
    )


def test_registry_has_no_stale_entries_and_no_overlap():
    stale = (set(reg.OPEN) | set(reg.GATED)) - _scanned()
    assert not stale, f"registered sites that no longer exist: {sorted(stale)}"
    assert not set(reg.OPEN) & set(reg.GATED)
    assert all(rule.strip() for rule in reg.GATED.values())


def test_open_budget_only_goes_down():
    assert len(reg.OPEN) == reg.OPEN_BUDGET, (
        "lower OPEN_BUDGET in the same commit that closes a site"
    )
