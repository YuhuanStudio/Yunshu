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


def test_every_gated_site_says_how_it_composes_with_a_second_model():
    """MS-059: per-instance, stateless shim, or process-global with the reason it cannot be per-model yet."""
    assert set(reg.COMPOSITION) == set(reg.GATED), sorted(
        set(reg.COMPOSITION) ^ set(reg.GATED)
    )
    for site, (kind, why) in reg.COMPOSITION.items():
        assert kind in (reg.INSTANCE, reg.STATELESS, reg.GLOBAL), site
        assert why.strip(), site
    global_sites = [s for s, (k, _) in reg.COMPOSITION.items() if k == reg.GLOBAL]
    assert len(global_sites) == reg.GLOBAL_BUDGET, (
        "a converted site leaves GLOBAL: lower GLOBAL_BUDGET in the same commit"
    )
