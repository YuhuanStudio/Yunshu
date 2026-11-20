"""The speculative-verify patches of shared mlx_vlm helpers (ops.linear, speculative_verifier) are reachable only
from a speculative forward, and only these architectures declare a speculative drafter. Isolation rows A8, A10, A11
rest on it: a new spec family must be added here on purpose, with its own dispatch."""

from yunshu_engine.arch import registry
from yunshu_engine.arch.interfaces import Feature

SPEC_FAMILIES_WITH_PATCHED_VERIFY = {"qwen35", "qwen4"}


def test_only_the_patched_families_declare_a_speculative_drafter():
    declared = set()
    for entry in registry.ENTRIES:
        m = registry.load(entry.name).MANIFEST
        if m[Feature.SPEC_MTP].supported or m[Feature.SPEC_DFLASH].supported:
            declared.add(entry.name)
    assert declared <= SPEC_FAMILIES_WITH_PATCHED_VERIFY, declared
