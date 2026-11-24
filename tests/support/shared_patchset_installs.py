"""Shared helpers of test_patchset_installs.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import sys

import pytest

from yunshu_engine.kernels.patching import _MISSING, PatchSet

_FLAGS = ("_PATCHED", "_QL_PATCHED", "_original")

_DICTS = ("_STATE", "ORIGINAL")


@pytest.fixture(autouse=True)
def _keep_process_patches():
    """These tests uninstall load-time patches; put every module's patches and flags back for the next test."""
    mods = [
        m
        for m in list(sys.modules.values())
        if isinstance(getattr(m, "_PATCHES", None), PatchSet)
    ]
    snap = []
    for m in mods:
        ps = m._PATCHES
        recs = [(o, n, old, getattr(o, n, _MISSING)) for o, n, old in ps._saved]
        flags = {k: m.__dict__[k] for k in _FLAGS if k in m.__dict__}
        dicts = {
            k: dict(m.__dict__[k])
            for k in _DICTS
            if isinstance(m.__dict__.get(k), dict)
        }
        snap.append((m, ps, recs, flags, dicts))
    yield
    for m, ps, recs, flags, dicts in snap:
        ps.restore()
        for o, n, old, cur in recs:
            if cur is not _MISSING:
                setattr(o, n, cur)  # noqa: B010
            ps._saved.append((o, n, old))
        m.__dict__.update(flags)
        for k, v in dicts.items():
            m.__dict__[k].clear()
            m.__dict__[k].update(v)
