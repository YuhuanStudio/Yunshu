"""Shared helpers of test_patchset_installs.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import sys
import weakref

import pytest

from yunshu_engine.kernels.patching import _MISSING, _STASH, PatchSet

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
        recs = []
        for o, n, old in ps._saved:
            target = o() if isinstance(o, weakref.ref) else o
            if target is not None:
                saved_old = (
                    target.__dict__.get(_STASH, {}).get(old, _MISSING)
                    if isinstance(o, weakref.ref)
                    else old
                )
                recs.append((o, n, old, getattr(target, n, _MISSING), saved_old))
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
        for o, n, old, cur, saved_old in recs:
            target = o() if isinstance(o, weakref.ref) else o
            if target is None:
                continue
            if isinstance(o, weakref.ref):
                target.__dict__[_STASH][old] = saved_old
            if cur is not _MISSING:
                setattr(target, n, cur)  # noqa: B010
            ps._saved.append((o, n, old))
        m.__dict__.update(flags)
        for k, v in dicts.items():
            m.__dict__[k].clear()
            m.__dict__[k].update(v)
