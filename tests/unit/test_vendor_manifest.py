"""vendor.json stays consistent: every tracked local file exists and is well formed."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((ROOT / "vendor.json").read_text())


def test_entries_are_well_formed():
    for kind in ("vendored", "derived", "inspired", "patches"):
        for e in MANIFEST[kind]:
            assert e["kind"] == kind
            assert (ROOT / e["path"]).is_file(), e["path"]
            assert e["repo"] and e["license"] and e["clone"]
            if kind == "patches":
                assert e["module"] and e["symbol"] and e["signature"]
                assert len(e["source_sha256"]) == 64
            else:
                assert e["commit"]
            if kind in ("derived", "inspired"):
                assert e["upstream_paths"]


def test_tracked_files_credit_upstream():
    for kind in ("derived", "inspired", "patches"):
        for e in MANIFEST[kind]:
            head = (ROOT / e["path"]).read_text()[:3000]
            assert "# Upstream (" in head or "# Patches upstream" in head, e["path"]


def test_reviews_keep_a_reason_and_copied_commit():
    for kind in ("vendored", "derived", "inspired"):
        for entry in MANIFEST[kind]:
            if "reviewed_commit" in entry:
                assert len(entry["reviewed_commit"]) == 40
                assert entry["commit"]
                assert len(entry["review_reason"]) > 30


def test_duplicate_patched_symbols_have_the_same_source_fingerprint():
    seen = {}
    for entry in MANIFEST["patches"]:
        key = (entry["module"], entry["symbol"])
        digest = entry["source_sha256"]
        assert seen.setdefault(key, digest) == digest, key


def test_retired_stock_loop_installers_are_not_listed_as_live_patches():
    retired = {
        "python/yunshu_engine/" + name + ".py"
        for name in (
            "mtp_lane",
            "dflash_tree",
            "dflash_copy",
            "constrained_spec",
        )
    }
    stale = [e for e in MANIFEST["patches"] if e["path"] in retired]
    assert not stale, [(e["path"], e["symbol"]) for e in stale]


def test_modules_reading_upstream_source_are_pinned():
    """A module that reads upstream source at runtime (inspect.getsource) breaks silently when that source changes, so
    vendor.json must pin the symbols it reads (kind=patches)."""
    pinned = {e["path"] for e in MANIFEST["patches"]}
    reading = {
        str(p.relative_to(ROOT))
        for p in (ROOT / "python").rglob("*.py")
        if "inspect.getsource(" in p.read_text() and p.name != "real_differences.py"
    }
    assert not (reading - pinned)
