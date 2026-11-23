"""scripts/vendor/vendor_sync.py and the status/tests tracking in check_upstream.py (CPU only, fake upstream repo)."""

import importlib.util
import io
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / f"scripts/vendor/{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vs = _load("vendor_sync")
cu = vs.cu

BASE = "from omlx.patches.other import helper\n\nA = 1\nB = 2\nC = 3\nD = 4\nE = 5\nF = 6\nG = 7\nH = 8\n"


def _git(repo, *a):
    return subprocess.run(
        ["git", "-C", str(repo), *a], check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(repo, text, msg):
    f = repo / "omlx/patches/mod.py"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", msg)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fake upstream (``scan/up``) with two commits after the pin, and a checkout using it."""
    scan = tmp_path / "scan"
    up = scan / "up"
    up.mkdir(parents=True)
    _git(up, "init", "-q", "-b", "main")
    _git(up, "config", "user.email", "t@t")
    _git(up, "config", "user.name", "t")
    pin = _commit(up, BASE, "base")
    monkeypatch.setenv("YUNSHU_UPSTREAM_SCAN", str(scan))

    root = tmp_path / "co"
    (root / "python/pkg").mkdir(parents=True)
    (root / "tests/unit").mkdir(parents=True)
    (root / "tests/unit/test_mod.py").write_text("")
    # local copy: rewritten import + one local change at the bottom (H = 8 -> H = 80)
    local = BASE.replace("omlx.patches.other", "pkg.other").replace("H = 8", "H = 80")
    (root / "python/pkg/mod.py").write_text(local)
    entry = {
        "path": "python/pkg/mod.py",
        "repo": "https://example.com/up",
        "clone": "reference/up",
        "upstream_path": "omlx/patches/mod.py",
        "commit": pin,
        "license": "MIT",
        "kind": "vendored",
        "status": "active",
        "tests": ["tests/unit/test_mod.py"],
    }
    manifest = {
        "vendored": [entry],
        "derived": [],
        "import_rewrites": [["omlx\\.patches\\.other", "pkg.other"]],
    }
    (root / "vendor.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"root": root, "up": up, "pin": pin, "entry": entry}


def _sync(world, *argv):
    out = io.StringIO()
    rc = vs.run([*argv, "--no-fetch"], root=world["root"], out=out)
    return rc, out.getvalue()


def _manifest(world):
    return json.loads((world["root"] / "vendor.json").read_text())


def test_dry_run_shows_log_diff_and_changes_nothing(world):
    new = _commit(world["up"], BASE.replace("A = 1", "A = 10"), "bump A")
    before = (world["root"] / "python/pkg/mod.py").read_text()
    rc, out = _sync(world, "pkg/mod", "--dry-run")
    assert rc == 0
    assert "bump A" in out and "+A = 10" in out
    assert "0 conflict(s)" in out
    assert "tests/unit/test_mod.py" in out
    assert (world["root"] / "python/pkg/mod.py").read_text() == before
    assert _manifest(world)["vendored"][0]["commit"] == world["pin"]
    assert new != world["pin"]


def test_apply_keeps_local_change_and_updates_pin(world):
    new = _commit(world["up"], BASE.replace("A = 1", "A = 10"), "bump A")
    rc, out = _sync(world, "mod")
    assert rc == 0, out
    text = (world["root"] / "python/pkg/mod.py").read_text()
    assert (
        "A = 10" in text and "H = 80" in text and "from pkg.other import helper" in text
    )
    assert _manifest(world)["vendored"][0]["commit"] == new
    assert "pytest tests/unit/test_mod.py" in out


def test_apply_conflict_writes_rej_and_stops(world):
    _commit(world["up"], BASE.replace("H = 8", "H = 88"), "bump H")
    local = world["root"] / "python/pkg/mod.py"
    before = local.read_text()
    rc, out = _sync(world, "pkg/mod")
    assert rc == 1 and "CONFLICT" in out
    rej = world["root"] / "python/pkg/mod.py.rej"
    assert "<<<<<<<" in rej.read_text()
    assert local.read_text() == before
    assert _manifest(world)["vendored"][0]["commit"] == world["pin"]


def test_patch_file_is_applied_with_git_apply_3way(world):
    # the local change as a patch against the rewritten pin; upstream moves A, the patch still applies
    base_rewritten = BASE.replace("omlx.patches.other", "pkg.other")
    patch_dir = world["root"] / "vendor/patches"
    patch_dir.mkdir(parents=True)
    (world["root"] / "p_old").write_text(base_rewritten)
    (world["root"] / "p_new").write_text(base_rewritten.replace("H = 8", "H = 80"))
    diff = subprocess.run(
        ["git", "diff", "--no-index", "p_old", "p_new"],
        cwd=world["root"],
        capture_output=True,
        text=True,
    ).stdout
    diff = diff.replace("a/p_old", "a/python/pkg/mod.py").replace(
        "b/p_new", "b/python/pkg/mod.py"
    )
    (patch_dir / "pkg__mod.diff").write_text(diff)
    # start from the plain rewritten upstream locally, so the patch is the only local change
    (world["root"] / "python/pkg/mod.py").write_text(base_rewritten)
    new = _commit(world["up"], BASE.replace("A = 1", "A = 10"), "bump A")
    rc, out = _sync(world, "pkg/mod")
    assert rc == 0, out
    text = (world["root"] / "python/pkg/mod.py").read_text()
    assert "A = 10" in text and "H = 80" in text
    assert _manifest(world)["vendored"][0]["commit"] == new


@pytest.mark.parametrize("status", ["frozen", "rewritten"])
def test_non_active_entries_are_dry_run_only(world, status):
    manifest = _manifest(world)
    manifest["vendored"][0]["status"] = status
    (world["root"] / "vendor.json").write_text(json.dumps(manifest))
    _commit(world["up"], BASE.replace("A = 1", "A = 10"), "bump A")
    before = (world["root"] / "python/pkg/mod.py").read_text()
    rc, out = _sync(world, "pkg/mod")
    assert rc == 0 and "review only" in out and "nothing written" in out
    assert (world["root"] / "python/pkg/mod.py").read_text() == before
    assert _manifest(world)["vendored"][0]["commit"] == world["pin"]


def test_unknown_and_ambiguous_entries_are_errors(world):
    manifest = _manifest(world)
    other = dict(manifest["vendored"][0], path="python/other/mod.py")
    manifest["vendored"].append(other)
    (world["root"] / "vendor.json").write_text(json.dumps(manifest))
    assert _sync(world, "nope")[0] == 2
    assert _sync(world, "mod")[0] == 2  # both files are called mod.py
    assert _sync(world, "pkg/mod", "--dry-run")[0] == 0


def test_frozen_entries_are_skipped_by_check_upstream(capsys):
    entry = {
        "path": "x.py",
        "status": "frozen",
        "status_reason": "why",
        "clone": "reference/none",
    }
    assert cu.check_vendored([entry], set()) == 0
    assert cu.check_history([entry]) == 0
    assert "[frozen: why]" in capsys.readouterr().out


def test_missing_tests_self_check(tmp_path):
    (tmp_path / "t.py").write_text("")
    m = {
        "vendored": [
            {"path": "a.py", "status": "active", "tests": []},
            {"path": "b.py", "status": "rewritten"},
            {"path": "c.py", "status": "frozen"},
            {"path": "d.py", "status": "active", "tests": ["t.py"]},
            {"path": "e.py", "status": "active", "tests": ["gone.py"]},
            {"path": "f.py"},
        ],
        "derived": [
            {"path": "g.py", "status": "rewritten"},
            {"path": "h.py", "status": "active"},
        ],
    }
    bad = cu.tracking_problems(m, tmp_path)
    joined = "\n".join(bad)
    assert "a.py: active vendored entry has no tests" in joined
    assert "b.py: rewritten vendored entry has no tests" in joined
    assert "e.py: test gone.py does not exist" in joined
    assert "f.py: status must be one of" in joined
    assert "h.py: active derived entry has no tests" in joined
    assert not any(x.startswith(("c.py", "d.py", "g.py")) for x in bad)


def test_repo_manifest_passes_the_tracking_self_check():
    manifest = json.loads((ROOT / "vendor.json").read_text())
    assert cu.tracking_problems(manifest, ROOT) == []


def test_clone_dir_prefers_the_scan_dir(tmp_path, monkeypatch):
    scan = tmp_path / "scan"
    (scan / "omlx/.git").mkdir(parents=True)
    monkeypatch.setenv("YUNSHU_UPSTREAM_SCAN", str(scan))
    assert cu.clone_dir("reference/omlx") == scan / "omlx"
    monkeypatch.setenv("YUNSHU_UPSTREAM_SCAN", str(tmp_path / "empty"))
    assert cu.clone_dir("reference/omlx") != scan / "omlx"
