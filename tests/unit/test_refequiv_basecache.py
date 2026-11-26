"""A stored base arm stands for the base and control workers; it can only confirm (a non-PASS re-runs live)."""

from __future__ import annotations

from tests.support.refequiv_runner_support import FakeWorker
from yunshu_verify.refequiv import basecache, runner
from yunshu_verify.refequiv.basecache import BaseCache


def _measure(tmp_path, cache, cand_kw=None):
    made = []

    def spawn(tree, model, mode, ctx, log):
        kw = (cand_kw or {}) if tree == "cand" else {}
        w = FakeWorker(tree, model, mode, ctx, log, seed=len(made) + 7, **kw)
        made.append(tree)
        return w

    r = runner.measure(
        "base",
        "cand",
        "m",
        "mtp",
        reps=12,
        outdir=tmp_path,
        spawn=spawn,
        base_cache=cache,
    )
    return r, made


def test_second_candidate_reuses_the_base_and_loads_only_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(basecache, "key", lambda *a, **k: "k1")
    cache = BaseCache(tmp_path / "c")
    live, made = _measure(tmp_path, cache)
    assert live["status"] == "PASS" and made == [
        "base",
        "cand",
        "base",
    ]  # base, candidate, control
    hit, made2 = _measure(tmp_path, cache)
    assert made2 == ["cand"] and hit["status"] == "PASS" and hit["base_cache"] == "hit"


def test_a_cached_base_never_turns_a_difference_into_a_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(basecache, "key", lambda *a, **k: "k2")
    cache = BaseCache(tmp_path / "c")
    _measure(tmp_path, cache)
    r, made = _measure(
        tmp_path, cache, cand_kw={"extra": ["qmm"]}
    )  # one more dispatch in the candidate
    assert r["status"] == "FAIL"
    assert made == [
        "cand",
        "base",
        "cand",
        "base",
    ]  # the cached attempt, then the whole live measurement
    assert r["base_cache"].startswith("fallback")


def test_no_key_no_cache_and_a_stale_entry_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(basecache, "key", lambda *a, **k: None)
    cache = BaseCache(tmp_path / "c")
    _, made = _measure(tmp_path, cache)
    _, made2 = _measure(tmp_path, cache)
    assert made == made2 == ["base", "cand", "base"]
    monkeypatch.setattr(basecache, "key", lambda *a, **k: "k3")
    now = [1000.0]
    c2 = BaseCache(tmp_path / "c2", ttl_s=10, now=lambda: now[0])
    _measure(tmp_path, c2)
    now[0] += 11
    assert c2.load("k3") is None


def test_key_changes_with_the_serving_tree_and_is_none_for_a_dirty_tree(tmp_path):
    import subprocess

    def sh(*a):
        subprocess.run(
            ["git", "-C", str(tmp_path), *a], check=True, capture_output=True
        )

    sh("init", "-q")
    sh("config", "user.email", "t@t")
    sh("config", "user.name", "t")
    (tmp_path / "python/yunshu_engine").mkdir(parents=True)
    (tmp_path / "python/yunshu_kv").mkdir(parents=True)
    (tmp_path / "python/yunshu_engine/a.py").write_text("x = 1\n")
    (tmp_path / "python/yunshu_kv/b.py").write_text("y = 1\n")
    (tmp_path / "uv.lock").write_text("l")
    (tmp_path / "pyproject.toml").write_text("p")
    sh("add", "-A")
    sh("commit", "-qm", "one")
    a = basecache.tree_serving_id(str(tmp_path))
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/x.md").write_text("doc")
    sh("add", "-A")
    sh("commit", "-qm", "docs only")
    assert (
        basecache.tree_serving_id(str(tmp_path)) == a
    )  # a docs-only change keeps the base
    (tmp_path / "python/yunshu_engine/a.py").write_text("x = 2\n")
    assert (
        basecache.tree_serving_id(str(tmp_path)) is None
    )  # tracked file modified: not a clean checkout
    sh("commit", "-qam", "engine")
    assert basecache.tree_serving_id(str(tmp_path)) != a


def test_a_cached_attempt_that_differs_is_judged_again_with_its_control_process(
    tmp_path, monkeypatch
):
    """A hit confirms or re-runs: the re-run carries the control process of the base tree, so a trace difference that the base tree
    shows against its own second process is INCONCLUSIVE (not a FAIL the candidate cannot be blamed for), and a nondeterministic base is
    never stored as the cached base."""
    monkeypatch.setattr(basecache, "key", lambda *a, **k: "k4")
    cache = BaseCache(tmp_path / "c")
    _measure(tmp_path, cache)  # a good base is stored
    made = []

    def spawn(tree, model, mode, ctx, log):
        # the candidate differs by one dispatch, and so does the second base process (the control): the base tree is not deterministic
        extra = ["qmm"] if (tree == "cand" or made.count("base") >= 1) else None
        w = FakeWorker(tree, model, mode, ctx, log, seed=len(made) + 3, extra=extra)
        made.append(tree)
        return w

    r = runner.measure(
        "base",
        "cand",
        "m",
        "mtp",
        reps=12,
        outdir=tmp_path,
        spawn=spawn,
        base_cache=cache,
    )
    assert made == [
        "cand",
        "base",
        "cand",
        "base",
    ]  # the cached attempt, then base / cand / control live
    assert r["base_cache"].startswith("fallback")
    assert r["control_trace"]["equal"] is False
    assert (
        r["status"] == "INCONCLUSIVE" and "not attributable" in r["inconclusive_reason"]
    )
