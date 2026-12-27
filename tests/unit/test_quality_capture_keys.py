"""Suite dependencies invalidate only the captures that execute them."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from kldcap import qask, qbusy, qhand, qidentity, qlong  # noqa: E402

from tests.support.quality_identity_support import edit as _edit  # noqa: E402
from tests.support.quality_identity_support import sources as copy_sources
from yunshu_verify import quality, quality_short, quality_teacher  # noqa: E402


@pytest.fixture
def sources(tmp_path, monkeypatch):
    return copy_sources(tmp_path, monkeypatch)


def _keys():
    return {
        "short": qask.sha(),
        "busy": qbusy.sha(),
        "hand": qhand.sha(),
        "texts": qlong.sha(),
    }


def test_a_changed_recording_function_invalidates_its_arm_suites(sources):
    before = _keys()
    _edit(sources, "qhooks", "Recorder.write")
    assert all(_keys()[s] != before[s] for s in before)


def test_a_changed_request_driver_invalidates_its_arm_suites(sources):
    before = _keys()
    _edit(sources, "qrun", "run_group")
    assert all(_keys()[s] != before[s] for s in before)


def test_main_plan_edit_does_not_repeat_other_suites(sources, monkeypatch):
    ctx = quality.Ctx(Path("/model"), "ident", "corpus", None, 1.0)
    ctx.suite_identity = True
    arm = quality.ArmSpec("base", SimpleNamespace(key="source", python=None))
    monkeypatch.setattr(quality.refcache, "runtime_id", lambda _: "runtime")
    monkeypatch.setattr(quality.hermetic, "server_env", lambda _: {})
    main = arm.dir(ctx)
    sides = [quality_short.beside(main), qhand.beside(main), qlong.beside(main)]
    before = _keys()
    _edit(sources, "qplan", "build")
    assert arm.dir(ctx) != main
    assert _keys() == before
    assert [
        quality_short.beside(arm.dir(ctx)),
        qhand.beside(arm.dir(ctx)),
        qlong.beside(arm.dir(ctx)),
    ] == sides


def test_short_plan_and_busy_server_are_independent_of_hand_and_texts(sources):
    before = _keys()
    _edit(sources, "qbusy", "build")
    after = _keys()
    assert after["busy"] != before["busy"]
    assert all(after[s] == before[s] for s in ("short", "hand", "texts"))
    _edit(sources, "qask", "build")
    after = _keys()
    assert after["short"] != before["short"]
    assert all(after[s] == before[s] for s in ("hand", "texts"))


def test_engine_hooks_do_not_invalidate_exact_teachers(sources, monkeypatch):
    ctx = quality.Ctx(Path("/model"), "ident", "corpus", None, 1.0)
    monkeypatch.setattr(quality.refcache, "runtime_id", lambda _: "runtime")
    before = {s: quality_teacher.root(ctx, s) for s in ("main", "short", "texts")}
    _edit(sources, "qhooks", "topk_rows")
    assert {s: quality_teacher.root(ctx, s) for s in before} == before


def test_baseline_preserves_keys_for_all_stored_arms_read_only(capsys):
    # The directory contains records owned by other workers. No writes, imports
    # of engine hooks, model loads, or recaptures are permitted in this audit.
    root = quality.ROOT
    arms = (
        sorted(
            p
            for p in root.iterdir()
            if re.fullmatch(r"[0-9a-f]{20}(?:\.(?:again|ran))?", p.name)
        )
        if root.is_dir()
        else []
    )
    if not arms:
        arms = [Path("/synthetic/0123456789abcdef0123")]
    legacy = {
        "short": "8454c05ba626",
        "busy": "96d7c2e1e4f2",
        "hand": "d84e5110be05",
        "texts": "e149408d603c",
    }
    stamps = {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for a in arms
        for p in a.glob("*/_done*.json")
    }
    records = 0
    for p in stamps:
        json.loads(p.read_text())
        records += 1
    for arm in arms:
        stem = arm.name.removesuffix(".ran")
        short = quality_short.beside(arm)
        assert short.name == f"{stem}.short-{legacy['short']}"
        assert qbusy.beside(short).name == f"{stem}.busy-{legacy['busy']}"
        assert qhand.beside(arm).name == f"{stem}.hand-{legacy['hand']}"
        assert qlong.beside(arm).name == f"{stem}.texts-{legacy['texts']}"
    assert all(
        (p.stat().st_size, p.stat().st_mtime_ns) == value for p, value in stamps.items()
    )
    print(
        f"read-only audit: {len(arms)} arm directories, {records} done records, all keys unchanged"
    )


def test_only_users_of_each_corpus_repeat(sources):
    before = _keys()
    main = qidentity.sha("main")
    file = sources.parent / "data" / "quality_short.jsonl"
    file.write_bytes(file.read_bytes() + b"\n")
    after = _keys()
    assert all(after[s] != before[s] for s in ("short", "busy"))
    assert all(after[s] == before[s] for s in ("hand", "texts"))
    assert qidentity.sha("main") == main


def test_a_shared_tokenizer_change_updates_all_suites_and_teachers(sources):
    before = _keys()
    teachers = {s: qidentity.sha(s, teacher=True) for s in ("main", "short", "texts")}
    _edit(sources, "qplan", "canonical")
    assert all(_keys()[s] != before[s] for s in before)
    assert all(qidentity.sha(s, teacher=True) != teachers[s] for s in teachers)


def test_long_teacher_driver_is_part_of_only_its_teacher_key(sources):
    before = {s: qidentity.sha(s, teacher=True) for s in ("main", "short", "texts")}
    arms = _keys()
    _edit(sources, "teacher_long", "main")
    assert qidentity.sha("texts", teacher=True) != before["texts"]
    assert all(qidentity.sha(s, teacher=True) == before[s] for s in ("main", "short"))
    assert _keys() == arms


def test_version_two_main_arm_identity_stays_the_same(monkeypatch):
    import hashlib

    from kldcap import qidentity

    legacy = qidentity.baseline()["legacy"]
    monkeypatch.setattr(quality.refcache, "runtime_id", lambda _: "runtime")
    monkeypatch.setattr(quality.hermetic, "server_env", lambda _: {})
    for level in ("change", "release"):
        ctx = quality.Ctx(
            Path("/model"),
            "ident",
            legacy["corpus"],
            None,
            1.0,
            plan_sha=legacy[f"main_{level}"],
            level=level,
            suite_identity=True,
        )
        arm = quality.ArmSpec("base", SimpleNamespace(key="stored-arm", python=None))
        blob = json.dumps(
            [
                "2",
                "stored-arm",
                "ident",
                "runtime",
                "base",
                [],
                [],
                ctx.corpus_sha,
                ctx.plan_sha,
            ]
        )
        assert arm.key(ctx) == hashlib.sha256(blob.encode()).hexdigest()[:20]
