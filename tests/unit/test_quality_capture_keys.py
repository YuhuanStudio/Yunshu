"""Suite dependencies invalidate only the captures that execute them."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from kldcap import qask, qbusy, qhand, qidentity, qlong  # noqa: E402

from tests.support.quality_identity_support import edit as _edit  # noqa: E402
from tests.support.quality_identity_support import frozen_sources as copy_frozen_sources
from tests.support.quality_identity_support import sources as copy_sources
from yunshu_verify import quality, quality_short, quality_teacher  # noqa: E402


@pytest.fixture
def sources(tmp_path, monkeypatch):
    return copy_sources(tmp_path, monkeypatch)


@pytest.fixture
def frozen_sources(tmp_path, monkeypatch):
    return copy_frozen_sources(tmp_path, monkeypatch)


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


def test_the_busy_client_moves_busy_alone(sources):
    """SPEC-196: when the busy client leaves is part of the busy suite's identity and of nothing else's, so a change
    there repeats the busy captures and neither the other servers nor the teacher."""
    before = _keys()
    _edit(sources, "qleave", "give_up")
    after = _keys()
    assert after["busy"] != before["busy"]
    assert all(after[s] == before[s] for s in ("short", "hand", "texts"))


def test_engine_hooks_do_not_invalidate_exact_teachers(sources, monkeypatch):
    ctx = quality.Ctx(Path("/model"), "ident", "corpus", None, 1.0)
    monkeypatch.setattr(quality.refcache, "runtime_id", lambda _: "runtime")
    before = {s: quality_teacher.root(ctx, s) for s in ("main", "short", "texts")}
    _edit(sources, "qhooks", "install_prefill")
    assert {s: quality_teacher.root(ctx, s) for s in before} == before


def _all_capture_keys():
    return {
        (suite, teacher): qidentity.sha(suite, teacher=teacher)
        for suite in ("main", "short", "busy", "hand", "texts")
        for teacher in (False, True)
    }


@pytest.mark.parametrize(
    "module,symbol",
    [
        ("qask", "warm_check"),
        ("qask", "reject_check"),
        ("qbusy", "busy_check"),
        ("qhand", "entered"),
        ("qlong", "compare"),
        ("qrun", "note_cells"),
        ("qrun", "ask"),
        ("qhooks", "Recorder.note_switches"),
        ("capture", "ask"),
    ],
)
def test_judging_reporting_and_transport_edits_leave_capture_keys_alone(
    sources, module, symbol
):
    before = _all_capture_keys()
    _edit(sources, module, symbol)
    assert _all_capture_keys() == before


def test_shared_topk_capture_arithmetic_invalidates_teachers_too(sources):
    before = _all_capture_keys()
    _edit(sources, "qhooks", "topk_rows")
    assert all(_all_capture_keys()[k] != before[k] for k in before)


def test_engine_head_hook_does_not_invalidate_teachers(sources):
    before = _all_capture_keys()
    _edit(sources, "capture", "flashnext_head")
    after = _all_capture_keys()
    assert all(after[k] != before[k] for k in before if not k[1])
    assert all(after[k] == before[k] for k in before if k[1])


def test_exact_reference_recurrence_is_a_dependency_of_captures(sources):
    before = _all_capture_keys()
    _edit(sources, "exactgdn", "exact_recurrence")
    assert all(_all_capture_keys()[k] != before[k] for k in before)


def test_request_parameters_are_capture_inputs_even_when_transport_is_excluded(sources):
    before = _all_capture_keys()
    _edit(sources, "qrun", "request_body")
    after = _all_capture_keys()
    assert all(after[k] != before[k] for k in before if not k[1])
    assert all(after[k] == before[k] for k in before if k[1])


def test_request_body_preserves_the_capture_parameters():
    from kldcap import qrun

    body = dict(model="m", prompt="text", max_tokens=32, temperature=0)
    assert qrun.request_body("m", "text", 32) == body
    assert qrun.request_body("m", "text", 32, stream=True) == {**body, "stream": True}


def test_teacher_directories_ignore_pure_transport_but_include_their_recorder(
    sources, monkeypatch
):
    monkeypatch.setattr(quality.refcache, "runtime_id", lambda _: "runtime")
    ctx = quality.Ctx(Path("/model"), "ident", "corpus", None, 1.0)
    suites = ("main", "short", "texts")
    before = {s: quality_teacher.root(ctx, s) for s in suites}
    _edit(sources, "capture", "ask")
    assert {s: quality_teacher.root(ctx, s) for s in suites} == before
    _edit(sources, "qhooks", "topk_rows")
    assert all(quality_teacher.root(ctx, s) != before[s] for s in suites)


def test_unchanged_frozen_sources_keep_the_names_of_old_arms(frozen_sources, tmp_path):
    arms = [
        tmp_path / f"0123456789abcdef0123{suffix}" for suffix in ("", ".ran", ".again")
    ]
    legacy = {
        "short": "8454c05ba626",
        "busy": "96d7c2e1e4f2",
        "hand": "d84e5110be05",
        "texts": "82d79d12d6aa",
    }
    for arm in arms:
        record = arm / "L" / "_done.json"
        record.parent.mkdir(parents=True)
        record.write_text('{"complete": true}')
    stamps = {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for a in arms
        for p in a.glob("*/_done*.json")
    }
    for p in stamps:
        json.loads(p.read_text())
    for arm in arms:
        stem = arm.name.removesuffix(".ran")
        short = quality_short.beside(arm)
        assert short.name == f"{stem}.short-{legacy['short']}"
        assert qhand.beside(arm).name == f"{stem}.hand-{legacy['hand']}"
        assert qlong.beside(arm).name == f"{stem}.texts-{legacy['texts']}"
        # busy is not here any more: its client is new (SPEC-196), so the frozen sources of e8f5042c7 are no longer the
        # sources the busy suite runs and no busy arm can keep its old name. test_the_busy_client_moves_busy_alone
        # below covers what this suite has to keep proving.
    assert all(
        (p.stat().st_size, p.stat().st_mtime_ns) == value for p, value in stamps.items()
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


def test_version_two_main_arm_identity_stays_the_same(frozen_sources, monkeypatch):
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
        assert (
            arm.key(ctx)
            == hashlib.sha256(blob.encode()).hexdigest()[:20] + ".main-38588f1538ce69c1"
        )


def test_neutral_arithmetic_source_changes_only_the_new_mode_key(tmp_path, monkeypatch):
    source = tmp_path / "scripts/kldcap/qneutral.py"
    source.parent.mkdir(parents=True)
    source.write_text("first arithmetic implementation")
    monkeypatch.setattr(quality, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(quality.refcache, "runtime_id", lambda _: "runtime")
    monkeypatch.setattr(quality.hermetic, "server_env", lambda _: {})
    ctx = quality.Ctx(Path("/model"), "ident", "corpus", None, 1.0)
    arm = SimpleNamespace(key="source", python=None)
    base = quality.ArmSpec("base", arm)
    neutral = quality.ArmSpec("neutral", arm, mode="n-rms=2")
    old_base, old_neutral = base.key(ctx), neutral.key(ctx)
    source.write_text("second arithmetic implementation")
    assert base.key(ctx) == old_base
    assert neutral.key(ctx) != old_neutral
