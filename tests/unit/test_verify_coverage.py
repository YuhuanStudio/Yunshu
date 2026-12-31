"""Logic of the coverage guard on synthetic manifests (no application import)."""

from __future__ import annotations

import datetime
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import coverage as cov  # noqa: E402
from yunshu_verify.items import Item, glob_to_regex  # noqa: E402

TODAY = datetime.date(2026, 11, 15)
FUTURE = datetime.date(2027, 1, 1)


def mk(*ids, **kw):
    return {i: Item(i, i.split(":", 1)[0], "src", **kw) for i in ids}


def ev(items, specs=(), excl=(), base=()):
    return cov.evaluate(items, list(specs), list(excl), list(base), TODAY)


def spec(sid, covers, level="L1"):
    return cov.Spec(sid, tuple(covers), level, "http_case", "x.toml")


def test_new_unmapped_item_is_a_violation():  # negative control: the guard can fail
    rep = ev(mk("route:GET /a"))
    assert rep.status["route:GET /a"] == "unmapped" and rep.problems


def test_spec_maps_by_glob_and_pattern_chars_are_literal():
    items = mk("route:GET /a/{x:path}", "route:GET /b")
    rep = ev(items, [spec("c", ["route:GET /a/{x:path}"])], base=["route:GET /b"])
    assert rep.status["route:GET /a/{x:path}"] == "mapped" and not rep.problems
    assert glob_to_regex("route:* /v1/*").match("route:POST /v1/chat")


def test_baseline_entry_passes_but_going_stale_fails():
    items = mk("setting:A=true")
    assert not ev(items, base=["setting:A=true"]).problems
    rep = ev(items, [spec("c", ["setting:A=*"], "L0")], base=["setting:A=true"])
    assert any("run `coverage --shrink-baseline`" in p for p in rep.problems)
    rep = ev(mk(), base=["setting:GONE=1"])
    assert any("gone from the manifest" in p for p in rep.problems)


def test_shrunk_baseline_never_gains():
    items = mk("route:GET /a", "route:GET /b")
    rep = ev(
        items, [spec("c", ["route:GET /a"])], base=["route:GET /a", "route:GET /b"]
    )
    assert cov.shrunk_baseline(rep, ["route:GET /a", "route:GET /b"]) == [
        "route:GET /b"
    ]
    rep2 = ev(
        items, base=["route:GET /b"]
    )  # /a is a new violation; it must not be absorbed by shrinking
    assert cov.shrunk_baseline(rep2, ["route:GET /b"]) == ["route:GET /b"]


def test_stale_spec_and_stale_exclusion_fail():
    items = mk("route:GET /a")
    assert any(
        "stale spec" in p
        for p in ev(
            items, [spec("c", ["route:GET /zzz"])], base=["route:GET /a"]
        ).problems
    )
    e = cov.Exclusion(
        "route:GET /zzz", "plumbing", "no such route anywhere in app", "me", FUTURE
    )
    assert any(
        "stale exclusion" in p
        for p in ev(items, excl=[e], base=["route:GET /a"]).problems
    )


def test_exclusion_rules():
    items = mk("route:GET /a")
    ok = cov.Exclusion(
        "route:GET /a", "plumbing", "a real reason of several words", "me", FUTURE
    )
    assert ev(items, excl=[ok]).status["route:GET /a"] == "excluded"
    for bad, text in [
        (
            cov.Exclusion("route:GET /a", "plumbing", "too short", "me", FUTURE),
            "reason",
        ),
        (
            cov.Exclusion(
                "route:GET /a", "plumbing", "a real reason of several words", "", FUTURE
            ),
            "owner",
        ),
        (
            cov.Exclusion(
                "route:GET /a",
                "plumbing",
                "a real reason of several words",
                "me",
                datetime.date(2026, 1, 1),
            ),
            "expired",
        ),
        (
            cov.Exclusion(
                "route:GET /a", "bogus", "a real reason of several words", "me", FUTURE
            ),
            "unknown kind",
        ),
    ]:
        assert any(text in p for p in ev(items, excl=[bad]).problems), text


def test_source_exclusion_and_legacy_cover():
    items = {
        "feature:f@batch": Item(
            "feature:f@batch", "feature", "s", auto_exclusion=("na-by-design", "n/a")
        ),
        "route:GET /a": Item(
            "route:GET /a", "route", "s", legacy_cover=("legacy:route_checks.a",)
        ),
        "legacy:route_checks.a": Item("legacy:route_checks.a", "legacy", "s"),
    }
    rep = ev(items, base=["legacy:route_checks.a"])
    assert rep.status["feature:f@batch"] == "excluded"
    assert rep.status["route:GET /a"] == "legacy" and not rep.problems


def test_legacy_cover_must_name_a_legacy_item():
    items = {
        "route:GET /a": Item(
            "route:GET /a", "route", "s", legacy_cover=("legacy:nope",)
        )
    }
    assert any("not a legacy item" in p for p in ev(items).problems)


def test_spec_level_must_reach_the_required_level():
    items = {"feature:f@batch": Item("feature:f@batch", "feature", "s")}
    assert any(
        "needs L1" in p for p in ev(items, [spec("c", ["feature:*"], "L0")]).problems
    )
    perf = {
        "setting:S=true": Item(
            "setting:S=true", "setting", "s", "speculative/stable/restart/bool"
        )
    }
    assert cov.required_level(perf["setting:S=true"]) == "L1"
    plain = Item("setting:T=true", "setting", "s", "server/stable/live/bool")
    assert cov.required_level(plain) == "L0"


def test_spec_loader_validates(tmp_path):
    (tmp_path / "a.toml").write_text(
        '[cell.one]\ncovers = ["route:*"]\nlevel = "L1"\nkind = "http_case"\n'
    )
    assert cov.load_specs(tmp_path)[0].id == "one"
    for body in (
        '[cell.x]\nlevel = "L1"\nkind = "k"\n',
        '[cell.x]\ncovers = ["a"]\nlevel = "L9"\nkind = "k"\n',
        '[cell.x]\ncovers = ["a"]\nlevel = "L1"\n',
    ):
        (tmp_path / "a.toml").write_text(body)
        with pytest.raises(ValueError):
            cov.load_specs(tmp_path)
    (tmp_path / "a.toml").write_text(
        '[cell.x]\ncovers = ["a"]\nlevel = "L1"\nkind = "k"\n'
    )
    (tmp_path / "b.toml").write_text(
        '[cell.x]\ncovers = ["a"]\nlevel = "L1"\nkind = "k"\n'
    )
    with pytest.raises(ValueError, match="duplicate"):
        cov.load_specs(tmp_path)


def test_catalog_validation(tmp_path, monkeypatch):
    from yunshu_verify.sources import models

    monkeypatch.setattr(models, "CATALOG", tmp_path / "m.toml")
    (tmp_path / "m.toml").write_text(
        '[[model]]\nid = "a"\nname = "A"\nengine = "LLM"\nfamily = "f"\ndevices = ["m5"]\n'
    )
    assert [i.id for i in models.extract()] == ["model:a"]
    (tmp_path / "m.toml").write_text('[[model]]\nid = "a"\nname = "A"\n')
    with pytest.raises(ValueError, match="lacks"):
        models.load_catalog()


# ---------------------------------------------------------------- migration table
def par(legacy, grade, cells=(), note="n"):
    return cov.Parity(legacy, grade, tuple(cells), note)


def evp(items, parity, specs=(), base=()):
    return cov.evaluate(items, list(specs), [], list(base), TODAY, parity=list(parity))


def test_a_map_row_migrates_the_old_check_and_partial_and_later_do_not():
    items = mk("legacy:t.a", "legacy:t.b", "legacy:t.c")
    rep = evp(items, [par("t.a", "map", ["c1"]), par("t.b", "partial", ["c1"]), par("t.c", "later")],
              specs=[spec("c1", ["legacy:t.zzz"])], base=["legacy:t.b", "legacy:t.c"])  # fmt: skip
    assert rep.status["legacy:t.a"] == "mapped" and rep.cells["legacy:t.a"] == ["c1"]
    assert rep.status["legacy:t.b"] == rep.status["legacy:t.c"] == "baseline"
    assert rep.parity["legacy:t.b"].grade == "partial"
    assert any(
        "stale spec c1" in p for p in rep.problems
    )  # the unrelated spec is the only problem


def test_a_row_that_names_a_missing_cell_or_matches_nothing_is_a_problem():  # negative controls
    items = mk("legacy:t.a")
    rep = evp(items, [par("t.a", "map", ["no_such_cell"])])
    assert any("cell no_such_cell does not exist" in p for p in rep.problems)
    rep = evp(items, [par("t.gone", "later")], base=["legacy:t.a"])
    assert any("stale parity row t.gone" in p for p in rep.problems)
    rep = evp(
        items,
        [par("t.a", "map", ["c"]), par("t.*", "later")],
        specs=[spec("c", ["legacy:t.q"])],
    )
    assert any("two parity rows" in p for p in rep.problems)


def test_the_table_file_demands_cells_for_map_and_partial_and_a_sentence_for_keep(
    tmp_path,
):
    f = tmp_path / "p.toml"
    f.write_text('[[map]]\nlegacy = "a"\nnote = "x"\n')
    with pytest.raises(ValueError, match="needs cells"):
        cov.load_parity(f)
    f.write_text('[[keep]]\nlegacy = "a"\n')
    with pytest.raises(ValueError, match="needs legacy and reason"):
        cov.load_parity(f)


def test_every_route_check_and_family_check_has_a_row_in_the_shipped_table():
    from yunshu_verify import manifest

    items = manifest.build()
    rep = cov.evaluate_repo(items)
    have = {
        i for i in items if i.startswith(("legacy:route_checks.", "legacy:famcheck."))
    }
    assert have and not [i for i in have if i not in rep.parity]
    assert not [p for p in rep.problems if "parity" in p]


def test_unit_and_command_grades_map_old_checks_and_fail_on_a_dangling_reference(
    tmp_path,
):
    from yunshu_verify import coverage as cov
    from yunshu_verify.items import Item

    path = tmp_path / "parity.toml"
    path.write_text(
        '[[unit]]\nlegacy = "t.a"\ntests = ["tests/unit/test_verify_coverage.py::test_unit_and_command_grades_map_old_checks_and_fail_on_a_dangling_reference"]\nnote = "x"\n'
        '[[unit]]\nlegacy = "t.b"\ntests = ["tests/unit/test_verify_coverage.py::no_such_test"]\nnote = "x"\n'
        '[[command]]\nlegacy = "t.c"\ncommand = "yunshu-verify gate --fresh"\nnote = "x"\n'
        '[[command]]\nlegacy = "t.d"\ncommand = "yunshu-verify bogus"\nnote = "x"\n'
    )
    items = {f"legacy:t.{k}": Item(f"legacy:t.{k}", "legacy", "x", "") for k in "abcd"}
    rep = cov.evaluate(items, [], [], [], parity=cov.load_parity(path))
    assert rep.status["legacy:t.a"] == "mapped" and rep.status["legacy:t.c"] == "mapped"
    joined = " ".join(rep.problems)
    assert (
        "no_such_test" in joined and "bogus" in joined
    )  # a dangling reference is a problem, never a pass
    with pytest.raises(ValueError, match="needs tests"):
        (tmp_path / "bad.toml").write_text('[[unit]]\nlegacy = "t.a"\nnote = "x"\n')
        cov.load_parity(tmp_path / "bad.toml")


def _shipped_unit_rows():
    return [p for p in cov.load_parity() if p.grade == "unit"]


def test_a_unit_row_whose_test_was_renamed_away_fails_the_guard(tmp_path):
    rows = _shipped_unit_rows()
    assert rows, "the shipped table has unit rows"
    items = mk(*("legacy:" + r.legacy for r in rows))
    clean = cov.evaluate(items, [], [], [], parity=rows)
    assert not [p for p in clean.problems if "tests/" in p or "no function" in p]
    old = rows[0]
    renamed = cov.Parity(
        old.legacy,
        "unit",
        (),
        old.note,
        ("tests/unit/test_api_parity_wire.py::test_probe_renamed_away",),
    )
    rep = cov.evaluate(items, [], [], [], parity=[renamed, *rows[1:]])
    assert any("no function test_probe_renamed_away" in p for p in rep.problems), (
        rep.problems
    )


def test_every_shipped_unit_row_names_a_real_test_function():
    rows = _shipped_unit_rows()
    assert len(rows) >= 44  # the 43 api-parity probes + route_checks.responses_compact
    for r in rows:
        for ref in r.refs:
            assert ref.startswith("tests/unit/") and ref.split("::")[-1].startswith(
                "test_"
            ), ref
            assert cov.unit_test_problem(ref) is None, cov.unit_test_problem(ref)
    rep = cov.evaluate(
        mk(*("legacy:" + r.legacy for r in rows)), [], [], [], parity=rows
    )
    assert not [p for p in rep.problems if "parity unit row" in p]


def test_a_unit_row_that_names_a_non_test_or_a_wrong_file_is_a_problem():  # negative controls
    items = mk("legacy:t.a", "legacy:t.b", "legacy:t.c")
    rows = [
        cov.Parity(
            "t.a", "unit", (), "x", ("tests/unit/test_verify_coverage.py::TODAY",)
        ),
        cov.Parity("t.b", "unit", (), "x", ("scripts/dev/yv.py::test_probe",)),
        cov.Parity(
            "t.c",
            "unit",
            (),
            "x",
            (
                "tests/unit/test_verify_coverage.py::test_every_shipped_unit_row_names_a_real_test_function",
            ),
        ),
    ]
    rep = cov.evaluate(items, [], [], [], parity=rows)
    joined = " ".join(rep.problems)
    assert "TODAY" in joined and "scripts/dev/yv.py" in joined
    assert "test_every_shipped_unit_row_names_a_real_test_function" not in joined


def test_unit_tested_exclusion_needs_a_real_test(tmp_path):
    from yunshu_verify import coverage as cov
    from yunshu_verify.items import Item

    p = tmp_path / "ex.toml"
    p.write_text(
        '[[exclude]]\nid = "setting:A"\nkind = "unit-tested"\nreason = "the unit test asserts this setting end to end"\nowner = "t"\nexpires = 2099-01-01\n'
        'tests = ["tests/unit/test_verify_coverage.py::test_unit_tested_exclusion_needs_a_real_test"]\n'
        '[[exclude]]\nid = "setting:B"\nkind = "unit-tested"\nreason = "the unit test asserts this setting end to end"\nowner = "t"\nexpires = 2099-01-01\n'
        'tests = ["tests/unit/test_verify_coverage.py::missing_test"]\n'
        '[[exclude]]\nid = "setting:C"\nkind = "unit-tested"\nreason = "the unit test asserts this setting end to end"\nowner = "t"\nexpires = 2099-01-01\n'
    )
    items = {f"setting:{k}": Item(f"setting:{k}", "setting", "x", "") for k in "ABC"}
    rep = cov.evaluate(items, [], cov.load_exclusions(p), [])
    assert rep.status["setting:A"] == "excluded"
    joined = " ".join(rep.problems)
    assert (
        "missing_test" in joined and "needs tests" in joined
    )  # no test, or a test that does not exist, is a problem


def test_no_shipped_exclusion_runs_out_while_the_next_release_is_made():
    """An expired entry is a coverage problem, so a date that passes mid-release stops it."""
    late = [
        e.pattern
        for e in cov.load_exclusions()
        if e.expires < datetime.date(2027, 1, 15)
    ]
    assert not late
