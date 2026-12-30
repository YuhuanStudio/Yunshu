"""A quality PASS must cover the change: which changed code the captures ran (scripts/kldcap/ran.py records it, yunshu_verify/diffrun.py judges
it). The engine here is a toy package; the tracer runs it for real in a second process, as the capture server does."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from kldcap import ran  # noqa: E402

from yunshu_verify import diffrun  # noqa: E402

BASE = '''
"""Doc."""
from yunshu_engine import engagement

LIMIT = 4


def lookup(store, key):
    if key in store:
        return list(store[key])
    return None


def store(table, key, value):
    table[key] = value


def idle():
    return LIMIT
'''

# the shape of SPEC-67: a new branch in a function every request runs, a helper, two counters, and none of it reached
ADOPTION = BASE.replace(
    """    if key in store:
        return list(store[key])
""",
    """    probe = store.get(("inflight", key))
    if probe is not None:
        return serve(probe)
    if key in store:
        return list(store[key])
""",
).replace(
    "def idle():",
    """def serve(probe):
    engagement.count("served_inflight")
    return [x for x in probe]


def idle():""",
)

ENGAGEMENT = """
_counts = {}


def count(name, n=1):
    _counts[name] = _counts.get(name, 0) + n


def snapshot():
    return {k: {"count": v} for k, v in _counts.items()}
"""


def _tree(root: Path, engine: str, **files: str) -> Path:
    pkg = root / "python" / "yunshu_engine"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "engagement.py").write_text(ENGAGEMENT)
    (pkg / "cache.py").write_text(textwrap.dedent(engine))
    for name, text in files.items():
        (pkg / name.replace("__", ".")).write_text(text)
    return root


DRIVER = """
import sys
from pathlib import Path
sys.path[:0] = [{scripts!r}, {python!r}]
from kldcap import ran
t = ran.Tracer(Path({tree!r}), Path({out!r}))
t.start()
from yunshu_engine import cache
{load}
t.begin("apc")
{requests}
t.stop()
"""

REQUESTS = """
table = {}
cache.store(table, "a", [1])
for _ in range(3):
    cache.lookup(table, "a")
"""


def _capture(tmp: Path, tree: Path, requests: str = REQUESTS, load: str = "") -> Path:
    arm = tmp / "arm"
    out = arm / "C"
    out.mkdir(parents=True, exist_ok=True)
    code = DRIVER.format(
        scripts=str(ROOT / "scripts"),
        python=str(tree / "python"),
        tree=str(tree),
        out=str(out),
        load=load,
        requests=requests,
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
    return arm


def _judge(tmp_path, cand_src, requests=REQUESTS, load="", differ=False, **kw):
    base = _tree(tmp_path / "base", BASE)
    cand = _tree(tmp_path / "cand", cand_src)
    arm = _capture(tmp_path, cand, requests, load)
    return diffrun.judge(base, cand, arm, records_differ=differ, **kw)


def test_a_change_whose_counters_stay_zero_did_not_run(tmp_path):
    got = _judge(tmp_path, ADOPTION)
    assert not got.ok
    assert got.counts == {"served_inflight": 0}
    assert any("every counter it adds is 0" in r for r in got.reasons)
    # the lookup itself ran (its new first lines did); the branch nobody took and the helper behind it are named
    assert [u.where for u in got.missing] == ["lookup", "serve"]
    assert got.doc()["blocks_ran"] == 1


def test_the_same_change_passes_once_a_request_enters_it(tmp_path):
    got = _judge(
        tmp_path,
        ADOPTION,
        REQUESTS + 'table[("inflight", "a")] = [2]\ncache.lookup(table, "a")\n',
    )
    assert got.ok, got.reasons
    assert got.counts == {"served_inflight": 1}


def test_a_change_without_counters_is_held_to_its_own_lines(tmp_path):
    bare = ADOPTION.replace('    engagement.count("served_inflight")\n', "")
    got = _judge(tmp_path, bare)
    assert not got.ok and not got.change.new_counters
    assert [u.where for u in got.missing] == ["lookup", "serve"]


def test_a_branch_nobody_took_is_missing_even_though_its_function_ran(tmp_path):
    src = BASE.replace(
        "    table[key] = value\n",
        "    if len(table) > 2:\n        table.clear()\n    table[key] = value\n",
    )
    got = _judge(tmp_path, src)
    (block,) = got.missing
    assert block.where == "store" and got.doc()["blocks_ran"] == 1


def test_what_only_loading_ran_does_not_count(tmp_path):
    src = BASE.replace("    return LIMIT\n", "    return LIMIT + 1\n")
    assert not _judge(tmp_path, src, load="cache.idle()").ok


def test_a_changed_constant_needs_a_reader_that_ran(tmp_path):
    got = _judge(tmp_path, BASE.replace("LIMIT = 4", "LIMIT = 5"))
    assert [u.names for u in got.missing] == [("LIMIT",)]


def test_a_changed_constant_with_a_running_reader_passes(tmp_path):
    src = BASE.replace("LIMIT = 4", "LIMIT = 5")
    assert _judge(tmp_path, src, REQUESTS + "cache.idle()\n").ok


def test_comments_docstrings_and_moves_are_no_change(tmp_path):
    lines = BASE.replace('"""Doc."""', '"""Other words."""').split("def idle():")
    moved = lines[0] + "def idle():  # a comment\n    return LIMIT\n"
    got = _judge(tmp_path, moved)
    assert got.change.units == []
    assert not got.ok and "nothing to judge" in got.reasons[0]


def test_error_and_logging_suites_are_listed_not_required(tmp_path):
    src = BASE.replace(
        "    table[key] = value\n",
        "    if value is None:\n        raise ValueError(key)\n    table[key] = [*value]\n",
    )
    got = _judge(tmp_path, src)
    assert got.ok, got.reasons
    assert len(got.doc()["optional_not_run"]) == 1


def test_a_removed_statement_needs_its_function_to_run(tmp_path):
    src = BASE.replace(
        "    if key in store:\n        return list(store[key])\n    return None\n",
        "    if key in store:\n        return list(store[key])\n",
    )
    got = _judge(tmp_path, src)
    assert got.ok and [u.what for u in got.change.units] == ["removed"]
    assert not _judge(tmp_path / "2", src, "table = {}\n").ok


def test_a_file_that_is_not_python_counts_only_when_records_differ(tmp_path):
    base = _tree(tmp_path / "base", BASE, table__json="1")
    cand = _tree(tmp_path / "cand", BASE, table__json="2")
    arm = _capture(tmp_path, cand)
    assert not diffrun.judge(base, cand, arm, records_differ=False).ok
    assert diffrun.judge(base, cand, arm, records_differ=True).ok


def test_captures_without_recorded_lines_are_not_enough(tmp_path):
    base, cand = _tree(tmp_path / "base", BASE), _tree(tmp_path / "cand", ADOPTION)
    (tmp_path / "arm" / "C").mkdir(parents=True)
    got = diffrun.judge(base, cand, tmp_path / "arm", records_differ=True)
    assert not got.ok and "no executed lines" in got.reasons[0]


def test_covered_elsewhere_needs_a_test_that_names_the_function(tmp_path):
    cand = tmp_path / "cand"
    bare = ADOPTION.replace('    engagement.count("served_inflight")\n', "")
    _tree(cand, bare)
    (cand / "tests").mkdir()
    (cand / "tests" / "test_serve.py").write_text("from x import serve\n")
    with pytest.raises(diffrun.WaiverError, match="never mentions"):
        diffrun.parse_elsewhere(["lookup=tests/test_serve.py"], cand)
    with pytest.raises(diffrun.WaiverError, match="want FUNCTION=path"):
        diffrun.parse_elsewhere(["serve=tests/none.py"], cand)
    with pytest.raises(diffrun.WaiverError):
        diffrun.parse_elsewhere(["*=tests/test_serve.py"], cand)
    (cand / "tests" / "test_serve.py").write_text("from x import lookup, serve\n")
    waived = diffrun.parse_elsewhere(
        ["serve=tests/test_serve.py", "cache:lookup=tests/test_serve.py"], cand
    )
    arm = _capture(tmp_path, cand)
    got = diffrun.judge(
        _tree(tmp_path / "base", BASE),
        cand,
        arm,
        records_differ=False,
        elsewhere=waived,
    )
    assert got.ok, got.reasons
    assert set(got.doc()["covered_elsewhere"].values()) == {"tests/test_serve.py"}


def test_a_waiver_does_not_excuse_counters_that_all_stay_zero(tmp_path):
    got = _judge(tmp_path, ADOPTION, elsewhere={"*": "tests/test_serve.py"})
    assert not got.ok and not got.missing


def test_counter_names_are_found_in_every_form():
    src = """
engagement.count("a")
_engagement.count("b" if x else "c", 2)
with engagement.timed("d"): pass
cell = engagement.cheap(f"family_{name}")
text.count("not a counter")
"""
    assert diffrun.counters(src) == {"a", "b", "c", "d", "family_*"}


def test_a_restarted_server_adds_to_what_the_first_one_ran(tmp_path):
    tree = _tree(tmp_path / "cand", ADOPTION)
    _capture(tmp_path, tree, "cache.serve([1])\n")
    arm = _capture(tmp_path, tree, "cache.idle()\ncache.serve([1])\n")
    doc = json.loads((arm / "C" / ran.FILE).read_text())
    assert doc["apc"]["counters"] == {"served_inflight": 2}
    got = diffrun.Ran.read(arm)
    src = (tree / "python/yunshu_engine/cache.py").read_text().splitlines()
    at = [
        src.index(x) + 1 for x in ("    return LIMIT", "    return [x for x in probe]")
    ]
    for line in at:
        assert got.phases("yunshu_engine/cache.py", [(line, line)]) == ("apc",)


def test_a_phase_that_comes_back_keeps_its_counters(tmp_path):
    tree = _tree(tmp_path / "cand", ADOPTION)
    arm = _capture(
        tmp_path,
        tree,
        'cache.serve([1])\nt.begin("long")\ncache.idle()\nt.begin("apc")\ncache.serve([1])\n',
    )
    doc = json.loads((arm / "C" / ran.FILE).read_text())
    assert doc["apc"]["counters"] == {"served_inflight": 2}
    assert doc["long"]["counters"] == {}


def test_the_job_driver_gets_an_answer_or_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="did not answer"):
        ran.ask(tmp_path, timeout=0.1, phase="apc")
    tree = _tree(tmp_path / "cand", BASE)
    arm = _capture(
        tmp_path,
        tree,
        'ran.ask(Path({!r}), phase="long")\ncache.idle()\nran.ask(Path({!r}), flush=True)\n'.format(
            *[str(tmp_path / "arm" / "C")] * 2
        ),
    )
    assert "long" in ran.load(arm / "C" / ran.FILE)


# ---- what executed lines cannot show (H19) ----

SHAPES = """
from yunshu_engine.fast import scale
from yunshu_engine import engagement

TABLE = {"a": 1}


class Plain:
    def size(self):
        return 1


class Row(Plain):
    def size(self):
        return 2

    def name(self):
        return "row"


def step(x):
    x = x + 1
    x = x * 2
    try:
        x = scale(x)
    except ValueError:
        return None
    return x


def other(x):
    return x
"""
RUN_ALL = """
r = cache.Row()
r.size()
cache.step(1)
cache.other(1)
"""
FAST = {
    "fast__py": "def scale(x):\n    return x\n",
    "slow__py": "def scale(x):\n    return x\n",
}
# every edit rides beside a change that did run: alone, each used to end as "changes no engine code"; together, as a silent PASS
RAN = ("def other(x):\n    return x\n", "def other(x):\n    return x or 0\n")


def _shapes(tmp_path, *edits, waive=(), requests=RUN_ALL):
    src = SHAPES
    for a, b in (RAN, *edits):
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    base = _tree(tmp_path / "base", SHAPES, **FAST)
    cand = _tree(tmp_path / "cand", src, **FAST)
    (cand / "test_it.py").write_text(
        "Row size step scale cache TABLE\n"  # the names a waiver may stand for
    )
    arm = _capture(tmp_path, cand, requests)
    return diffrun.judge(
        base,
        cand,
        arm,
        records_differ=True,
        elsewhere=diffrun.parse_elsewhere([f"{w}=test_it.py" for w in waive], cand),
    )


UNSEEN = {
    "order": (
        ("    x = x + 1\n    x = x * 2\n", "    x = x * 2\n    x = x + 1\n"),
        "step",
    ),
    "import": (("yunshu_engine.fast import", "yunshu_engine.slow import"), "scale"),
    "bases": (("class Row(Plain):", "class Row:"), "Row"),
    "removed function": (
        ("    def size(self):\n        return 2\n\n", ""),
        "cache:Row.size",
    ),
    "removed constant": (('TABLE = {"a": 1}\n', ""), "cache:TABLE"),
    "except": (("except ValueError:", "except Exception:"), "step"),
}


@pytest.mark.parametrize("kind", UNSEEN)
def test_a_change_executed_lines_cannot_show_is_named_and_never_a_pass(tmp_path, kind):
    edit, name = UNSEEN[kind]
    got = _shapes(tmp_path, edit)
    assert not got.ok
    (unit,) = got.unjudged
    assert unit.what == kind.split()[0], unit
    assert not got.missing  # the change beside it ran
    assert any("cannot be judged" in r for r in got.reasons)
    assert any(
        line.strip().startswith("not judged: ") for line in diffrun.lines_of(got)
    )
    assert got.doc()["not_judged"] == [unit.label()]
    waived = _shapes(tmp_path / "waived", edit, waive=(name,))
    assert waived.ok, waived.reasons
    assert waived.doc()["covered_elsewhere"] == {unit.label(): "test_it.py"}


def test_the_same_change_beside_nothing_is_not_called_no_change(tmp_path):
    src = SHAPES.replace("except ValueError:", "except Exception:")
    base = _tree(tmp_path / "base", SHAPES, **FAST)
    cand = _tree(tmp_path / "cand", src, **FAST)
    got = diffrun.judge(
        base, cand, _capture(tmp_path, cand, RUN_ALL), records_differ=True
    )
    assert not got.ok and not any("nothing to judge" in r for r in got.reasons)


def test_a_statement_moved_out_of_its_branch_is_an_order_change(tmp_path):
    base = SHAPES.replace(
        "    x = x * 2\n", "    if x:\n        x = x * 2\n        x = x - 1\n"
    )
    cand = SHAPES.replace(
        "    x = x * 2\n", "    if x:\n        x = x * 2\n    x = x - 1\n"
    )
    got = diffrun.change_between(
        _tree(tmp_path / "b", base, **FAST), _tree(tmp_path / "c", cand, **FAST)
    )
    assert [(u.where, u.what) for u in got.units] == [("step", "order")]


def test_a_new_handler_around_old_code_is_named_one_around_new_code_is_not(tmp_path):
    old = "    x = x * 2\n"
    around_old = "    try:\n        x = x * 2\n    except TypeError:\n        x = 0\n"
    around_new = (
        old + "    try:\n        x = x + 7\n    except TypeError:\n        x = 0\n"
    )
    kinds = []
    for i, new in enumerate((around_old, around_new)):
        got = diffrun.change_between(
            _tree(tmp_path / f"b{i}", SHAPES, **FAST),
            _tree(tmp_path / f"c{i}", SHAPES.replace(old, new), **FAST),
        )
        kinds.append({u.what for u in got.units if not u.traceable})
    assert "except" in kinds[0] and kinds[1] == set()


def test_a_changed_result_is_required_even_when_the_suite_only_returns(tmp_path):
    edit = ("        return None\n    return x\n", "        return 3\n    return x\n")
    got = _shapes(tmp_path, edit)
    assert [u.where for u in got.missing] == ["step"]


def test_a_renamed_import_of_the_same_module_and_a_moved_function_are_no_change(
    tmp_path,
):
    same = SHAPES.replace("from yunshu_engine.fast import", "from .fast import")
    body = SHAPES[SHAPES.index("def other(x):") :]
    base = _tree(tmp_path / "b", SHAPES, **FAST)
    assert diffrun.change_between(base, _tree(tmp_path / "c", same, **FAST)).units == []
    files = {**FAST, "more__py": body}
    moved = _tree(
        tmp_path / "d", SHAPES.replace(body, "from .more import other\n"), **files
    )
    assert diffrun.change_between(base, moved).units == []


def test_a_removed_file_is_named(tmp_path):
    base = _tree(
        tmp_path / "b",
        SHAPES,
        **FAST,
        extra__py="def gone():\n    return 5\n",
        t__json="1",
    )
    cand = _tree(tmp_path / "c", SHAPES, **FAST)
    got = diffrun.change_between(base, cand).units
    assert [(u.file, u.what) for u in got] == [
        ("yunshu_engine/extra.py", "removed"),
        ("yunshu_engine/t.json", "removed"),
    ]


def test_a_module_level_call_is_named(tmp_path):
    src = SHAPES + "\n\nTABLE.update(b=2)\n"
    got = diffrun.change_between(
        _tree(tmp_path / "b", SHAPES, **FAST), _tree(tmp_path / "c", src, **FAST)
    )
    assert [u.what for u in got.units] == ["module"] and not got.units[0].traceable


def test_a_block_that_only_loading_ran_says_so(tmp_path):
    src = BASE.replace("    return LIMIT\n", "    return LIMIT + 1\n")
    got = _judge(tmp_path, src, load="cache.idle()")
    assert not got.ok
    assert any(
        "only while loading or warming up" in line for line in diffrun.lines_of(got)
    )


def _stamp(doc):
    """What gpuq does to a finished job's JSON output: three fields in every dict, at every depth."""
    if isinstance(doc, dict):
        return {
            **{k: _stamp(v) for k, v in doc.items()},
            "device": "m5",
            "execution_device": "m5",
            "remote_host": None,
        }
    return doc


def test_a_trace_reads_back_after_gpuq_has_stamped_it(tmp_path):
    tree = _tree(tmp_path / "cand", ADOPTION)
    arm = _capture(tmp_path, tree, "cache.serve([1])\n")
    f = arm / "C" / ran.FILE
    before = diffrun.Ran.read(arm)
    f.write_text(json.dumps(_stamp(json.loads(f.read_text()))))
    after = diffrun.Ran.read(arm)
    assert (after.lines, after.counters) == (before.lines, before.counters)
    _capture(
        tmp_path, tree, "cache.serve([1])\n"
    )  # a second server adds to a stamped file
    assert diffrun.Ran.read(arm).counters == {"served_inflight": 2}


def test_the_tracer_outlives_a_half_imported_engine(tmp_path, monkeypatch):
    """The module is in ``sys.modules`` from the first line of its import; ``snapshot`` comes near its end."""
    import types

    name = "yunshu_engine.engagement"
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    tracer = ran.Tracer(tmp_path, tmp_path)
    threading.Thread(target=tracer._serve, daemon=True).start()
    ran.ask(tmp_path, timeout=5.0, phase="apc")
    sys.modules[name].snapshot = lambda: {"hits": {"count": 3}}
    ran.ask(tmp_path, timeout=5.0, flush=True)
    assert ran.load(tmp_path / ran.FILE)["apc"]["counters"] == {"hits": 3}


def test_one_of_several_new_counters_at_zero_needs_a_named_test(tmp_path):
    """H75: a printed 0 was no reason against a PASS while another new counter moved."""
    two = BASE.replace(
        "def store(table, key, value):\n",
        'def store(table, key, value):\n    engagement.count("stored")\n',
    ).replace(
        "    return None\n",
        '    return None if key else engagement.count("empty_key")\n',
        1,
    )
    requests = REQUESTS + '\ncache.lookup(table, "b")\n'
    got = _judge(tmp_path / "a", two, requests=requests)
    assert got.counts == {"stored": 1, "empty_key": 0}
    assert [r for r in got.reasons if "empty_key" in r and "stored" not in r]
    named = {"empty_key": "tests/test_keys.py"}
    assert not _judge(tmp_path / "b", two, requests=requests, elsewhere=named).reasons


def test_a_change_without_a_counter_says_so(tmp_path):
    got = _judge(tmp_path, BASE.replace("return list(", "return sorted("))
    assert got.ok
    assert any("no counter in the change" in x for x in diffrun.lines_of(got))


SETTINGS_PY = "import os\n\n\ndef get(name):\n    return os.environ.get(name)\n"

# one commit, two environments (SPEC-165 point 3): the difference is a setting, not code. YUNSHU_DRAFT is read by
# code every scored request runs; YUNSHU_TOWER by code no request reaches.
DRAFT = (
    BASE.replace(
        "from yunshu_engine import engagement\n",
        "from yunshu_engine import engagement, settings\n",
    )
    .replace(
        "def lookup(store, key):\n",
        "def lookup(store, key):\n"
        '    if settings.get("YUNSHU_DRAFT") == "mtp":\n'
        '        engagement.count("draft_mtp")\n',
    )
    .replace(
        "def idle():\n",
        "def tower():\n"
        '    engagement.count("tower_vision")\n'
        '    if settings.get("YUNSHU_TOWER") == "on":\n'
        "        return True\n"
        "    return False\n\n\n"
        "def idle():\n",
    )
)

WARM = BASE.replace(
    "from yunshu_engine import engagement\n",
    "from yunshu_engine import engagement, settings\n",
).replace(
    "def idle():\n",
    'def warm():\n    return settings.get("YUNSHU_WARM") == "1"\n\n\ndef idle():\n',
)


def _env_judge(tmp_path, engine, switches, requests=REQUESTS, load="", differ=True):
    """``--base X --cand X --cand-env ...``: the same tree on both sides, the candidate running another environment."""
    files = {"settings.py": SETTINGS_PY}
    base = _tree(tmp_path / "base", engine, **files)
    cand = _tree(tmp_path / "cand", engine, **files)
    arm = _capture(tmp_path, cand, requests, load)
    return diffrun.judge(base, cand, arm, records_differ=differ, settings=switches)


def test_an_environment_only_difference_is_answered_with_settings_and_counters(
    tmp_path, monkeypatch
):
    """SPEC-165 point 3: "351 of 412 changed blocks never ran" was thirty merged changes read as one. With one commit on both
    sides the candidate has no changed block at all, so the check has to name the settings that switch and the counters that move."""
    monkeypatch.setenv("YUNSHU_DRAFT", "mtp")
    got = _env_judge(tmp_path, DRAFT, (("YUNSHU_DRAFT", "mtp"),))
    assert got.ok, got.reasons
    assert got.change.units and not got.reasons
    lines = diffrun.lines_of(got)
    assert not any("changed engine blocks" in x for x in lines)
    assert any("YUNSHU_DRAFT=mtp" in x for x in lines)
    assert any("counters the captures moved" in x and "draft_mtp=3" in x for x in lines)
    assert any(
        "tower_vision" in x for x in lines
    )  # of the files they ran, this one none moved


def test_a_setting_the_captures_did_not_take_is_a_reason_of_its_own(
    tmp_path, monkeypatch
):
    """The switch is named with its value, and a test that covers it is the way out."""
    monkeypatch.setenv("YUNSHU_DRAFT", "mtp")
    got = _env_judge(tmp_path, DRAFT, (("YUNSHU_DRAFT", "mtp"), ("YUNSHU_TOWER", "on")))
    assert not got.ok
    assert got.not_taken == {"YUNSHU_TOWER": "on"}
    assert any("YUNSHU_TOWER=on" in r for r in got.reasons)
    assert any("YUNSHU_TOWER=on" in x for x in diffrun.lines_of(got))


def test_a_setting_read_only_while_the_server_loads_is_taken(tmp_path, monkeypatch):
    """A setting is read where the run is built, so the code that names it counts while loading too."""
    monkeypatch.setenv("YUNSHU_WARM", "1")
    got = _env_judge(tmp_path, WARM, (("YUNSHU_WARM", "1"),), load="cache.warm()")
    assert got.ok, got.reasons
    assert got.settings == {"YUNSHU_WARM": "1"}


def test_the_same_setting_read_nowhere_is_not_taken_even_when_it_was_switched(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("YUNSHU_DRAFT", "plain")
    got = _env_judge(tmp_path, WARM, (("YUNSHU_WARM", "1"),))
    assert not got.ok and got.not_taken == {"YUNSHU_WARM": "1"}


def test_a_changed_block_beside_a_switched_setting_is_still_a_block(
    tmp_path, monkeypatch
):
    """Rule 7 takes the setting out of the block count, not the code change out of the check."""
    monkeypatch.setenv("YUNSHU_DRAFT", "mtp")
    got = _judge(tmp_path, ADOPTION, settings=(("YUNSHU_DRAFT", "mtp"),))
    assert not got.change.units[0].setting
    assert got.settings == {"YUNSHU_DRAFT": "mtp"}
    assert any("changed engine blocks" in x for x in diffrun.lines_of(got))


def test_every_function_of_the_engine_that_counts_is_known():
    """``engagement.bump`` was missing: a change whose only new counter used it was not asked to move it."""
    import ast
    from pathlib import Path

    from yunshu_verify import diffrun

    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / "python/yunshu_engine/engagement.py").read_text())
    named = {
        f.name
        for f in tree.body
        if isinstance(f, ast.FunctionDef)
        and f.args.args
        and f.args.args[0].arg == "name"
    }
    assert named - {"value"} <= set(diffrun.COUNTING), named
    src = 'engagement.bump("qsa.window_sparse")\nengagement.value("other")\n'
    assert diffrun.counters(src) == {"qsa.window_sparse"}


def test_a_gateway_change_also_needs_executed_evidence(tmp_path):
    base = _tree(tmp_path / "b", BASE)
    cand = _tree(tmp_path / "c", BASE)
    for tree, body in ((base, "return 1"), (cand, "return 2")):
        pkg = tree / "python/yunshu_gateway"
        pkg.mkdir()
        (pkg / "status.py").write_text(f"def health():\n    {body}\n")
    got = diffrun.judge(base, cand, _capture(tmp_path, cand), records_differ=False)
    assert not got.ok
    assert [u.where for u in got.missing] == ["health"]
    assert got.change.other_files == ["yunshu_gateway/status.py"]
