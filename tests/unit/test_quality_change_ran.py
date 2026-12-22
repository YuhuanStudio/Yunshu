"""A quality PASS must cover the change: which changed code the captures ran (scripts/kldcap/ran.py records it, yunshu_verify/diffrun.py judges
it). The engine here is a toy package; the tracer runs it for real in a second process, as the capture server does."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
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
