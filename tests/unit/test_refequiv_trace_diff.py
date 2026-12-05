"""T0: the dispatch-trace diff and the host-overhead statistics of the refactor equivalence cell (no GPU)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify.refequiv import trace_diff as td  # noqa: E402


def line(name, g=(8, 1, 1), t=(32, 1, 1), kind="G", barrier=1, binds=4, tg=0):
    return f"{name}\t{g[0]},{g[1]},{g[2]}\t{t[0]},{t[1]},{t[2]}\t{kind}\t{barrier}\t{binds}\t{tg}"


def seq(*names):
    return td.parse_dump("\n".join(line(n) for n in names) + "\n")


def test_parse_round_trip_and_malformed_line_raises():
    d = td.parse_dump(
        line("gemm_a", g=(4, 2, 1), t=(64, 2, 1), kind="T", barrier=0, binds=7, tg=2048)
        + "\n"
    )
    assert (
        d[0].grid == (4, 2, 1)
        and d[0].tpg == (64, 2, 1)
        and d[0].kind == "T"
        and d[0].tg_bytes == 2048
    )
    with pytest.raises(ValueError):
        td.parse_dump("name\t1,1,1\n")


def test_identical_sequences_are_equal():
    a = seq("a", "b", "c")
    r = td.diff_traces(a, list(a))
    assert r["equal"] and r["first_index"] is None


def test_extra_noop_kernel_is_found_at_its_position():
    base = seq("rms", "qmm", "rope", "sdpa")
    cand = seq("rms", "qmm", "noop", "rope", "sdpa")
    r = td.diff_traces(base, cand)
    assert not r["equal"] and r["first_index"] == 2
    assert "noop" in r["first_cand"] and "rope" in r["first_base"]
    assert (
        r["only_cand"] == {"noop": 1} and r["only_base"] == {} and r["count_cand"] == 5
    )


def test_changed_grid_and_missing_tail():
    base = td.parse_dump(line("a") + "\n" + line("b", g=(8, 1, 1)) + "\n")
    cand = td.parse_dump(line("a") + "\n" + line("b", g=(16, 1, 1)) + "\n")
    r = td.diff_traces(base, cand)
    assert r["first_index"] == 1 and r["changed"] == 1
    short = td.diff_traces(base, base[:1])
    assert short["first_index"] == 1 and short["first_cand"] is None


def test_describe_names_the_first_difference():
    text = td.describe(td.diff_traces(seq("a", "b"), seq("a", "x", "b")), "decode")
    assert "first difference at #1" in text and "only in cand" in text


def test_median_diff_ci_detects_a_shift_and_not_noise():
    rng = random.Random(1)
    base = [1000 + rng.gauss(0, 10) for _ in range(60)]
    same = [b + rng.gauss(0, 10) for b in base]
    shifted = [b + 80 + rng.gauss(0, 10) for b in base]
    thr = td.threshold_from_noise(td.median_diff_ci(base, same))
    assert td.host_verdict(td.median_diff_ci(base, same), thr) == "same"
    assert td.host_verdict(td.median_diff_ci(base, shifted), thr) == "slower"
    assert td.host_verdict(td.median_diff_ci(shifted, base), thr) == "faster"
    with pytest.raises(ValueError):
        td.median_diff_ci([1.0], [1.0, 2.0])


def test_threshold_has_a_floor_and_grows_with_noise():
    quiet = {"median": 0.0, "lo": -1.0, "hi": 1.0}
    loud = {"median": 0.0, "lo": -100.0, "hi": 100.0}
    assert (
        td.threshold_from_noise(quiet) == 20.0
        and td.threshold_from_noise(loud) == 200.0
    )


def test_unclear_when_the_ci_straddles_the_threshold():
    assert td.host_verdict({"lo": 5.0, "median": 40.0, "hi": 90.0}, 20.0) == "unclear"


def test_count_diff_and_speed_gate():
    assert td.count_diff({"f": 3}, {"f": 3})["equal"]
    c = td.count_diff({"layer": 64}, {"layer": 128, "new": 4})
    assert not c["equal"] and c["changed"]["layer"] == (64, 128) and c["n_changed"] == 2
    assert td.needs_speed_pairs(True, True, "same") == (
        False,
        "dispatch trace identical and host time within noise",
    )
    assert td.needs_speed_pairs(False, True, "same")[0]
    assert (
        td.needs_speed_pairs(True, True, "slower")[0]
        and td.needs_speed_pairs(True, True, "unclear")[0]
    )
    assert not td.needs_speed_pairs(True, False, "same")[0]


def _text(path):
    return path.read_text()


def test_mutants_edit_only_a_copy_and_fail_loudly_when_the_anchor_moves(tmp_path):
    from yunshu_verify.refequiv import mutants as mu

    src = "x = 1\n" + mu.ANCHOR + "        return x\n"
    assert "x = x + 0" in mu.apply(src, "noop_kernel")
    py = mu.apply(src, "py_call")
    assert "_mutant_noop()" in py and py.rstrip().endswith("return None")
    with pytest.raises(ValueError):
        mu.apply("no anchor here\n", "noop_kernel")
    with pytest.raises(ValueError):
        mu.apply(src, "bogus")
    tree = tmp_path / "t"
    f = tree / mu.REL
    f.parent.mkdir(parents=True)
    f.write_text(src)
    out = mu.make_mutant(tree, tmp_path / "m", "noop_kernel")
    assert "x = x + 0" in _text(out / mu.REL) and "x = x + 0" not in _text(f)


def test_one_shot_cache_refresh_does_not_decide_but_a_per_round_change_does():
    base = {"layer": 64, "settings.py:_config_path": 1}
    cand = {"layer": 64, "settings.py:_config_path": 0}
    d = td.count_diff(base, cand)
    assert d["equal"] and d["one_shot"] == {"settings.py:_config_path": (1, 0)}
    d = td.count_diff({"layer": 64}, {"layer": 64, "_mutant_noop": 4})
    assert not d["equal"] and "_mutant_noop" in d["changed"]


def test_ci_excluding_zero_beyond_the_floor_is_a_host_regression_whatever_the_threshold():
    # Flash-Next 11-26: +478 us/round, CI [+133, +1157], threshold 3107 -> was judged "same"
    ci = {"lo": 133.0, "median": 478.0, "hi": 1157.0}
    assert td.host_verdict(ci, 3107.0) == "slower"
    assert (
        td.host_verdict({"lo": -1157.0, "median": -478.0, "hi": -133.0}, 3107.0)
        == "faster"
    )
    # inside the floor it stays noise
    assert td.host_verdict({"lo": -5.0, "median": 3.0, "hi": 15.0}, 3107.0) == "same"
    assert td.host_verdict({"lo": 10.0, "median": 15.0, "hi": 19.0}, 3107.0) == "same"


def test_a_ci_inside_the_process_spread_is_unclear_not_slower():
    ci = {"lo": 133.0, "median": 478.0, "hi": 1157.0}
    spread = {"lo": -900.0, "median": 0.0, "hi": 900.0}
    assert td.host_verdict(ci, 3107.0, spread=spread) == "unclear"
    assert (
        td.host_verdict(
            {"lo": 1000.0, "median": 1200.0, "hi": 1500.0}, 3107.0, spread=spread
        )
        == "slower"
    )
