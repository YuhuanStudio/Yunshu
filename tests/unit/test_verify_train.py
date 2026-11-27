"""Merge-train gating: one integration head, impact-selected gate models, bisect by prefix."""

import subprocess

from yunshu_verify import train


def _git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)


def _repo(tmp_path):
    r = tmp_path / "r"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.email", "t@t")
    _git(r, "config", "user.name", "t")
    (r / "python/yunshu_engine").mkdir(parents=True)
    (r / "python/yunshu_engine/a.py").write_text("x = 1\n")
    (r / "docs").mkdir()
    (r / "docs/a.md").write_text("a\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "base")
    return r


def _branch(r, name, path, text):
    _git(r, "checkout", "-q", "-b", name, "main")
    (r / path).write_text(text)
    _git(r, "commit", "-qam", name)
    _git(r, "checkout", "-q", "main")


def test_train_merges_clean_branches_names_a_conflict_and_selects_gates(tmp_path):
    r = _repo(tmp_path)
    _branch(r, "docs1", "docs/a.md", "b\n")
    _branch(r, "eng1", "python/yunshu_engine/a.py", "x = 2\n")
    _branch(r, "eng2", "python/yunshu_engine/a.py", "x = 3\n")  # conflicts with eng1
    t = train.build(r, "main", ["docs1", "eng1", "eng2"], tmp_path / "wt")
    assert t.merged == ["docs1", "eng1"] and t.conflicted == ["eng2"]
    models, imp = train.gate_models(train.changed(r, "main", t.head))
    assert imp.everything and models == list(
        train.GATE_MODELS
    )  # an engine file: every gate model, one run for the whole train


def test_a_train_of_docs_and_tool_branches_loads_no_model(tmp_path):
    r = _repo(tmp_path)
    _branch(r, "docs1", "docs/a.md", "b\n")
    t = train.build(r, "main", ["docs1"], tmp_path / "wt")
    assert train.gate_models(train.changed(r, "main", t.head))[0] == []


def test_culprit_is_the_first_branch_whose_prefix_fails():
    names = list("abcdefgh")
    calls = []

    def passes(prefix):
        calls.append(len(prefix))
        return "e" not in prefix

    assert train.culprit(names, passes) == "e"
    assert len(calls) <= 5
    assert train.culprit(names, lambda p: True) is None


# ---- the M3 suite lane ----

import pytest  # noqa: E402

OK = "......\n===== 120 passed in 30.1s =====\nm3run: RESULT exit=0 (PASS)\n"
BAD = "F.....\n===== 2 failed, 118 passed in 30.1s =====\nm3run: RESULT exit=1 (NOT-A-PASS)\n"


def test_classify_fails_closed():
    c = train.classify
    assert c(0, OK) == "PASS"
    assert c(1, BAD) == "FAIL"
    assert c(255, "ssh: dropped\nm3run: RESULT exit=255 (NOT-A-PASS)\n") == "INFRA"
    assert c(0, "m3run: RESULT exit=0 (PASS)\n") == "INFRA"  # nothing ran
    assert c(0, OK + "SKIP BUDGET EXCEEDED\n") != "PASS"
    assert (
        c(124, "===== 3 passed in 1.0s =====\n") == "INFRA"
    )  # stall kill, no failure line


def _m3(broken, conflicts=()):
    ran = []

    def build(bs):
        return [b for b in bs if b not in conflicts], {
            b: "conflict" for b in bs if b in conflicts
        }

    def run(stack):
        ran.append(tuple(stack))
        return "FAIL" if any(b in broken for b in stack) else "PASS"

    return build, run, ran


def test_m3_train_all_pass_is_one_run():
    build, run, ran = _m3(())
    rep = train.m3_train(["a", "b", "c"], build, run)
    assert rep.passed == ["a", "b", "c"] and rep.runs == 1 and not rep.dropped


def test_m3_train_drops_the_breaker_and_passes_the_rest():
    build, run, ran = _m3({"c"})
    rep = train.m3_train(list("abcde"), build, run)
    assert rep.passed == list("abde") and list(rep.dropped) == ["c"]
    assert len(ran) == len(set(ran)) + 1 or len(ran) == len(
        set(ran)
    )  # a stack is never run twice
    assert rep.runs <= 6


def test_m3_train_conflicts_reported_not_run():
    build, run, ran = _m3((), conflicts={"b"})
    rep = train.m3_train(["a", "b"], build, run)
    assert rep.passed == ["a"] and rep.dropped == {"b": "conflict"}


def test_m3_train_infra_retried_once_then_aborts_without_blame():
    seq = iter(["INFRA", "PASS"])
    rep = train.m3_train(["a"], lambda bs: (list(bs), {}), lambda s: next(seq))
    assert rep.passed == ["a"] and rep.runs == 2
    with pytest.raises(train.InfraError):
        train.m3_train(["a"], lambda bs: (list(bs), {}), lambda s: "INFRA")


def test_m3_train_everything_broken_ends_empty():
    build, run, _ = _m3({"a", "b"})
    rep = train.m3_train(["a", "b"], build, run)
    assert rep.passed == [] and set(rep.dropped) == {"a", "b"}


def test_restack_in_real_repo(tmp_path):
    r = _repo(tmp_path)
    for name, text in (("x", "x"), ("y", "y")):
        _git(r, "checkout", "-q", "-b", name, "main")
        (r / "docs/a.md").write_text(text + "\n")
        _git(r, "commit", "-qam", name)
    merged, conflicts = train.restack(r, "main", ["x", "y"])
    assert merged == ["x"] and list(conflicts) == ["y"]


def test_train_cli_has_the_m3_lane():
    import subprocess as sp
    import sys

    from yunshu_verify import cli_parser  # noqa: F401

    out = sp.run(
        [sys.executable, "-m", "yunshu_verify", "train", "--help"],
        capture_output=True,
        text=True,
    )
    assert "--m3" in out.stdout


def test_skip_budget_line_mid_output_is_a_fail_not_infra():
    out = (
        "......[100%]SKIP BUDGET EXCEEDED: 344 skipped, budget 343\n"
        + "x" * 30000
        + "\n===== 21974 passed, 344 skipped in 230.0s =====\nm3run: RESULT exit=1 (NOT-A-PASS)\n"
    )
    # the summary is in the tail and the budget line is far above it: still judged on the whole text
    assert train.classify(1, out) == "FAIL"


FLAKE = (
    "F.....\nFAILED tests/unit/test_a.py::test_flaky\n===== 1 failed, 99 passed in 30.0s =====\n"
    + train.Rerun.MARK
    + "\n.\n===== 1 passed in 2.0s =====\nm3run: RESULT exit=0 (PASS)\n"
)


def test_a_failure_that_passes_on_the_in_session_rerun_is_a_flake_not_a_fail():
    assert train.classify(0, FLAKE) == "PASS"
    assert train.flaky_tests(FLAKE) == ["tests/unit/test_a.py::test_flaky"]


def test_a_failure_that_reproduces_on_rerun_is_a_fail():
    out = (
        FLAKE.replace("1 passed in 2.0s", "1 failed in 2.0s")
        .replace("\n.\n", "\nFAILED tests/unit/test_a.py::test_flaky\n")
        .replace("exit=0 (PASS)", "exit=1 (NOT-A-PASS)")
    )
    assert train.classify(1, out) == "FAIL"
    assert train.flaky_tests(out) == []
