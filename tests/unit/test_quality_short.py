"""The short conversations of the quality gate (scripts/kldcap/qshort.py), its release level (qlevel.py) and its long-term anchor (qrule.since)."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from kldcap import metrics, qask, qbusy, qhooks, qjudge, qlevel, qplan, qrule, qshort  # noqa: E402

from yunshu_verify import quality_short  # noqa: E402

K = 32


class Bytes:
    """A tokenizer whose tokens are the characters: every prefix of a text is a prefix of its tokens."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(map(chr, ids))


# ---- what is asked ----


def test_every_turn_is_asked_and_the_reply_is_forced_without_its_end():
    rows, _ = qask.corpus()
    assert len(rows) == qask.CONVERSATIONS == 96 and {r["group"] for r in rows} == {
        "tools",
        "chat",
    }
    assert sum(r["thinking"] for r in rows) == 48
    for conv in rows[:6]:
        a, b, c = qask.prompts(Bytes(), conv)
        end = "<think>\n" if conv["thinking"] else "<think>\n\n</think>\n\n"
        assert a.text.endswith(end) and b.text.startswith(a.text)
        assert c.text.startswith(b.text) and a.wid == f"{conv['id']}@a"
        for r in (a, b, c):
            said = conv["text"][r.prompt_len :].split(qask.END)[0]
            assert Bytes().decode(r.forced) == said[: qask.STEPS + 1]
            assert r.record_prefill and r.max_tokens == len(r.forced) >= 2


def test_the_cold_server_asks_once_and_the_warm_one_continues_and_repeats():
    rows = qask.corpus()[0][:3]
    cold = qask.build(Bytes(), rows, "G")
    assert [g.name for g in cold] == ["shortcold"] * 9 + ["shortreject"] * 7
    # the drafts with a wrong token: one row at a time, and the three turns of every second conversation at once
    assert [(len(g.reqs), g.concurrent) for g in cold[9:]] == [(1, False)] * 6 + [
        (3, True)
    ]
    assert all(r.spec_widths and not r.record_prefill for g in cold[9:] for r in g.reqs)
    warm = qask.build(Bytes(), rows, "H")
    assert [g.name for g in warm] == ["shortturn", "shortagain"] * 9
    first = [g.reqs[0] for g in warm if g.name == "shortturn"]
    # turn 1 fills the cache: it restores nothing, so nothing of it is scored
    assert [r.seed for r in first] == [True, False, False] * 3
    assert [r.record_prefill for r in first] == [False, True, True] * 3
    assert all(g.reqs[0].text == h.reqs[0].text for g, h in zip(warm[::2], warm[1::2], strict=True))  # fmt: skip


def test_a_warm_server_that_restores_nothing_fails_the_capture():
    ok = {str(i): dict(cached=64) for i in range(19)}
    qask.warm_check({**ok, "x": dict(cached=0)})
    with pytest.raises(RuntimeError, match="restored"):
        qask.warm_check({**ok, **{f"x{i}": dict(cached=0) for i in range(9)}})
    with pytest.raises(RuntimeError):
        qask.warm_check({})


def _decode(req, path):
    """Play the server: feed the pending token and the draft, keep what agrees with the true text. Returns (drafts, kept rows)."""
    tap = qhooks.RowTap(req.__dict__, path, spec=True)
    out = []
    while tap.i < len(tap.forced) - 1:
        draft = tap.draft()
        true = tap.forced[tap.i + 1 : tap.i + 1 + len(draft)]
        same = next((j for j, (d, t) in enumerate(zip(draft, true, strict=True)) if d != t), None)  # fmt: skip
        kept = 1 + (len(draft) if same is None else same)
        assert tap.keep in (None, kept)
        out.append((draft, kept))
        tap.i += min(kept, len(tap.forced) - 1 - tap.i)
    return out


def test_every_window_of_the_reject_group_loses_a_part_of_its_draft():
    rows = qask.corpus()[0]
    reqs = [
        r
        for g in qask.build(Bytes(), rows, "G")
        if g.name == "shortreject"
        for r in g.reqs
    ]
    windows = [w for r in reqs for w in _decode(r, "short_reject_decode") if len(w[0])]
    assert all(kept <= len(draft) for draft, kept in windows)
    assert len(windows) > 2 * qask.MIN_REJECTED
    # the first token of a draft is wrong in some windows, a later one in others, and several rows are taken back
    assert {kept for _, kept in windows} >= {1, 2, 3, 4}
    assert sum(len(draft) + 1 - kept >= 3 for draft, kept in windows) > 50
    # the spec path keeps its oracle draft: whole windows
    whole = _decode(reqs[0], "spec")
    assert all(kept == len(draft) + 1 for draft, kept in whole)


def test_the_hooks_draft_when_the_server_runs_them_as_a_script():
    """1223-140208: ``from . import qask`` inside a hook answered every request 500, because the server starts ``qhooks.py`` by its path."""
    from kldcap import qrun

    here = Path(qhooks.__file__).parent
    code = f"""
import sys
sys.path[0] = {str(here)!r}  # as `python .../kldcap/qhooks.py`
import qhooks
assert qhooks.__package__ == ""
req = dict(forced=list(range(5, 22)), prompt_len=100, spec_widths=[4, 6])
for path in ("spec", "short_reject_decode"):
    print(len(qhooks.RowTap(req, path, spec=True).draft()))
"""
    # the server's PYTHONPATH (qrun.main) has the directory above the package
    assert "{HERE.parent}" in Path(qrun.__file__).read_text()
    got = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(here.parent)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert got.returncode == 0, got.stderr[-600:]
    assert len(got.stdout.split()) == 2 and "0" not in got.stdout.split()


def test_the_hooks_have_no_relative_import_without_a_fallback():
    tree = ast.parse(Path(qhooks.__file__).read_text())
    guarded = {
        id(n) for t in ast.walk(tree) if isinstance(t, ast.Try) for n in ast.walk(t)
    }
    bare = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.level and id(n) not in guarded
    ]
    assert bare == []


def test_a_server_that_rejects_nothing_fails_the_capture():
    qask.reject_check(dict(rejected_windows=qask.MIN_REJECTED))
    for engaged in ({}, dict(rejected_windows=3)):
        with pytest.raises(RuntimeError, match="rejected"):
            qask.reject_check(engaged)


def test_few_conversations_widen_the_error_as_student_does():
    # t quantiles at the one-sided tail of 3.5 sigma (2.33e-4): 3.77 with 47 degrees of freedom, 4.10 with 23
    assert qshort.widen(47) * 3.5 == pytest.approx(3.77, abs=0.02)
    assert qshort.widen(23) * 3.5 == pytest.approx(4.10, abs=0.04)
    cells = {"kld": dict(diff=1.0, se=0.25, t=4.0), "kld[chat]": dict(diff=0.92, se=0.25, t=3.68)}  # fmt: skip
    got = qshort.few_texts(dict(cells=cells, tmax=4.0))
    assert got["cells"]["kld"]["t"] > 3.5 > got["cells"]["kld[chat]"]["t"]
    assert got["tmax"] == got["cells"]["kld"]["t"]


# ---- one arm against itself ----


def _world(seed=0, convs=96, n=600, vocab=300):
    """Reference windows, and a function that writes one arm's records at the turns of every conversation."""
    rng = np.random.default_rng(seed)
    ref, truth = {}, {}
    for i in range(convs):
        lg = rng.normal(size=(n, vocab)) * 2.0
        lg[np.arange(n), rng.integers(0, vocab, n)] += 7
        wid = f"{('tools', 'chat')[i % 2]}-{i:02d}"
        nxt = rng.integers(0, vocab, n)
        truth[wid] = (lg, nxt)
        ref[wid] = _window(lg, nxt)
    return rng, ref, truth


def _record(lg, nxt, at):
    lp = lg - np.log(np.exp(lg).sum(1))[:, None]
    ids = np.argsort(-lp, axis=1)[:, :K]
    return dict(
        pos=at.astype(np.int32),
        ids=ids.astype(np.int32),
        lp=np.take_along_axis(lp, ids, 1).astype(np.float32),
        next_lp=lp[np.arange(len(at)), nxt].astype(np.float32),
        tokens=nxt.astype(np.int32),
        width=np.ones(len(at), np.int8),
    )


def _window(lg, nxt):
    r = _record(lg, nxt, np.arange(len(nxt)))
    return metrics.Window(r["ids"], r["lp"], r["next_lp"], r["tokens"])


# the difference between two correct computations of the same tokens; at 0.05 the 96 first tokens of `short_turn:answer` leave 1 sound arm in 12 undecided
NOISE = 0.03


def _arm(
    root: Path,
    rng,
    truth,
    span_noise=0.0,
    last_noise=0.0,
    ruined=0.0,
    reject_noise=0.0,
    busy_noise=0.0,
):
    """``span_noise``: what computing behind a cut does to every token there; ``last_noise``: to the prompt's last token."""
    for wid, (lg, nxt) in truth.items():
        for letter, cut in zip("abc", (150, 300, 450), strict=True):
            served = lg[:cut] + rng.normal(0, NOISE, lg[:cut].shape)
            for path, start in (("short_cold", 0), ("short_restore", cut - 40), ("short_turn", cut - 120)):  # fmt: skip
                if path == "short_turn" and letter == "a":
                    continue
                at = np.arange(start, cut)
                rec = served[at].copy()
                if (
                    path != "short_cold"
                ):  # a computation of its own, as good as the cold one unless damaged
                    rec = lg[at] + rng.normal(0, NOISE, rec.shape)
                    rec += rng.normal(0, span_noise, rec.shape)
                    rec[-1] += rng.normal(0, last_noise, rec[-1].shape)
                    if rng.random() < ruined:
                        rec[-1] = rec[-1][::-1]
                for p, r in (
                    (path, _record(rec, nxt[at], at)),
                    (f"{path}_decode", _record(lg[cut : cut + 16] + rng.normal(0, NOISE, (16, lg.shape[1])), nxt[cut : cut + 16], np.arange(cut, cut + 16))),
                ):  # fmt: skip
                    d = root / "X" / "id" / p
                    d.mkdir(parents=True, exist_ok=True)
                    np.savez(d / f"{wid}@{letter}.npz", **r)
            at = np.arange(cut, cut + 16)
            after = lg[at] + rng.normal(0, NOISE + reject_noise, (16, lg.shape[1]))
            busy = lg[at] + rng.normal(0, NOISE + busy_noise, (16, lg.shape[1]))
            for path, rows in (
                ("short_reject_decode", after),
                ("short_busy_decode", lg[at] + rng.normal(0, NOISE, after.shape)),
                ("short_after_decode", busy),
            ):
                at_home = path == "short_reject_decode"
                d = (root if at_home else qbusy.beside(root)) / "X" / "id" / path
                d.mkdir(parents=True, exist_ok=True)
                np.savez(d / f"{wid}@{letter}.npz", **_record(rows, nxt[at], at))
    (root / "H").mkdir(parents=True, exist_ok=True)
    (qbusy.beside(root) / "I").mkdir(parents=True, exist_ok=True)
    (qbusy.beside(root) / "I" / "_engage.json").write_text(
        json.dumps(dict(ram_evictions=30, removed_in_reply=25, device="m5"))
    )
    (root / "H" / "_cells.json").write_text(
        json.dumps({"a": dict(cached=64), "b": dict(cached=192), "device": "m5"})
    )
    return root


def test_a_sound_restore_passes_against_the_same_prompt_in_one_span(tmp_path):
    rng, ref, truth = _world()
    got = qshort.consistency(ref, _arm(tmp_path / "a", rng, truth), boot=200)
    assert set(got) == {
        *(f"{p}:{w}" for p in qshort.WARM for w in ("span", "answer")),
        "short_reject:decode",
        "short_busy:decode",
    }
    assert {j.verdict for _, j in got.values()} == {"PASS"}, {
        p: (j.verdict, j.reason) for p, (_, j) in got.items()
    }


def test_a_restore_that_changes_only_the_first_token_of_the_answer_fails(tmp_path):
    """B-522: the damage sits on the last token of the prompt; a mean over the tokens behind the cut dilutes it."""
    rng, ref, truth = _world()
    got = qshort.consistency(ref, _arm(tmp_path / "a", rng, truth, last_noise=1.5), 200)
    assert got["short_restore:answer"][1].verdict == "FAIL"
    assert got["short_turn:answer"][1].verdict == "FAIL"
    assert got["short_restore:answer"][0]["between"]["median"] > 0.1


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_first_tokens_ruined_in_a_few_prompts_do_not_pass(tmp_path, seed):
    """H75 G1: a mean over the tokens behind the cut does not show them."""
    rng, ref, truth = _world(seed)
    good = _arm(tmp_path / "good", rng, truth)
    bad = _arm(tmp_path / "bad", rng, truth, ruined=0.05)
    got = qshort.against(ref, good, bad, 200)
    assert got["short_restore:answer"][1].verdict != "PASS"
    assert got["short_cold:answer"][1].verdict == "PASS"


def test_a_prompt_only_one_arm_answered_is_refused(tmp_path):
    rng, ref, truth = _world()
    a, b = (_arm(tmp_path / n, rng, truth) for n in ("a", "b"))
    next((b / "X" / "id" / "short_restore").glob("*.npz")).unlink()
    with pytest.raises(qjudge.RecordError, match="1 prompts have a record of one arm"):
        qshort.against(ref, a, b, 200)


def test_a_cell_in_which_nothing_changes_has_a_verdict(tmp_path):
    """H75 G2: the first choices are all the same, so that cell's error is 0."""
    rng, ref, truth = _world()
    a = _arm(tmp_path / "a", rng, truth)
    b = _arm(tmp_path / "b", np.random.default_rng(1), truth)
    for f in (b / "X" / "id").glob("*/*.npz"):
        other = a / f.relative_to(b)
        rec = dict(np.load(other))
        if "chat" in f.name:  # one half differs a little, the other not at all
            rec["lp"] = rec["lp"] + np.float32(1e-4)
        np.savez(f, **rec)
    got = qshort.against(ref, a, b, 200)
    assert {j.verdict for _, j in got.values()} == {"PASS"}
    cells = got["short_cold"][0]["cells"]
    assert cells["top1"]["diff"] == cells["top1"]["t"] == 0.0
    assert not got["short_cold"][0]["identical"]


def test_paths_whose_rows_join_at_random_steps_have_a_wider_error():
    cells = lambda: {"kld": dict(diff=1.0, se=0.25, t=4.0)}  # noqa: E731
    plain = qshort.few_texts(dict(cells=cells(), tmax=4.0), "short_decode")["tmax"]
    for path in ("short_reject", "short_busy"):
        got = qshort.few_texts(dict(cells=cells(), tmax=4.0), path)["tmax"]
        assert got == pytest.approx(plain / 1.6)


def test_what_changes_a_capture_changes_its_directory(tmp_path, monkeypatch):
    """H75 G4. The settings, the drafts, the clients that leave and the widths lie in the hashed sources; how it is judged does not."""
    before = qask.sha()
    from tests.support.quality_identity_support import edit, sources

    where = sources(tmp_path, monkeypatch)
    edit(where, "qask", "build")
    assert qask.sha() != before
    assert {"H", "G"} <= set(qask.SETTINGS) and qbusy.CUT and qplan.SPEC_WIDTHS
    # A change of the busy server repeats neither the short servers nor teacher.
    before = qask.sha()
    busy = qbusy.sha()
    edit(where, "qbusy", "build")
    assert qbusy.sha() != busy and qask.sha() == before
    from kldcap import qrun

    source = Path(qrun.__file__).read_text()
    assert "**qask.SETTINGS" in source and "SETTINGS_I" not in source


def _teacher(root: Path, ref, moved: set[str], far=1.0) -> Path:
    """The teacher's nudged run: the reference again, except at the prompts of ``moved``."""
    d = root / "t0" / "id" / "nudge"
    d.mkdir(parents=True)
    for wid, r in ref.items():
        at = np.array([149, 299, 449])
        lp = r.lp[at].copy()
        for i, p in enumerate(at):
            if f"{wid}:{p}" in moved:
                lp[i] = lp[i][::-1] * far
        np.savez(d / f"{wid}.npz", pos=at.astype(np.int32), ids=r.ids[at], lp=lp, next_lp=r.next_lp[at], tokens=r.tokens[at], width=np.ones(3, np.int8))  # fmt: skip
    return root


def test_prompts_the_model_does_not_fix_judge_nobody(tmp_path):
    """B-522: at some answers one unit of the input moves exact float32 further than any arm lies from it."""
    rng, ref, truth = _world()
    moved = {f"{w}:{p}" for w in list(ref)[:20] for p in (149, 299, 449)}
    skip = qshort.unstable(ref, _teacher(tmp_path / "t", ref, moved))
    assert skip == moved
    good = _arm(tmp_path / "good", rng, truth)
    # an arm that differs at exactly those prompts passes, and is refused without the teacher's word
    bad = _arm(tmp_path / "bad", rng, dict(list(truth.items())[:20]), ruined=1.0)
    arm = tmp_path / "arm"
    shutil.copytree(good, arm)
    shutil.copytree(bad, arm, dirs_exist_ok=True)
    shutil.copytree(qbusy.beside(good), qbusy.beside(arm))
    got = qshort.against(ref, good, arm, 200, skip)["short_restore:answer"]
    assert got[1].verdict == "PASS" and got[0]["left_out"] == 60
    assert got[0]["tokens"] == 228
    plain = qshort.against(ref, good, arm, 200)["short_restore:answer"]
    assert plain[1].verdict == "FAIL" and plain[0]["left_out"] == 0


def test_too_few_prompts_the_model_fixes_give_no_verdict(tmp_path):
    rng, ref, truth = _world()
    a, b = (_arm(tmp_path / n, rng, truth) for n in ("a", "b"))
    for keep in (0, 10):
        skip = {f"{w}:{p}" for w in list(ref)[keep:] for p in (149, 299, 449)}
        got = qshort.against(ref, a, b, 200, skip)["short_turn:answer"][1]
        assert got.verdict == "INCONCLUSIVE" and "exact float32 fixes" in got.reason


def test_the_teacher_is_one_per_checkpoint_not_per_base():
    ctx = type("C", (), dict(ident="abc"))()
    root = quality_short.teacher_root(ctx)
    assert root.name.startswith("teacher-short-")
    assert root == quality_short.teacher_root(ctx)
    ctx.ident = "other"
    assert root != quality_short.teacher_root(ctx)


def test_a_restore_that_damages_the_whole_tail_fails(tmp_path):
    rng, ref, truth = _world()
    got = qshort.consistency(ref, _arm(tmp_path / "a", rng, truth, span_noise=0.6), 200)
    assert got["short_restore:span"][1].verdict == "FAIL"


def test_state_left_behind_by_a_rejected_draft_fails(tmp_path):
    """B-042: the oracle drafts of the spec path are always accepted; what a rollback leaves behind shows only here."""
    rng, ref, truth = _world()
    good = _arm(tmp_path / "good", rng, truth)
    bad = _arm(tmp_path / "bad", rng, truth, reject_noise=0.8)
    got = qshort.consistency(ref, bad, 200)
    assert got["short_reject:decode"][1].verdict == "FAIL"
    assert got["short_restore:span"][1].verdict == "PASS"
    assert qshort.against(ref, good, bad, 200)["short_reject"][1].verdict == "FAIL"


def test_a_cache_that_a_cancelled_or_evicted_owner_changed_fails(tmp_path):
    """Damage only in the second round of the busy server."""
    rng, ref, truth = _world()
    good = _arm(tmp_path / "good", rng, truth)
    bad = _arm(tmp_path / "bad", rng, truth, busy_noise=1.0)
    assert qshort.consistency(ref, bad, 200)["short_busy:decode"][1].verdict == "FAIL"
    assert qshort.against(ref, good, bad, 200)["short_busy"][1].verdict == "FAIL"


def test_the_busy_server_asks_all_turns_at_once_beside_a_client_that_leaves():
    rows = qask.corpus()[0][:2]
    groups = qbusy.build(Bytes(), rows)
    assert [g.name for g in groups] == ["shortbusy", "shortafter"] * 2
    for g in groups:
        assert g.concurrent and len(g.reqs) == 3
        assert not any(r.seed or r.record_prefill for r in g.reqs)
        text, when = qbusy.given_up(g)
        assert text.startswith(g.reqs[-1].text) and text != g.reqs[-1].text
        assert when == qbusy.CUT[g.name]
        assert len(text) > len(g.reqs[-1].text) + qbusy.LEAVER
    assert qbusy.given_up(qask.build(Bytes(), rows, "G")[0]) is None
    # texts of their own fill the cache first, and no two requests that leave are the same
    assert len({t[-qbusy.LEAVER :] for t in qbusy.fills()}) == qbusy.FILLS
    assert len({qbusy.given_up(g)[0][-qbusy.LEAVER :] for g in groups}) == len(groups)


def test_a_busy_server_that_was_not_busy_fails_the_capture():
    cells = {f"{i}:shortafter": dict(cached=64) for i in range(4)}
    good = dict(removed_in_reply=48, removed_in_prompt=48, ram_evictions=48)
    qbusy.busy_check(good, cells)
    for engaged, got in (
        ({**good, "removed_in_reply": 0}, cells),
        ({**good, "ram_evictions": 3}, cells),
        ({**good, "removed_in_prompt": 2}, cells),
        (good, {k: dict(cached=0) for k in cells}),
        (good, {}),
    ):
        with pytest.raises(RuntimeError, match="busy"):
            qbusy.busy_check(engaged, got)


def test_a_defect_both_arms_have_is_printed_and_stops_only_a_release(tmp_path):
    rng, ref, truth = _world()
    bad = {"last_noise": 1.5}
    dirs = {n: _arm(tmp_path / n, rng, truth, **bad) for n in ("base", "cand")}
    good = _arm(tmp_path / "good", rng, truth)

    def doc(base):
        arms = {"base": base, "cand": dirs["cand"]}
        return dict(
            self={
                n: {
                    p: dict(verdict=j.verdict, cmp=c, reason=j.reason, judged=j.doc())
                    for p, (c, j) in qshort.consistency(ref, d, 200).items()
                }
                for n, d in arms.items()
            },
            restored={n: quality_short.restored(d) for n, d in arms.items()},
            busy={n: quality_short.busy(d) for n, d in arms.items()},
            teacher=dict(
                prompts=288,
                unstable=9,
                nudge=dict(median=0.001, max=2.0),
                split=dict(median=0.001, max=2.0),
            ),
        )

    standing = doc(dirs["base"])
    assert quality_short.reasons(standing, "change") == []
    assert quality_short.reasons(standing, "release")
    assert any("STANDING DEFECT" in x for x in quality_short.lines(standing))
    fresh = doc(good)
    assert any("base does not" in r for r in quality_short.reasons(fresh, "change"))
    assert fresh["restored"]["cand"] == dict(requests=2, none=0, least=64, median=192)


def test_candidate_against_base_covers_every_short_path_and_resamples_conversations(
    tmp_path,
):
    rng, ref, truth = _world()
    a, b = (_arm(tmp_path / n, rng, truth) for n in ("a", "b"))
    got = qshort.against(ref, a, b, 200)
    assert set(got) == {
        *qshort.PATHS,
        *(f"{p}:answer" for p in ("short_cold", *qshort.WARM)),
    }
    assert {j.verdict for _, j in got.values()} == {"PASS"}
    x, _ = qshort.pair(ref, *(qshort.records(d, "short_decode") for d in (a, b)))
    assert len(np.unique(x.block)) == len(truth)
    assert len(qshort.records(a, "short_decode")) == 96 * 8


def test_the_suite_has_directories_of_its_own():
    d = quality_short.beside(Path("/store/abc"))
    assert d.parent == Path("/store") and d.name == f"abc.short-{qask.sha()}"
    assert quality_short.beside(Path("/store/abc.ran")) == d


# ---- the release level ----


def _windows():
    text = "".join(chr(33 + (i * 7) % 90) for i in range(2048))
    rows = [dict(id=f"{g}-{i}", group=g, text=text) for g in qplan.DOMAINS for i in range(7)]  # fmt: skip
    long = "".join(chr(33 + (i * 11) % 90) for i in range(65000))
    return [*rows, dict(id="long-0", group="long", text=long[:17000]), dict(id="long-1", group="long", text=long)]  # fmt: skip


def _tokens(groups):
    return sum(len(r.forced) - 1 for g in groups for r in g.reqs if not r.seed)


def test_the_release_level_scores_more_decode_tokens_and_leaves_the_plan_alone():
    rows, tok = _windows(), Bytes()
    steps, domains = dict(qplan.STEPS), dict(qplan.PER_DOMAIN)
    for kind, least in (("plain", 19000), ("apc", 9000), ("long", 6000), ("apclong", 6000)):  # fmt: skip
        small = _tokens(qlevel.build(tok, rows, kind))
        assert small == _tokens(qplan.build(tok, rows, kind))
        assert _tokens(qlevel.build(tok, rows, kind, "release")) >= least > small
    # ``spec`` takes every short window at both levels
    assert _tokens(qlevel.build(tok, rows, "spec", "release")) == _tokens(qplan.build(tok, rows, "spec"))  # fmt: skip
    assert (steps, domains) == (qplan.STEPS, qplan.PER_DOMAIN)
    with pytest.raises(ValueError, match="no capture level"):
        qlevel.build(tok, rows, "plain", "huge")


def test_the_extra_long_cuts_are_prefixes_whose_prefill_is_not_scored_twice():
    groups = qlevel.build(Bytes(), _windows(), "long", "release")
    reqs = {r.wid: r for g in groups for r in g.reqs}
    assert set(reqs) == {"long-0", "long-1", *(f"long-1@{x}" for x in "bcde")}
    assert [w for w, r in reqs.items() if r.record_prefill] == ["long-0", "long-1"]
    for w, r in reqs.items():
        assert qplan.ref_wid(w) in ("long-0", "long-1")
        assert r.ids == reqs[qplan.ref_wid(w)].ids[: r.prompt_len]


# ---- the long-term anchor ----


def _short_loss(tmp_path, name, rng, truth, scale=1.0, tail=None):
    d = tmp_path / name / "A" / "id" / "long_prefill"
    d.mkdir(parents=True)
    for wid, (lg, nxt) in truth.items():
        at = np.arange(0 if tail is None else len(nxt) - tail, len(nxt))
        lgs = lg[at] * scale + rng.normal(0, NOISE, lg[at].shape)
        np.savez(d / f"{wid}.npz", **_record(lgs, nxt[at], at))
    return tmp_path / name


def test_losses_that_each_pass_are_seen_against_the_anchor(tmp_path):
    rng, ref, truth = _world(3)
    truth = {f"long-{i}": v for i, v in enumerate(truth.values())}
    ref = {f"long-{i}": v for i, v in enumerate(ref.values())}
    old = _short_loss(tmp_path, "old", rng, truth)
    now = _short_loss(tmp_path, "now", rng, truth, scale=0.8)
    same = _short_loss(tmp_path, "same", rng, truth)
    assert qrule.since(ref, old, now, 200)["long_prefill"][1].verdict == "FAIL"
    assert qrule.since(ref, old, same, 200)["long_prefill"][1].verdict == "PASS"
    # another capture level scored other positions: what both have is compared
    part = _short_loss(tmp_path, "part", rng, truth, tail=200)
    assert qrule.since(ref, old, part, 200)["long_prefill"][0]["tokens"] == 200 * 96


def test_an_anchor_whose_records_changed_is_refused(tmp_path, monkeypatch):
    from yunshu_verify import quality

    rng, _, truth = _world(4, convs=2)
    d = _short_loss(tmp_path, "anchor", rng, truth)
    entry = dict(name="x", commit="c", corpus="k", records="anchor", digest=qrule.digest(d))  # fmt: skip
    monkeypatch.setattr(quality, "ROOT", tmp_path)
    monkeypatch.setattr(quality, "ANCHORS", tmp_path / "anchors.json")
    (tmp_path / "anchors.json").write_text(json.dumps({"m": entry}))
    ctx = SimpleNamespace(model=Path("/x/m"), corpus_sha="k")
    assert quality.anchor_of(ctx, qrule) == (entry, d)
    f = next(d.glob("*/id/*/*.npz"))
    with np.load(f) as z:
        rec = {k: z[k] for k in z.files}
    np.savez(f, **{**rec, "lp": rec["lp"] * 1.01})
    assert "changed" in quality.anchor_of(ctx, qrule)
    f.unlink()
    assert "no long-term anchor" in quality.anchor_of(
        SimpleNamespace(model=Path("/x/other"), corpus_sha="k"), qrule
    )


def test_the_committed_anchor_names_the_corpus_the_gate_uses():
    doc = json.loads((ROOT / "scripts/data/quality_anchor.json").read_text())
    _, sha = qplan.corpus()
    assert {e["corpus"] for e in doc.values()} == {sha}
    assert qjudge.TEXT_STRIDE > 65536 // 256


def test_short_calibration_never_uses_changed_weights_as_sound_arms(monkeypatch):
    from types import SimpleNamespace

    from yunshu_verify import quality, quality_short

    seen = []

    class PlannedError(Exception):
        pass

    def capture(ctx, arms):
        seen.extend(arms)
        raise PlannedError

    monkeypatch.setattr(quality_short, "modules", lambda: (None, None))
    monkeypatch.setattr(quality_short, "ensure", capture)
    base = quality.ArmSpec("base", SimpleNamespace(key="base"), env={"shared": "value"})
    with pytest.raises(PlannedError):
        quality_short.calibrate(SimpleNamespace(), object(), base)
    assert len(seen) == 5
    assert seen[0] is base and seen[1].suffix == ".again"
    assert all(s.mode.startswith("n-rms=") for s in seen[2:])
    assert all(s.env == base.env for s in seen)
