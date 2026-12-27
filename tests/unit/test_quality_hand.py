"""The handover cell of the quality gate (scripts/kldcap/qhand.py, yunshu_verify/quality_hand.py): what it asks, when its capture fails, and what it sees."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from kldcap import metrics, qhand, qhandover, qplan  # noqa: E402

from yunshu_verify import diffrun, quality_hand  # noqa: E402

K = 32


class Words:
    """One token per word: every cut is a stable one."""

    def __init__(self):
        self.ids, self.words = {}, []

    def encode(self, text, add_special_tokens=False):
        out = []
        for w in text.split(" "):
            if w not in self.ids:
                self.ids[w] = len(self.words)
                self.words.append(w)
            out.append(self.ids[w])
        return out

    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)


def _plan(n=4000):
    text = " ".join(f"w{i * 7919 % 1009}" for i in range(n))
    rows = [dict(id="long-0", group="long", text=text), dict(id="p", group="prose", text="a b")]  # fmt: skip
    return qhand.phases(Words(), rows)


def test_every_request_continues_what_the_one_before_it_computed():
    cold, serve, adopt, disk = _plan()
    assert [g.name for g in cold.groups] == ["handcold"]
    assert cold.settings["YUNSHU_APC_MEMORY_GB"] == "0"
    for seed, pair in zip(serve.groups[::2], serve.groups[1::2], strict=True):
        first = seed.reqs[0]
        assert pair.concurrent and len(pair.reqs) == 2
        for r in pair.reqs:
            assert r.ids[: first.prompt_len] == first.ids and r.ids != first.ids
            assert qhand.shared(r) == first.prompt_len
    for turn, following in zip(adopt.groups[::2], adopt.groups[1::2], strict=True):
        t, n = turn.reqs[0], following.reqs[0]
        # the next turn holds the last prompt and the reply that was forced
        assert n.ids[: t.prompt_len + qhand.REPLY] == t.ids + t.forced[: qhand.REPLY]
        assert n.record_prefill and len(t.forced) == qhand.REPLY + 1
    # the files of the first turns, not of the next ones: killed, same home, no fresh one
    assert not adopt.graceful and adopt.settle > 0 and not disk.fresh
    for g, turn in zip(disk.groups, adopt.groups[::2], strict=True):
        assert g.reqs[0].ids[: turn.reqs[0].prompt_len] == turn.reqs[0].ids
        assert qhand.shared(g.reqs[0]) == turn.reqs[0].prompt_len
    # a long checkpoint does not fit the memory of the first phase, and does fit that of the second
    assert float(serve.settings["YUNSHU_APC_MEMORY_GB"]) < 0.5
    assert float(adopt.settings["YUNSHU_APC_MEMORY_GB"]) >= 8
    wids = [r.wid for p in (serve, adopt, disk) for g in p.groups for r in g.reqs]
    assert len(set(wids)) == len(wids)


def _tree(tmp_path, *counters) -> Path:
    f = tmp_path / "python" / "yunshu_engine" / "apc_manager.py"
    f.parent.mkdir(parents=True)
    f.write_text("".join(f'_engagement.count("{c}")\n' for c in counters))
    return tmp_path


def _cells(cached=1000):
    return {
        f"{g}{i}": dict(kind=g, cached=cached, shared=1000)
        for g in ("handserve", "handadopt", "handdisk")
        for i in range(4)
    }


def _ran(serve=1, adopt=1):
    return {
        "handserve": {"counters": {"apc_lookup_served_inflight": serve}},
        "handadopt": {"counters": {"apc_lookup_adopted": adopt}},
    }


def test_a_way_the_code_has_and_no_request_took_fails_the_capture(tmp_path):
    """12-24: the busy cell passed the defective SPEC-67 commit with both counters at 0."""
    both = _tree(tmp_path / "both", *qhand.WAYS)
    qhand.entered(both, _ran(), _cells())
    with pytest.raises(RuntimeError, match="served_inflight in handserve"):
        qhand.entered(both, _ran(serve=0), _cells())
    with pytest.raises(RuntimeError, match="adopted in handadopt"):
        qhand.entered(both, _ran(adopt=0), _cells())
    with pytest.raises(RuntimeError):
        qhand.entered(both, {}, _cells())
    # an older tree has neither way: nothing to take
    qhand.entered(_tree(tmp_path / "older"), {}, _cells())
    with pytest.raises(RuntimeError, match="from the cache"):
        qhand.entered(both, _ran(), _cells(cached=64))


def test_a_takeover_no_request_could_take_is_said_and_the_rest_is_judged(tmp_path):
    """12-27, Qwen3.8-27B: its checkpoints have the room of their own prompt, so none is taken over in place, and both arms were refused.
    The old rule set the 4 ``handadopt`` cells of the plan against 2 declines and could not say which request was which, so it raised on a cell that had explained every
    refusal; both numbers come from the same hook in the same run now."""
    both = _tree(tmp_path, *qhand.WAYS)
    assert qhand.entered(both, _ran(), _cells()) == ""

    def ran(*reasons, serve=1, attempts=None):
        got = _ran(serve=serve, adopt=0)
        c = got["handadopt"]["counters"]
        for r in reasons:
            c[r] = c.get(r, 0) + 1
        c[qhand.ATTEMPTED] = len(reasons) if attempts is None else attempts
        return got

    four = ran(qhand.TOO_SMALL, qhand.TOO_SMALL, qhand.NO_ENTRY, qhand.FRESH_TIP)
    said = qhand.entered(both, four, _cells())
    assert "all 4 lookups" in said and "less room than the next prompt" in said
    assert "fresh tip" in said and "no checkpoint of that length" in said
    # a refusal the tool cannot name (the engine's own queue, a replaced entry): the way may be broken, so the cell fails
    with pytest.raises(RuntimeError, match="adopted in handadopt"):
        qhand.entered(both, ran(qhand.TOO_SMALL, attempts=5), _cells())
    # nothing found a checkpoint, so the cell never proved the checkpoints exist
    with pytest.raises(RuntimeError, match="adopted in handadopt"):
        qhand.entered(both, ran(qhand.NO_ENTRY, qhand.NO_ENTRY), _cells())
    # the hooks were not installed at all
    with pytest.raises(RuntimeError, match="adopted in handadopt"):
        qhand.entered(both, _ran(adopt=0), _cells())
    with pytest.raises(RuntimeError, match="served_inflight in handserve"):
        qhand.entered(both, ran(qhand.TOO_SMALL, serve=0), _cells())
    with pytest.raises(RuntimeError, match="from the cache"):
        qhand.entered(both, ran(qhand.TOO_SMALL), _cells(cached=64))
    assert qhand.refusals(four) == (4, 4) and qhand.refusals({}) == (0, 0)


def test_a_candidate_that_lost_the_takeover_is_no_pass():
    doc = dict(self=dict(base={}, cand={}), adopted=dict(base=2, cand=0))
    assert "the candidate never" in quality_hand.reasons(doc, "change")[0]
    for took in (dict(base=0, cand=0), dict(base=0, cand=2), dict(base=2, cand=1)):
        assert quality_hand.reasons(doc | dict(adopted=took), "change") == []
        said = "NOT REACHED" in "\n".join(quality_hand.lines(doc | dict(adopted=took)))
        assert said == (not any(took.values()))


def _records(rng, lg, nxt, at, noise):
    x = lg[at] + rng.normal(0, noise, (len(at), lg.shape[1]))
    lp = x - np.log(np.exp(x).sum(-1, keepdims=True))
    ids = np.argsort(-lp, axis=-1, kind="stable")[:, :K].astype(np.int32)
    return dict(
        pos=at.astype(np.int32),
        ids=ids,
        lp=np.take_along_axis(lp, ids, -1).astype(np.float32),
        next_lp=lp[np.arange(len(at)), nxt[at]].astype(np.float32),
        tokens=nxt[at].astype(np.int32),
        width=np.ones(len(at), np.int8),
    )


def _arm(root, rng, truth, wrong=()):
    for wid, (lg, nxt) in truth.items():
        n = len(nxt)
        spans = {"hand_cold": [(0, n)]}
        for p in qhand.PATHS:
            spans[p] = [(1500 + 100 * k, 1900 + 100 * k) for k in range(4)]
        for p, cuts in spans.items():
            d = root / "J" / "id" / p
            d.mkdir(parents=True, exist_ok=True)
            for k, (a, b) in enumerate(cuts):
                name = wid if p == "hand_cold" else f"{wid}@x{k}"
                noise = 1.2 if p in wrong else 0.05
                np.savez(d / f"{name}.npz", **_records(rng, lg, nxt, np.arange(a, b), noise))  # fmt: skip
    return root


def test_state_another_owner_changed_fails_that_path_against_the_base_and_the_cold_run(
    tmp_path,
):
    rng = np.random.default_rng(3)
    truth, ref = {}, {}
    for w in ("long-0", "long-1"):
        lg = rng.normal(size=(2400, 200)) * 2.0
        lg[np.arange(2400), rng.integers(0, 200, 2400)] += 7
        truth[w] = (lg, rng.integers(0, 200, 2400))
        r = _records(rng, *truth[w], np.arange(2400), 0.0)
        ref[w] = metrics.Window(r["ids"], r["lp"], r["next_lp"], r["tokens"])
    good = _arm(tmp_path / "good", rng, truth)
    also = _arm(tmp_path / "also", rng, truth)
    bad = _arm(tmp_path / "bad", rng, truth, wrong=("hand_serve", "hand_disk_prefill"))
    assert {j.verdict for _, j in qhandover.against(ref, good, also, 200).values()} == {
        "PASS"
    }
    assert {j.verdict for _, j in qhandover.alone(ref, good, 200).values()} == {"PASS"}
    got = {p: j.verdict for p, (_, j) in qhandover.against(ref, good, bad, 200).items()}
    assert got["hand_serve"] == got["hand_disk_prefill"] == "FAIL"
    assert got["hand_adopt"] == "PASS"
    self = {p: j.verdict for p, (_, j) in qhandover.alone(ref, bad, 200).items()}
    assert self["hand_serve:cold"] == self["hand_disk_prefill:cold"] == "FAIL"


def test_two_ruined_replies_of_eight_are_a_fail_and_not_a_wide_error(
    tmp_path, monkeypatch
):
    """12-24, 63075909e: 4.00 and 3.00 nats in two replies, and the rule of the other paths said INCONCLUSIVE."""
    rng = np.random.default_rng(3)
    truth, ref = {}, {}
    for w in ("long-0", "long-1"):
        lg = rng.normal(size=(2400, 200)) * 2.0
        lg[np.arange(2400), rng.integers(0, 200, 2400)] += 7
        truth[w] = (lg, rng.integers(0, 200, 2400))
        r = _records(rng, *truth[w], np.arange(2400), 0.0)
        ref[w] = metrics.Window(r["ids"], r["lp"], r["next_lp"], r["tokens"])
    good, bad = (_arm(tmp_path / n, rng, truth) for n in ("good", "bad"))
    for name in ("long-1@x0", "long-1@x2"):
        f = bad / "J" / "id" / "hand_serve" / f"{name}.npz"
        rec = dict(np.load(f))
        rec["lp"] = rec["lp"][:, ::-1]
        np.savez(f, **rec)
    cmp, judged = qhandover.against(ref, good, bad, 200)["hand_serve"]
    assert judged.verdict == "FAIL" and "long-1@x0" in judged.reason
    assert set(qhandover.broken(ref, bad, "hand_serve")) == {"long-1@x0", "long-1@x2"}
    assert qhandover.broken(ref, good, "hand_serve") == {}
    # how often the rule is wrong is counted over sound arms: 2 windows, 4 replies each, 5 paths
    monkeypatch.setattr(quality_hand, "beside", lambda d: d)
    assert quality_hand.false_alarms(ref, [good]) == (40, [])
    n, named = quality_hand.false_alarms(ref, [good, bad])
    assert n == 80 and len(named) == 2 and "hand_serve long-1@x0" in named[0]
    # the base has it too: not the candidate's fault there, and visible against its own cold run
    both = qhandover.against(ref, bad, bad, 200)["hand_serve"][1]
    assert both.verdict == "PASS"
    assert qhandover.alone(ref, bad, 200)["hand_serve:cold"][1].verdict == "FAIL"


def test_a_change_of_the_cell_takes_new_captures_and_a_plan_of_the_other_paths_does_not(
    tmp_path, monkeypatch
):
    before = qhand.beside(Path("/q/abc.ran"))
    assert before.name == f"abc.hand-{qhand.sha()}"
    monkeypatch.setattr(qplan, "SPEC_WIDTHS", (2, 3))
    assert qhand.beside(Path("/q/abc")) == before
    changed = tmp_path / "qhand.py"
    changed.write_text(Path(qhand.__file__).read_text() + "\n# another method\n")
    monkeypatch.setattr(qhand, "__file__", str(changed))
    assert qhand.beside(Path("/q/abc")) != before


def test_the_report_names_the_ways_each_cell_took_and_those_none_did(tmp_path):
    """A green cell that never reached the code must be visible (lead, 12-24)."""
    tree = _tree(tmp_path / "tree", "apc_lookup_adopted", "apc_lookup_served_inflight")
    arm = tmp_path / "arm" / "J"
    arm.mkdir(parents=True)
    file = "yunshu_engine/apc_manager.py"
    ran = {
        "load": {"lines": {file: [1]}, "counters": {"warmup": 3}},
        "handadopt": {"lines": {file: [1]}, "counters": {"apc_lookup_adopted": 4}},
        "handserve": {"lines": {file: [2]}, "counters": {}},
    }
    (arm / "_ran.json").write_text(json.dumps(ran))
    out = "\n".join(diffrun.ways([arm.parent], tree))
    assert "handadopt    apc_lookup_adopted=4" in out and "handserve    none" in out
    assert "NOT ENTERED" in out and "apc_lookup_served_inflight" in out.split("NOT ENTERED")[1]  # fmt: skip
    assert "warmup" not in out
    assert "not recorded" in diffrun.ways([tmp_path / "nothing"], tree)[0]


def test_a_defect_of_the_candidate_alone_is_named_and_a_release_asks_for_all():
    def row(verdict):
        return dict(verdict=verdict, reason="why", cmp={}, judged={})

    doc = SimpleNamespace(self=dict(base={"p:cold": row("PASS")}, cand={"p:cold": row("FAIL")}))  # fmt: skip
    took = dict(base=2, cand=2)
    got = quality_hand.reasons(dict(self=doc.self, adopted=took), "change")
    assert len(got) == 1 and "behind a handover" in got[0]
    doc.self["base"]["p:cold"] = row("FAIL")
    assert quality_hand.reasons(dict(self=doc.self, adopted=took), "change") == []
    assert quality_hand.reasons(dict(self=doc.self, adopted=took), "release")
