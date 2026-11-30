"""copy_census: the reason classification and trace parsing mirror CopyDrafter.draft's gates in order."""

import importlib.util
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "scripts/research"
sys.path.insert(0, str(R))
spec = importlib.util.spec_from_file_location("copy_census", R / "copy_census.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def rec(**kw):
    base = dict(
        kind="round",
        run_len=0,
        copyable=True,
        width=6,
        silent_before=0,
        last_match=0,
        gain=7.0,
        tpr=3.0,
        min_match=12,
        confident=24,
    )
    base.update(kw)
    return base


def test_reason_order():
    r = m.reason
    assert r(rec(run_len=5), 12, 24) == "proposed"
    assert r(rec(copyable=False), 12, 24) == "not_copyable"
    assert r(rec(width=1), 12, 24) == "width"
    assert r(rec(silent_before=2, last_match=30), 12, 24) == "silent_backoff"
    assert r(rec(last_match=0), 12, 24) == "no_match"
    assert r(rec(last_match=8), 12, 24) == "match_below_min"
    assert r(rec(last_match=15, gain=2.0), 12, 24) == "gain_below_model"
    assert r(rec(last_match=30, gain=2.0), 12, 24) == "other"


def test_parse_and_summarize():
    text = (
        "x\n"
        + m.PREFIX
        + json.dumps(rec(last_match=30, run_len=6))
        + "\n"
        + m.PREFIX
        + json.dumps(rec(last_match=3))
        + "\n"
    )
    s = m.summarize(m.parse(text))
    assert s["rounds"] == 2 and s["reasons"] == {"proposed": 1, "match_below_min": 1}
    assert s["share_match_ge"]["12"] == 0.5


def test_copy_sim_replays_a_copy():
    spec2 = importlib.util.spec_from_file_location("copy_sim", R / "copy_sim.py")
    sim = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(sim)
    prompt = [(i * 37) % 997 + 5 for i in range(300)]
    gen = prompt[40:140]  # the reply copies a stretch of the prompt
    cfg = sim.CopyConfig(min_match=6, confident_match=12)
    res = sim.simulate(prompt, gen, cfg, 7, 3.0, 47.5, ([2, 8], [40.0, 51.0]))
    plain = sim.simulate(
        prompt,
        gen,
        sim.CopyConfig(min_match=10_000 % 60 + 60),
        7,
        3.0,
        47.5,
        ([2, 8], [40.0, 51.0]),
    )
    assert res["tokens"] == 100 and res["copy_rounds"] > 5
    assert res["rounds"] < plain["rounds"]
