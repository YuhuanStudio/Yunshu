"""The per-block contract as a nightly / pre-merge cell: captures complete, attribution mismatches are errors, noise-sized tolerance, the gate stage. T0."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from tests.unit.test_block_capture import ATTN_LAYER, GDN_LAYER, TAIL, cell_ready
from yunshu_verify import blocksrun as br
from yunshu_verify import gate
from yunshu_verify.refequiv import blocks as bk

NAMES = GDN_LAYER + ATTN_LAYER + TAIL  # 1 gdn + 1 attention layer
CFG = {
    "text_config": {
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "mtp_num_hidden_layers": 1,
    }
}
MODEL = "m"


@pytest.fixture
def env(tmp_path, monkeypatch):
    """One planned model ``m`` (cells mtp-1024) with a config, a result root and an empty contract file."""
    monkeypatch.setattr(bk, "PLANS", {MODEL: (("off", 1024, 1),)})
    monkeypatch.setattr(bk, "FILE", tmp_path / "contract.json")
    monkeypatch.setattr(bk, "DOC", tmp_path / "doc.md")
    mdir = tmp_path / "ckpt"
    mdir.mkdir()
    (mdir / "config.json").write_text(json.dumps(CFG))
    monkeypatch.setattr(br, "model_dir", lambda mid, models_dir: mdir)
    return tmp_path


def put(root, commit, ready, rep=0):
    d = br.capture_root(root / "res", commit, rep) / MODEL
    d.mkdir(parents=True, exist_ok=True)
    c = ready["cell"]
    (d / f"{c['mode']}-{c['ctx']}.json").write_text(json.dumps(ready))


def off_ready(names=NAMES, us=10.0):
    return cell_ready(names, mode="off", us=us)


def test_expected_layers_come_from_the_checkpoint_config_and_mtp_adds_its_head():
    assert bk.expected_layers(CFG, "off", "decode") == {"attention": 1, "gdn": 1}
    assert bk.expected_layers(CFG, "mtp", "decode") == {"attention": 2, "gdn": 1}
    assert bk.expected_layers(CFG, "mtp", "prefill") == {"attention": 1, "gdn": 1}
    assert bk.expected_layers({"num_hidden_layers": 3}, "off", "decode") == {
        "attention": 3,
        "gdn": 0,
    }  # a dense checkpoint


def test_a_layer_count_that_is_not_the_checkpoints_is_an_error_not_a_pass():
    assert bk.row_from_ready(off_ready(), cfg=CFG)["decode"]["layers"] == {
        "attention": 1,
        "gdn": 1,
    }
    # a mixer kernel the attribution does not know folds the layer into its neighbour: 1 layer found, the checkpoint has 2
    renamed = [
        n.replace("ragged_attn", "newfangled")
        .replace("attn_qk_norm_rope", "newfangled2")
        .replace("attn_gate", "newfangled3")
        for n in NAMES
    ]
    with pytest.raises(ValueError, match="attributed layers"):
        bk.row_from_ready(off_ready(renamed), cfg=CFG)


def test_a_phase_the_model_does_not_attribute_is_left_out_of_the_row_and_the_contract():
    assert (
        bk.phases("qwen3.8-flash-next-oq2.5e-mtp") == ("decode",)
        and bk.phases("qwen3.8-27b-oq4e-mtp") == bk.ALL_PHASES
    )
    row = bk.row_from_ready(off_ready(), phase_names=("decode",))
    assert "prefill" not in row and "prefill" not in bk.baseline(row, "abc")
    c = bk.baseline(bk.row_from_ready(off_ready()), "abc")
    assert any(
        "prefill: not captured" in w for w in bk.check(c, row)
    )  # a contract phase the capture lacks is a failure


def test_the_stored_contract_has_the_phases_the_plan_attributes():
    for k, row in bk.load()["rows"].items():
        assert tuple(p for p in bk.ALL_PHASES if p in row) == bk.phases(
            k.split(":")[0]
        ), k


def test_check_fails_closed_on_a_missing_capture_a_missing_contract_row_and_a_regression(
    env,
):
    rc, out = br.check(env / "res", "abcdef12", [MODEL], None)
    assert rc == 2 and "no captures" in out[0]
    (br.capture_root(env / "res", "abcdef12")).mkdir(parents=True)
    rc, out = br.check(env / "res", "abcdef12", [MODEL], None)
    assert rc == 1 and any("NO CAPTURE" in x for x in out)
    put(env, "abcdef12", off_ready())
    rc, out = br.check(env / "res", "abcdef12", [MODEL], None)
    assert rc == 1 and any(
        "NO CONTRACT ROW" in x for x in out
    )  # a planned cell nobody baselined is unchecked, not green
    rc, out = br.check(env / "res", "abcdef12", [MODEL], None, write=True)
    assert rc == 0 and bk.FILE.exists() and bk.DOC.exists()
    rc, out = br.check(env / "res", "abcdef12", [MODEL], None)
    assert rc == 0 and any("holds" in x for x in out)
    put(env, "bbbbbbbb", off_ready(us=40.0))
    rc, out = br.check(env / "res", "bbbbbbbb", [MODEL], None)
    assert rc == 1 and any("REGRESSION" in x for x in out)


def test_check_reports_an_attribution_fault_instead_of_skipping_the_cell(env):
    put(env, "abcdef12", off_ready(["foo", "bar", "baz"]))
    rc, out = br.check(env / "res", "abcdef12", [MODEL], None)
    assert (
        rc == 1
        and any("FAILED" in x for x in out)
        and any("NO CAPTURE" in x for x in out)
    )


def test_check_needs_the_checkpoint_config(env, monkeypatch):
    put(env, "abcdef12", off_ready())
    monkeypatch.setattr(br, "model_dir", lambda mid, models_dir: None)
    rc, out = br.check(env / "res", "abcdef12", [MODEL], None)
    assert rc == 1 and any("config.json" in x for x in out)


def test_noise_is_the_spread_of_two_captures_and_the_tolerance_must_cover_it():
    a, b = (
        bk.row_from_ready(off_ready(us=100.0)),
        bk.row_from_ready(off_ready(us=103.0)),
    )
    rows = bk.noise(a, b)
    assert bk.noise_uncovered(rows) == []
    assert all(r["spread_us"] <= r["a_us"] * 0.05 for r in rows if "fault" not in r)
    far = bk.row_from_ready(off_ready(us=300.0))
    assert any(
        "wider than the tolerance" in w for w in bk.noise_uncovered(bk.noise(a, far))
    )
    g = copy.deepcopy(b)
    g["decode"]["blocks"]["mlp"]["dispatches"] += 1
    assert any(
        "dispatches" in r.get("fault", "") for r in bk.noise(a, g)
    )  # one commit must give one graph


def test_noise_report_compares_repetition_zero_and_one(env):
    put(env, "abcdef12", off_ready(us=100.0))
    put(env, "abcdef12", off_ready(us=102.0), rep=1)
    rc, out = br.noise_report(env / "res", "abcdef12", [MODEL], None)
    assert rc == 0 and any("spread" in x for x in out)
    put(env, "abcdef12", off_ready(us=400.0), rep=1)
    rc, out = br.noise_report(env / "res", "abcdef12", [MODEL], None)
    assert rc == 1 and any("UNCOVERED" in x for x in out)


def test_capture_keeps_the_cells_a_dead_job_already_wrote(tmp_path, monkeypatch):
    spawned = []

    def fake(tree, model, mode, ctx, nth, logdir, spawn=None):
        spawned.append((mode, ctx))
        return {
            "cell": {"mode": mode, "ctx": ctx},
            "decode_trace": "a\n",
            "prefill_trace": "b\n",
        }

    monkeypatch.setattr(bk, "capture_cell", fake)
    (tmp_path / "off-1024.json").write_text("{}")
    a = SimpleNamespace(
        tree="t", model="m", plan="off:1024:1,off:2048:1", out_dir=tmp_path, fresh=False
    )
    assert bk.capture_main(a) == 0 and spawned == [
        ("off", 2048)
    ]  # the finished cell is kept
    assert not list(tmp_path.glob("*.tmp"))
    a.fresh = True
    spawned.clear()
    assert bk.capture_main(a) == 0 and len(spawned) == 2


def test_run_submits_only_what_is_missing_waits_and_fails_on_a_failed_job(
    env, monkeypatch
):
    put(env, "abcdef12", off_ready())
    bk.FILE.write_text(
        json.dumps(
            {
                "schema": bk.SCHEMA,
                "rows": {
                    f"{MODEL}:off:1024": bk.baseline(
                        bk.row_from_ready(off_ready()), "x"
                    )
                },
            }
        )
    )
    root = env / "res"
    monkeypatch.setattr(br, "submit", lambda *a, **k: ("abcdef12", {MODEL: None}))
    ok, why, where = br.run(
        [MODEL], "main", None, root, 1, g=SimpleNamespace(), log=lambda s: None
    )
    assert ok and why == [] and where.endswith("abcdef12")
    # a job that failed: its reasons are reported even when an older capture of the cell is on disk
    monkeypatch.setattr(br, "submit", lambda *a, **k: ("abcdef12", {MODEL: "j1"}))
    g = SimpleNamespace(wait=lambda jid: SimpleNamespace(state="failed", rc=1))
    ok, why, _ = br.run([MODEL], "main", None, root, 1, g=g, log=lambda s: None)
    assert not ok and any("j1 failed" in w for w in why)


def test_captured_is_every_cell_of_the_plan(env):
    root = br.capture_root(env / "res", "abcdef12")
    assert not br.captured(root, MODEL)
    put(env, "abcdef12", off_ready())
    assert br.captured(root, MODEL)


def test_the_blocks_stage_is_a_verify_only_gate_stage_outside_the_default_set():
    assert "blocks" in gate.GATE_STAGES and "blocks" not in gate.DEFAULT_STAGES
    assert set(br.TIER1) <= set(bk.PLANS)
