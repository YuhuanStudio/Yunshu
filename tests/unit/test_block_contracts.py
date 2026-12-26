"""MS-138: the per-block performance contract: row building, the exact dispatch budget, the stored file's structure (T0, no GPU, no model)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from yunshu_verify.refequiv import contracts as ct
from yunshu_verify.sources.models import load_catalog

TRACE = "qmv\t1,1,1\t1,1,1\tG\t1\t2\t0\nsdpa\t1,1,1\t1,1,1\tG\t1\t2\t0\nqmv\t1,1,1\t1,1,1\tG\t1\t2\t0\n"
# 1 us, 2 us, 1 us at 540 GB/s, floored to 3 us each
BYTES = "540000\t0\t2\t1:540000\n1080000\t0\t2\t2:1080000\n540000\t0\t2\t1:540000\n"
CBS = "0\t1\t0\t10\n1\t2\t10\t30\n2\t3\t30\t40\n"
FILE = Path(__file__).resolve().parents[2] / "docs" / "reports" / "BLOCK_CONTRACTS.json"


def ready(trace=TRACE, cbs=CBS):
    r = {"mode": "mtp", "ctx": 1024}
    for w in ("decode", "prefill"):
        r |= {f"{w}_trace": trace, f"{w}_bytes": BYTES, f"{w}_cbs": cbs}
    return r


def test_a_row_counts_dispatches_bytes_gpu_time_and_the_roofline_share():
    row = ct.row_from_ready(ready())
    d = row["decode"]
    assert (
        d["dispatches"] == 3
        and d["bytes"] == 2160000
        and d["gpu_us"] == 40.0
        and d["unfinished"] == 0
    )
    # 3 dispatches at the 3 us launch floor, 9 us of 40
    assert d["predicted_us"] == 9.0 and d["roofline_pct"] == 22.5


def test_a_missing_dump_fails_closed():
    r = ready()
    r["decode_bytes"] = ""
    with pytest.raises(RuntimeError, match="decode_bytes"):
        ct.row_from_ready(r)


def test_one_more_dispatch_than_the_budget_fails_and_the_baseline_itself_holds():
    base = ct.row_from_ready(ready())
    c = ct.baseline(base, "abc")
    assert ct.check(c, base) == []
    worse = copy.deepcopy(base)
    worse["decode"]["dispatches"] += 1
    assert any("decode dispatches 4 > budget 3" in w for w in ct.check(c, worse))
    worse = copy.deepcopy(base)
    worse["prefill"]["dispatches"] += 1
    assert any("prefill dispatches" in w for w in ct.check(c, worse))


def test_gpu_time_and_bytes_carry_a_tolerance_but_not_unbounded():
    base = ct.row_from_ready(ready())
    c = ct.baseline(base, "abc")
    ok = copy.deepcopy(base)
    ok["decode"]["gpu_us"] *= 1.05
    ok["decode"]["bytes"] = int(ok["decode"]["bytes"] * 1.04)
    assert ct.check(c, ok) == []
    slow = copy.deepcopy(base)
    slow["decode"]["gpu_us"] *= 1.2
    assert any("GPU" in w for w in ct.check(c, slow))
    fat = copy.deepcopy(base)
    fat["decode"]["bytes"] *= 2
    assert any("bound bytes" in w for w in ct.check(c, fat))


def test_an_unfinished_command_buffer_is_a_failure_not_a_fast_round():
    base = ct.row_from_ready(ready())
    c = ct.baseline(base, "abc")
    bad = copy.deepcopy(base)
    bad["decode"]["unfinished"] = 2
    assert any("never finished" in w for w in ct.check(c, bad))


def test_the_stored_file_is_well_formed_and_names_catalog_models():
    doc = (
        json.loads(FILE.read_text())
        if FILE.exists()
        else {"schema": ct.SCHEMA, "rows": {}}
    )
    assert ct.problems(doc) == []
    ids = {e["id"] for e in load_catalog()}
    assert {m for m, _ in ct.ROWS} <= ids
    for k in doc["rows"]:
        assert k.split(":")[0] in ids


def test_a_budget_below_its_own_measurement_is_a_file_fault():
    c = ct.baseline(ct.row_from_ready(ready()), "abc")
    c["budget"]["decode_dispatches"] = 1
    assert any(
        "below its own measurement" in p
        for p in ct.problems({"schema": ct.SCHEMA, "rows": {"m:mtp": c}})
    )


def test_harvest_baselines_the_file_from_captures_without_submitting(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from yunshu_verify import cli_refequiv as cr

    row = ct.row_from_ready(ready())
    out = tmp_path / "res" / "contracts" / "abcdef12"
    out.mkdir(parents=True)
    (out / "llama-3.1-8b-instruct-4bit-plain.json").write_text(json.dumps(row))
    monkeypatch.setattr(cr, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        cr.abrun,
        "resolve_arm",
        lambda *a, **k: SimpleNamespace(
            path=tmp_path, python=None, commit="abcdef1234567890"
        ),
    )
    monkeypatch.setattr(cr.target, "preflight_tree", lambda *a, **k: None)
    monkeypatch.setattr(cr.queue, "TREE", tmp_path)
    (tmp_path / "docs" / "reports").mkdir(parents=True)
    a = SimpleNamespace(
        model=["llama-3.1-8b-instruct-4bit"],
        tree="x",
        write=True,
        harvest=True,
        priority=-1,
        models_dir=None,
        results=str(tmp_path / "res"),
    )
    monkeypatch.setattr(
        cr,
        "Gpuq",
        lambda: SimpleNamespace(
            submit=lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("a harvest submits nothing")
            )
        ),
    )
    assert cr.cmd_contracts(a) == 0
    doc = json.loads(
        (tmp_path / "docs" / "reports" / "BLOCK_CONTRACTS.json").read_text()
    )
    assert (
        ct.problems(doc) == []
        and doc["rows"]["llama-3.1-8b-instruct-4bit:plain"]["commit"]
        == "abcdef1234567890"
    )
    a.write = False
    assert cr.cmd_contracts(a) == 0  # the same capture holds against its own baseline


def test_a_moe_decode_row_prices_only_the_routed_experts_and_prefill_stays_as_bound(
    tmp_path,
):
    trace = "custom_kernel_qa_expert_gateup_x\t1,1,1\t1,1,1\tG\t1\t2\t0\n"
    big = "540000000000\t0\t1\t1:540000000000\n"  # 1 s of bytes at 540 GB/s
    cbs = "0\t1\t0\t1000000\n"
    r = {"mode": "mtp", "ctx": 1024}
    for w in ("decode", "prefill"):
        r |= {f"{w}_trace": trace, f"{w}_bytes": big, f"{w}_cbs": cbs}
    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"num_experts": 512, "num_experts_per_tok": 10}})
    )
    assert (
        ct.moe_shape(tmp_path) == (512, 10) and ct.moe_shape(tmp_path / "none") is None
    )
    row = ct.row_from_ready(r, ct.moe_shape(tmp_path))
    d, p = row["decode"], row["prefill"]
    assert (
        d["bytes_all_experts"] == 540_000_000_000
        and d["bytes"] == int(540e9 * 20 / 512)
        and d["routed_fraction"] == pytest.approx(0.0391, abs=1e-4)
    )
    assert (
        d["roofline_pct"] < 5
        and p["bytes"] == 540_000_000_000
        and "routed_fraction" not in p
    )
