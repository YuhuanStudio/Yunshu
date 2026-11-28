"""MS-138: the raw per-block capture job (plan parsing, one worker per cell, the draft-off pin, one gpuq job per model). T0: no GPU, no model."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from yunshu_verify.refequiv import blocks as bk
from yunshu_verify.sources.models import load_catalog


def test_the_plan_parses_and_rejects_an_unknown_mode():
    assert bk.parse_plan("mtp:1024:1,off:32768:8") == [
        ("mtp", 1024, 1),
        ("off", 32768, 8),
    ]
    with pytest.raises(ValueError, match="mode"):
        bk.parse_plan("dflash:1024:1")


def test_every_plan_names_a_catalog_model_and_covers_short_and_long_decode():
    ids = {e["id"] for e in load_catalog()}
    assert set(bk.PLANS) <= ids
    for m, cells in bk.PLANS.items():
        assert (
            min(c for _, c, _ in cells) == 1024 and max(c for _, c, _ in cells) >= 16384
        ), m
        assert all(n > 1 for _, c, n in cells if c > 2048), (
            f"{m}: a long cell must capture a chunk with a non-empty KV"
        )


class FakeWorker:
    seen: list = []

    def __init__(self, tree, model, mode, ctx, log, extra_env=None, prefill_nth=1):
        FakeWorker.seen.append((mode, ctx, dict(extra_env or {}), prefill_nth))
        self.ready = {
            "mode": mode,
            "ctx": ctx,
            "decode_trace": "a\t1,1,1\t1,1,1\tG\t1\t2\t0\n",
            "prefill_trace": "b\t1,1,1\t1,1,1\tG\t1\t2\t0\n",
        }

    def quit(self):
        pass


def test_off_pins_draft_off_on_the_plain_worker_and_every_cell_writes_its_raw_dump(
    tmp_path,
):
    FakeWorker.seen = []
    a = SimpleNamespace(
        tree="t", model="m", plan="mtp:1024:1,off:32768:8", out_dir=tmp_path
    )
    orig = bk.capture_cell
    try:
        bk.capture_cell = lambda tree, model, mode, ctx, nth, logdir, spawn=None: orig(
            tree, model, mode, ctx, nth, logdir, spawn=FakeWorker
        )
        assert bk.capture_main(a) == 0
    finally:
        bk.capture_cell = orig
    (m1, _, e1, _), (m2, c2, e2, n2) = FakeWorker.seen
    assert (
        m1 == "mtp" and "YUNSHU_DRAFT" not in e1 and e1["MLX_MAX_OPS_PER_BUFFER"] == "1"
    )
    assert m2 == "plain" and e2["YUNSHU_DRAFT"] == "off" and (c2, n2) == (32768, 8)
    d = json.loads((tmp_path / "off-32768.json").read_text())
    assert (
        d["cell"] == {"mode": "off", "ctx": 32768, "prefill_nth": 8}
        and (tmp_path / "mtp-1024.json").exists()
    )


def test_a_failed_cell_fails_the_job_but_the_other_cells_still_run(tmp_path):
    def spawn(tree, model, mode, ctx, nth, logdir, spawn=None):
        if ctx == 1024:
            raise RuntimeError("worker died")
        return {"decode_trace": "a", "prefill_trace": "b"}

    orig = bk.capture_cell
    bk.capture_cell = spawn
    try:
        assert (
            bk.capture_main(
                SimpleNamespace(
                    tree="t", model="m", plan="mtp:1024:1,mtp:2048:1", out_dir=tmp_path
                )
            )
            == 1
        )
    finally:
        bk.capture_cell = orig
    assert (tmp_path / "mtp-2048.json").exists() and not (
        tmp_path / "mtp-1024.json"
    ).exists()


def test_blocks_submits_one_job_per_model_at_priority_3(tmp_path, monkeypatch):
    from yunshu_verify import blocksrun as br
    from yunshu_verify import cli_refequiv as cr

    subs = []
    monkeypatch.setattr(
        br.abrun,
        "resolve_arm",
        lambda *a, **k: SimpleNamespace(
            path=tmp_path, python=None, commit="abcdef1234567890"
        ),
    )
    monkeypatch.setattr(br.target, "preflight_tree", lambda *a, **k: None)
    monkeypatch.setattr(br.queue, "TREE", tmp_path)
    monkeypatch.setattr(br.session, "model_dirs", lambda d: [tmp_path])
    monkeypatch.setattr(
        br.session, "catalog_entry", lambda mid: {"dir": mid, "mem_gb": 46}
    )
    for m in bk.PLANS:
        (tmp_path / m).mkdir()
    monkeypatch.setattr(
        br,
        "Gpuq",
        lambda: SimpleNamespace(
            submit=lambda label, argv, **k: subs.append((label, argv, k)) or "j1"
        ),
    )
    a = SimpleNamespace(
        model=None,
        tree="x",
        priority=3,
        models_dir=None,
        results=str(tmp_path / "res"),
        check=False,
        write=False,
        commit=None,
        run=False,
        noise=False,
        rep=0,
        fresh=False,
    )
    assert cr.cmd_blocks(a) == 0
    assert len(subs) == len(bk.PLANS) and all(k["priority"] == 3 for _, _, k in subs)
    assert all(
        "yunshu_verify.refequiv.blocks" in argv and "--plan" in argv
        for _, argv, _ in subs
    )


# ── attribution (synthetic round: 2 layers, a GDN one and an attention one, then the head and the sampler) ──
GDN_LAYER = [
    "rms_loopedbfloat16",
    "lane_qmm_a",
    "lane_qmm_b",
    "gdn_prework",
    "gdn_tree",
    "gdn_norm_gate",
    "lane_qmm_o",
    "vv_Addbfloat16",
    "rms_loopedbfloat16",
    "lane_qmm_gu",
    "CV2ISigmoid_fused",
    "lane_qmm_dn",
    "vv_Addbfloat16",
]
ATTN_LAYER = [
    "rms_loopedbfloat16",
    "lane_qmm_qkv",
    "attn_qk_norm_rope",
    "ragged_attn_tile",
    "ragged_attn_merge",
    "attn_gate",
    "lane_qmm_o",
    "vv_Addbfloat16",
    "rms_loopedbfloat16",
    "lane_qmm_gu",
    "CV2ISigmoid_fused",
    "lane_qmm_dn",
    "vv_Addbfloat16",
]
TAIL = [
    "rms_loopedbfloat16",
    "quantized_verify_qmv_head",
    "argmax_bfloat16",
    "gather_frontint32_int32_int_1",
]


def dump(names, bound=540_000, us=10.0):
    trace = "".join(f"{n}\t1,1,1\t1,1,1\tG\t1\t2\t0\n" for n in names)
    nbytes = "".join(f"{bound}\t0\t2\t1:{bound}\n" for _ in names)
    cbs = "".join(
        f"{i}\t{i + 1}\t{i * 100}\t{i * 100 + us}\n" for i in range(len(names))
    )
    return trace, nbytes, cbs


def test_layers_split_into_mixer_mlp_norm_head_and_sampler_blocks():
    names = GDN_LAYER + ATTN_LAYER + TAIL
    block, info = bk.label_dispatches(names)
    assert info["layers"] == {"attention": 1, "gdn": 1} and info["headless"] == 1
    by = {}
    for n, b in zip(names, block, strict=True):
        by.setdefault(b, []).append(n)
    assert by["gdn"] == [
        "lane_qmm_a",
        "lane_qmm_b",
        "gdn_prework",
        "gdn_tree",
        "gdn_norm_gate",
        "lane_qmm_o",
    ]
    assert by["attention"] == [
        "lane_qmm_qkv",
        "attn_qk_norm_rope",
        "ragged_attn_tile",
        "ragged_attn_merge",
        "attn_gate",
        "lane_qmm_o",
    ]
    assert by["mlp"] == ["lane_qmm_gu", "CV2ISigmoid_fused", "lane_qmm_dn"] * 2
    assert by["head"] == ["quantized_verify_qmv_head"] and by["sampler"] == [
        "argmax_bfloat16",
        "gather_frontint32_int32_int_1",
    ]
    assert (
        len(by["norm_residual"]) == 2 * 4 + 1
    )  # two norms and two residual adds a layer, the final norm


def test_an_expert_kernel_in_the_mlp_makes_it_a_moe_block():
    layer = [
        *ATTN_LAYER[:9],
        "custom_kernel_qa_expert_gateup",
        "custom_kernel_qa_expert_down",
        "vv_Addbfloat16",
    ]
    block, _ = bk.label_dispatches(layer + TAIL)
    assert block[9] == "moe" and block[10] == "moe"


def test_attribute_prices_each_block_and_roofline_is_predicted_over_measured():
    r = bk.attribute(*dump(GDN_LAYER + ATTN_LAYER + TAIL))
    b = r["blocks"]
    assert (
        sum(x["dispatches"] for x in b.values()) == 30
        and r["unfinished"] == 0
        and r["gpu_us"] == 300.0
    )
    assert b["head"]["dispatches"] == 1 and b["head"]["gpu_us"] == 10.0
    assert (
        b["head"]["predicted_us"] == 3.0 and b["head"]["roofline_pct"] == 30.0
    )  # 540 KB is 1 us: the 3 us launch floor prices it
    assert abs(sum(x["share_pct"] for x in b.values()) - 100) < 0.5


def test_a_round_that_does_not_split_into_layers_fails_closed():
    with pytest.raises(ValueError, match="no core kernel"):
        bk.attribute(*dump(["lane_qmm_a", "lane_qmm_b", "rms_loopedbfloat16"]))


def test_an_unfinished_command_buffer_is_counted_not_priced_as_free():
    t, b, c = dump(ATTN_LAYER + TAIL)
    c = (
        c.replace("\t0\t10.0", "\t-1\t-1", 1)
        if False
        else "-1".join([c])
        if False
        else c
    )
    lines = c.splitlines()
    lines[2] = "2\t3\t-1\t-1"
    r = bk.attribute(t, b, "\n".join(lines) + "\n")
    assert r["unfinished"] == 1


# ── the contract: row, check, file, table, harvest ──
def cell_ready(names=GDN_LAYER + ATTN_LAYER + TAIL, mode="mtp", ctx=1024, us=10.0):
    t, b, c = dump(names, us=us)
    r = {"cell": {"mode": mode, "ctx": ctx, "prefill_nth": 1}}
    for w in ("decode", "prefill"):
        r |= {f"{w}_trace": t, f"{w}_bytes": b, f"{w}_cbs": c}
    return r


def test_a_row_holds_against_its_own_baseline_and_flags_the_block_that_regressed():
    import copy

    base = bk.row_from_ready(cell_ready())
    c = bk.baseline(base, "abc12345")
    assert (
        bk.check(c, base) == []
        and bk.problems({"schema": bk.SCHEMA, "rows": {"m:mtp:1024": c}}) == []
    )
    slow = bk.row_from_ready(
        cell_ready(us=24.0)
    )  # every dispatch 2.4x slower: every block flagged
    assert any("decode/mlp: GPU" in w for w in bk.check(c, slow))
    # only the MLP regresses: one more dispatch inside it is flagged as that block, nothing else
    names = GDN_LAYER[:11] + ["extra_kernel"] + GDN_LAYER[11:] + ATTN_LAYER + TAIL
    worse = bk.row_from_ready(cell_ready(names))
    why = bk.check(c, worse)
    assert any("decode/mlp: dispatches 7 > contract 6" in w for w in why) and not any(
        "/attention" in w for w in why
    )
    fat = copy.deepcopy(base)
    fat["decode"]["blocks"]["head"]["bytes"] *= 2
    assert any("decode/head: bound bytes" in w for w in bk.check(c, fat))
    fewer = copy.deepcopy(base)
    fewer["decode"]["layers"] = {"attention": 1, "gdn": 0}
    assert any("layers" in w for w in bk.check(c, fewer))
    unfinished = copy.deepcopy(base)
    unfinished["prefill"]["unfinished"] = 3
    assert any("never finished" in w for w in bk.check(c, unfinished))


def test_a_small_block_moving_on_noise_alone_is_not_flagged_and_an_improvement_is_reported():
    import copy

    base = bk.row_from_ready(cell_ready())
    c = bk.baseline(base, "abc12345")
    ok = copy.deepcopy(base)
    ok["decode"]["blocks"]["head"]["gpu_us"] += 25.0  # within GPU_ABS_US
    assert bk.check(c, ok) == []
    fast = copy.deepcopy(base)
    fast["decode"]["blocks"]["mlp"]["gpu_us"] /= 3
    assert bk.check(c, fast) == [] and any(
        "decode/mlp" in w for w in bk.improvements(c, fast)
    )


def test_moe_decode_rows_price_only_the_routed_experts():
    layer = [
        *ATTN_LAYER[:9],
        "custom_kernel_qa_expert_gateup",
        "custom_kernel_qa_expert_down",
        "vv_Addbfloat16",
    ]
    r = cell_ready(layer + TAIL)
    full = bk.row_from_ready(r)["decode"]["blocks"]["moe"]["bytes"]
    routed = bk.row_from_ready(r, (512, 10))["decode"]["blocks"]["moe"]["bytes"]
    assert (
        full == 2 * 540_000
        and routed == 2 * int(540_000 * 20 / 512)
        and bk.row_from_ready(r, (512, 10))["prefill"]["blocks"]["moe"]["bytes"] == full
    )


def test_the_table_ranks_decode_blocks_by_the_time_the_roofline_does_not_explain():
    doc = {
        "schema": bk.SCHEMA,
        "rows": {
            "m:mtp:1024": bk.baseline(bk.row_from_ready(cell_ready()), "abc12345")
        },
    }
    md = bk.render_table(doc)
    assert (
        "## m:mtp:1024 decode" in md
        and "| gdn |" in md
        and "furthest from the roofline" in md
    )


def test_the_stored_contract_file_is_well_formed_names_catalog_models_and_the_page_is_in_sync():
    doc = bk.load()
    assert bk.problems(doc) == []
    ids = {e["id"] for e in load_catalog()}
    for k in doc["rows"]:
        assert k.split(":")[0] in ids
    if doc["rows"]:
        assert bk.DOC.read_text() == bk.render_table(doc), (
            "BLOCK_ROOFLINE.md is generated: run `yunshu-verify blocks --write`"
        )


def test_harvest_reads_raw_captures_and_reports_a_bad_cell_without_hiding_the_rest(
    tmp_path,
):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "mtp-1024.json").write_text(json.dumps(cell_ready()))
    bad = cell_ready()
    bad["cell"] = {"mode": "off", "ctx": 1024, "prefill_nth": 1}
    bad["decode_trace"] = ""
    (tmp_path / "m" / "off-1024.json").write_text(json.dumps(bad))
    rows, errs = bk.harvest(tmp_path)
    assert list(rows) == ["m:mtp:1024"] and len(errs) == 1 and "decode_trace" in errs[0]


# ── real decode traces (kernel names of the 380f15da captures; hashes stripped): the layer counts are the model's ──
REAL = Path(__file__).resolve().parents[1] / "fixtures" / "blocks" / "decode_names.json"


@pytest.mark.parametrize(
    ("row", "layers", "expect"),
    [
        (
            "qwen2.5-7b",
            {"attention": 28, "gdn": 0},
            {"mlp": 112, "head": 1},
        ),  # 28 layers x (gate/up/silu/down), 1 lm_head
        (
            "27b-off",
            {"attention": 16, "gdn": 48},
            {"mlp": 256},
        ),  # 64 layers, 3 GDN : 1 attention
        (
            "27b-mtp",
            {"attention": 17, "gdn": 48},
            {"mlp": 452},
        ),  # + the MTP draft layer (an attention layer)
        (
            "fn-off",
            {"attention": 12, "gdn": 36},
            {},
        ),  # 48 layers (Flash-Next), every MLP a MoE
    ],
)
def test_real_decode_traces_split_into_the_models_layers(row, layers, expect):
    from collections import Counter

    names = json.loads(REAL.read_text())[row]
    block, info = bk.label_dispatches(names)
    got = Counter(block)
    assert info["layers"] == layers
    assert all(got[b] == n for b, n in expect.items()) and got["other"] == 0
    assert got["head"] >= 1 and got["sampler"] >= 1 and got["embed"] >= 1
    if row == "fn-off":
        assert got["moe"] > 0 and got["mlp"] == 0
