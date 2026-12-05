"""A model whose prefix cache cannot hold a warm prompt (catalog ``apc_warm_na``, GLM-5.3 on expert streaming) gets its warm cells refused at plan time,
with the reason, instead of a GPU job that ends INCONCLUSIVE on cached_tokens=0; and the digest queue is found without --root."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from tests.support.verify_ab_support import BASE_SCRIPT, repo, run_ab, stage  # noqa: E402,F401,F811
from yunshu_verify import digest, session  # noqa: E402
from yunshu_verify import pairedspeed as ps
from yunshu_verify.sources.models import load_catalog  # noqa: E402

WORKLOADS = [
    {"kind": "decode", "size": 0, "max_pairs": 4, "tag": "prose"},
    {"kind": "ttft_cold", "size": 1024, "max_pairs": 4},
    {"kind": "ttft_warm", "size": 1024, "max_pairs": 4},
    {"kind": "ttft_prefix", "size": 8192, "max_pairs": 4},
    {"kind": "conc_decode", "size": 8192, "max_pairs": 4, "tag": "2"},
    {"kind": "decode_ctx", "size": 32768, "max_pairs": 4},
]


def test_split_warm_drops_only_the_cache_dependent_cells_and_names_the_reason():
    keep, na = ps.split_warm(WORKLOADS, "cache too small")
    assert [w["kind"] for w in keep] == ["decode", "ttft_cold"]
    assert set(na) == {
        "ttft_warm@1k",
        "ttft_prefix@8k",
        "conc_decode:2",
        "decode_ctx@32k",
    } and set(na.values()) == {"cache too small"}
    # an undeclared model keeps every cell: a cache that stops holding prompts is a failure there
    assert ps.split_warm(WORKLOADS, None) == (WORKLOADS, {})


def test_glm_5_3_declares_it_and_no_other_catalog_row_does():
    rows = {r["id"]: r for r in load_catalog()}
    assert "expert streaming" in rows["glm-5.3"]["apc_warm_na"]
    assert [i for i, r in rows.items() if r.get("apc_warm_na")] == ["glm-5.3"]


def test_the_conc_stage_of_such_a_model_is_not_applicable_at_plan_time(
    tmp_path, repo, monkeypatch
):  # noqa: F811
    real = session.catalog_entry
    monkeypatch.setattr(
        session,
        "catalog_entry",
        lambda m: {**real(m), "apc_warm_na": "the cache cannot hold a warm prompt"},
    )
    monkeypatch.setattr("yunshu_verify.abrun.catalog_entry", session.catalog_entry)
    code, v, gq, _ = run_ab(tmp_path, repo, monkeypatch, BASE_SCRIPT, suite="conc")
    st = stage(v, "conc")
    assert (
        st["status"] == "N/A"
        and "warm prompt" in st["reasons"][0]
        and st["numbers"]["not_applicable"]
    )
    assert gq.submits == [], (
        "no GPU job may be queued for a stage that cannot be measured"
    )


def test_digest_unread_without_root_finds_the_queues_under_the_default_root(
    tmp_path, monkeypatch, capsys
):
    q = tmp_path / "ab" / "digests"
    q.mkdir(parents=True)
    (q / "UNREAD.jsonl").write_text(
        json.dumps(
            {
                "event": "unread",
                "id": "r1",
                "ts": 1,
                "severity": 2,
                "title": "t",
                "path": "p",
            }
        )
        + "\n"
    )
    monkeypatch.setenv("YUNSHU_VERIFY_RESULTS", str(tmp_path))
    assert digest.main(["unread"]) == 0
    out = capsys.readouterr().out
    assert "r1" in out and str(tmp_path / "ab") in out
    assert digest.main(["read", "r1"]) == 0 and digest.main(["unread"]) == 0
    assert "no unread digest (searched:" in capsys.readouterr().out
    assert digest.main(["read", "nope"]) == 1


def test_an_alternating_run_gets_a_larger_decode_cap_so_it_has_the_statistical_power_of_a_resident_one(
    tmp_path, repo, monkeypatch
):  # noqa: F811
    """fv2-negctrl4-4pct-fn: Flash-Next cannot keep two copies resident, so arms alternate per residency (6 samples a swap): the 60-sample cap was 10 groups
    (MDE 2-4%, two decode cells undecided) where the 27B run had 48-52 pairs. The alternating run's cap and budget are larger."""
    from yunshu_verify import abrun

    monkeypatch.setattr(abrun.Runner, "resident", lambda self: False)
    _, v, gq, _ = run_ab(
        tmp_path / "alt", repo, monkeypatch, BASE_SCRIPT, suite="speed", ctx="1024"
    )
    dec = [w for w in gq.submits[0]["spec"]["workloads"] if w["kind"] == "decode"]
    assert (
        dec
        and all(w["max_pairs"] == ps.DECODE_PAIRS_ALT for w in dec)
        and gq.submits[0]["spec"]["budget_s"] >= ps.BUDGET_ALTERNATING_S
    )
    monkeypatch.setattr(abrun.Runner, "resident", lambda self: True)
    _, v, gq, _ = run_ab(
        tmp_path / "res", repo, monkeypatch, BASE_SCRIPT, suite="speed", ctx="1024"
    )
    assert all(
        w["max_pairs"] == 60
        for w in gq.submits[0]["spec"]["workloads"]
        if w["kind"] == "decode"
    )
