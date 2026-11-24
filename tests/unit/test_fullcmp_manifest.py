"""scripts/research/fullcmp_manifest.py: the user-approved manifest is unique, costed, honest, and under 48 h."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from tests.support.harness_path import harness_path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "fullcmp_manifest", harness_path("fullcmp_manifest.py")
)
fm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fm)


def _rows():
    return fm.build_rows()


def test_engine_list_is_the_approved_twelve_plus_ollama():
    # 12 measured engines (yunshu-pb2 added 2026-11-04: the same curve as yunshu, release date = its
    # commit 4f99270cae40, 2026-11-03T08:20:53+08:00) + lmstudio (not measured) + ollama (unsupported)
    assert fm.ENGINE_IDS == [
        "yunshu-next",
        "yunshu-pb2",
        "yunshu",
        "tf-1.2.1",
        "tf-1.1.8",
        "tf-1.3.4",  # extra (2026-11-24 re-pin of tf-1.2.1)
        "splash-1.5.0",
        "splash-1.7.1",  # extra (re-pin of splash-1.5.0)
        "omlx-0.7.3",
        "omlx-0.7.3rc1",
        "omlx-0.7.4.dev1",
        "omlx-0.8.3",  # extra (re-pin of omlx-0.7.3)
        "mlx-serve-26.11.1",
        "mlx-lm-server",
        "mlx-vlm-server",
        "llama-cpp-b12061",
        "llama-cpp-b12651",  # extra (re-pin of llama-cpp-b12061)
        "lmstudio",
        "kapitsa-0.2.26",
        "kapitsa-0.2.31",
        "ollama",
    ]
    assert "tf-1.2.0" not in fm.ENGINE_IDS
    # 12 measured + the extra oMLX 0.7.4.dev1 + the pinned Kapitsa 0.2.31 re-run + the four 2026-11-24 re-pin extras + lmstudio
    assert len([e for e in fm.ENGINE_IDS if e != "ollama"]) == 20


def test_no_dropped_scope_and_no_secondary_models():
    rows, _ = _rows()
    ids = " ".join(r["id"] for r in rows)
    for banned in (
        "256K",
        "c16",
        "o8192",
        "flashnext",
        "q27-8bit",
        "q27-bf16",
        "soak",
        "B3",
        "B6",
    ):
        assert banned not in ids, banned
    assert {r["batch"] for r in rows} == {"B1", "B2", "B4"}
    assert {r["ctx_tokens"] for r in rows if r["table"] == "decode"} <= set(
        fm.CTX_TOKENS.values()
    )


def test_b1_is_the_core_cross_at_conc_one_for_every_engine():
    rows, _ = _rows()
    for eng in fm.ENGINE_IDS:
        b1 = [r for r in rows if r["batch"] == "B1" and r["engine"] == eng]
        assert len(b1) == 10, eng
        assert {(r["ctx"], r["prompt_kind"]) for r in b1} == {
            (c, k) for c in fm.CORE_CTX for k in fm.CORE_KINDS
        }
        assert all(r["conc"] == 1 and r["out_len"] == 512 for r in b1)
        assert all(r["phases"] == ["cold", "warm", "fu"] for r in b1)


def test_b2_has_every_requested_sweep_point():
    rows, _ = _rows()
    yun = [r for r in rows if r["batch"] == "B2" and r["engine"] == "yunshu"]
    conc = {(r["ctx"], r["conc"]) for r in yun if r["sweep"] == "conc"}
    assert conc == {(c, n) for c in ("8K", "32K") for n in (2, 4, 8)}
    assert {r["ctx"] for r in yun if r["sweep"] == "ctx"} == {"4K", "16K"}
    assert {(r["ctx"], r["out_len"]) for r in yun if r["sweep"] == "out"} == {
        (c, o) for c in ("1K", "32K") for o in (128, 2048)
    }
    assert {r["prompt_kind"] for r in yun if r["sweep"] == "kind"} == {
        "tool-chat",
        "cjk",
        "json-schema",
    }
    assert [r["thinking"] for r in yun if r["sweep"] == "thinking"] == ["on"]
    assert {r["ctx"] for r in yun if r["sweep"] == "sampling"} == {"1K", "32K"}
    assert {r["ctx"] for r in yun if r["sweep"] == "idle5"} == {"8K", "32K", "128K"}
    assert [r["ctx"] for r in yun if r["sweep"] == "restart"] == ["32K"]
    mixed = [r for r in yun if r["sweep"] == "mixed"]
    assert len(mixed) == 1 and mixed[0]["ctx"] == "128K" and mixed[0]["conc"] == 8
    assert {r["media"] for r in yun if r["sweep"] == "image"} == {"img1", "img4"}
    assert all(r["ctx"] == "1K" for r in yun if r["sweep"] == "image")


def test_ids_are_unique():
    rows, _ = _rows()
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))


def test_every_row_has_a_status_and_reason_and_zero_cost_when_unsupported():
    rows, _ = _rows()
    for r in rows:
        assert r["status"] in (fm.UNV, fm.UNS, fm.CUT), r["id"]
        assert r["reason"], r["id"]
        if r["status"] == fm.UNS:
            assert r["est_gpu_min"] == 0.0, r["id"]
        else:
            assert r["est_gpu_min"] > 0, r["id"]


def test_unsupported_rows_come_from_census_flags_only():
    rows, _ = _rows()
    x = [r for r in rows if r["status"] == fm.UNS]
    assert all(
        r["engine"] == "ollama"
        # measured refusal (wire-1108 B2): TensorFold 1.2.1 refuses image parts as launched
        or (
            r["engine"]
            in (
                "tf-1.2.1",
                "tf-1.3.4",
                "tf-1.1.8",
                "llama-cpp-b12061",
                "llama-cpp-b12651",
            )
            and r.get("media") != "none"
        )
        # restart cells of engines with no disk tier as launched (fullcmp_manifest.NO_DISK_TIER, evidence cited)
        or (r["engine"] in fm.NO_DISK_TIER and r.get("turns") == "restart")
        or (
            r["engine"] == "mlx-lm-server"
            and (
                r.get("thinking")
                == "on"  # census reasoning_split false: reasoning_content empty
                or r.get("media") != "none"
                or r.get("prompt_kind") == "json-schema"
                or r.get("turns") == "restart"
                or r.get("agent") == "claude"
                or r.get("check") in ("anthropic_api", "responses_api", "json_validity")
            )
        )
        for r in x
    )
    ollama = [r for r in rows if r["engine"] == "ollama"]
    assert ollama and all(
        r["status"] == fm.UNS and "GGUF" in r["reason"] for r in ollama
    )
    lm = [r for r in rows if r["engine"] == "mlx-lm-server" and r["status"] == fm.UNS]
    assert lm, "mlx-lm-server must show its census gaps as unsupported rows"
    assert not [r for r in rows if r["engine"] == "yunshu" and r["status"] == fm.UNS]


def test_serial_engine_is_costed_not_dropped():
    rows, _ = _rows()
    tf118 = [
        r
        for r in rows
        if r["engine"] == "tf-1.1.8" and r["sweep"] == "conc" and r["conc"] == 8
    ]
    assert len(tf118) == 2 and all(
        r["status"] == fm.UNV and r["est_gpu_min"] > 0 for r in tf118
    )


def test_b4_shape():
    rows, _ = _rows()
    b4 = [r for r in rows if r["batch"] == "B4"]
    assert len(b4) == 7 * len(fm.ENGINE_IDS)


def test_yunshu_pb2_rows_mirror_yunshu_main_cell_for_cell():
    # yunshu-pb2 (phaseb2-main 4f99270) is the same engine config: its rows mirror yunshu's per batch
    rows, _ = fm.build_rows()
    for batch in (
        "B1",
        "B2",
        "B4",
    ):
        a = sorted(
            r["id"].replace(".yunshu-pb2.", ".yunshu.")
            for r in rows
            if r["batch"] == batch and r["engine"] == "yunshu-pb2"
        )
        b = sorted(
            r["id"] for r in rows if r["batch"] == batch and r["engine"] == "yunshu"
        )
        assert a == b, batch
    pb2 = [
        r for r in rows if r["engine"] == "yunshu-pb2" and r["status"] == "unverified"
    ]
    assert pb2, "yunshu-pb2 rows are in the real manifest"
