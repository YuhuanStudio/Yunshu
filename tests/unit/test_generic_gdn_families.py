"""O23-1: prefill_kernels@generic is excluded because the generic layer runs the model's own stock arithmetic, and the GDN families that land there are a known list.

A new gated-delta family appearing in mlx-vlm is a decision (adopt the split-invariant prefill kernels for it, or keep stock), so this list is pinned."""

import importlib.util
from pathlib import Path

import pytest

SPEC_FAMILY_DIRS = {"qwen3_5", "qwen3_5_moe", "qwen4_exp"}  # packed layers (batch path)
DECLARED_GENERIC_GDN = {
    "bailing_hybrid",  # mlx-vlm 0.8.1: decision = keep stock (generic layer, own forward)
    "sensenova_loop",  # mlx-vlm 0.8.1: decision = keep stock
    "glm5_next",
    "kimi_k3",
    "kimi_linear",
    "qwen3_next",
    "raon1_mini",
}


def test_gdn_families_on_the_generic_layer_are_the_declared_ones():
    spec = importlib.util.find_spec("mlx_vlm")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("mlx_vlm not installed")
    models = Path(next(iter(spec.submodule_search_locations))) / "models"
    found = set()
    for d in models.iterdir():
        if d.is_dir() and any(
            (
                "gated_delta" in p.read_text(errors="ignore")
                or "GatedDelta" in p.read_text(errors="ignore")
            )
            for p in d.glob("*.py")
        ):
            found.add(d.name)
    assert found - SPEC_FAMILY_DIRS == DECLARED_GENERIC_GDN, sorted(
        found - SPEC_FAMILY_DIRS
    )


def test_the_generic_layer_is_defined_as_the_stock_forward():
    src = (
        Path(__file__).resolve().parents[2] / "python/yunshu_engine/engine.py"
    ).read_text()
    assert "its own upstream forward per row, no drafter, no verify" in src
    assert "no lane projections (the stock arithmetic is the contract there)" in src


def test_logprobs_rows_draft_evidence_tests_exist():
    """O23-4: logprobs@batch is engaged because these tests assert drafted > 0 on logprobs rows; keep them."""
    root = Path(__file__).resolve().parent
    for name, fn in (
        (
            "test_round_driver_dflash.py",
            "test_dflash_rows_match_solo_target_tokens_and_logprobs",
        ),
        (
            "test_round_driver_mtp_keyed_logprobs.py",
            "test_keyed_mtp_row_tokens_and_logprobs_equal_spec_off",
        ),
        (
            "test_round_driver_mtp_mask_logprobs.py",
            "test_masked_mtp_rows_match_serial_tokens_and_logprobs",
        ),
    ):
        src = (root / name).read_text()
        assert f"def {fn}" in src and "drafted > 0" in src, name


def test_generic_ngram_rows_draft_side_by_side_evidence():
    """O23-2: copy_rounds@generic is engaged: the driver test asserts spec_drafted / spec_accepted > 0 on concurrent rows."""
    root = Path(__file__).resolve().parent
    src = (root / "test_round_driver_ngram.py").read_text()
    assert (
        "def test_concurrent_rows_draft_side_by_side_and_equal_solo_and_spec_off" in src
    )
    assert "a concurrent row never drafted" in src
    assert (
        "lone_only = False"
        in (root.parents[1] / "python/yunshu_engine/round_driver/ngram.py").read_text()
    )


def test_generic_head_concurrency_evidence_tests_exist():
    """O23-5: spec_under_concurrency@generic is engaged on these tests (concurrent rows draft and equal the plain loop)."""
    root = Path(__file__).resolve().parent
    mtp = (root / "test_round_driver_mtp_head.py").read_text()
    blk = (root / "test_round_driver_block_drafter.py").read_text()
    assert (
        "def test_concurrent_rows_keep_their_own_head_state" in mtp
        and "spec_accepted > 0" in mtp
    )
    assert "def test_concurrent_rows_draft_side_by_side_and_equal_solo" in blk


def test_guided_rows_draft_evidence_tests_exist():
    """O23-8: guided_spec@batch is engaged on these tests (masked rows draft and equal the serial masked tokens)."""
    root = Path(__file__).resolve().parent
    ser = (root / "test_round_driver_mtp_mask_serial.py").read_text()
    assert (
        "def test_guided_mtp_rows_emit_the_serial_masked_tokens" in ser
        and "d.drafted > 0 and d.accepted > 0" in ser
    )
    js = (root / "test_driver_json_guide.py").read_text()
    assert "def test_response_format_rows_draft_and_tool_rows_stay_plain" in js
