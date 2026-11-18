"""A verify cell that asserts the checkpoint MTP head drafts (log matches draft=mtp) must pin YUNSHU_VLM_DRAFT=mtp in every phase.

Since the verify server sees the models directory (135d068b0) a DFlash2 drafter next to the model is auto-selected, so a cell that relied on
the default would fail on 27B / Flash-Next (apc_restore_p6 did, in the PU-4 gate)."""

import tomllib
from pathlib import Path

SPECS = Path(__file__).resolve().parents[2] / "python" / "yunshu_verify" / "specs"


def _phases(cell):
    return cell.get("phases") or []


def test_cells_that_expect_draft_mtp_pin_it_in_every_phase():
    checked = 0
    for name in ("tiny.toml", "tiny_spec.toml"):
        data = tomllib.loads((SPECS / name).read_text())
        for cid, cell in data["cell"].items():
            text = repr(cell)
            if "draft=mtp" not in text:
                continue
            for i, ph in enumerate(_phases(cell)):
                if "draft=off" in repr(ph):
                    continue
                assert ph.get("env", {}).get("YUNSHU_VLM_DRAFT") == "mtp", f"{name}::{cid} phase {i} does not pin YUNSHU_VLM_DRAFT=mtp"
                checked += 1
    assert checked >= 4
