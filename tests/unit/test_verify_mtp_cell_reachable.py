"""mtp_spec_identity requires a trait the 27B catalog entry carries (it was N/A on 27B: 'trait:mtp_head', the entry only has mtp_weights)."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "python" / "yunshu_verify"


def test_mtp_spec_identity_can_run_on_the_27b_mtp_checkpoint():
    cell = tomllib.loads((ROOT / "specs" / "sampling.toml").read_text())["cell"][
        "mtp_spec_identity"
    ]
    models = tomllib.loads((ROOT / "catalog" / "models.toml").read_text())["model"]
    traits = set(next(m for m in models if m["id"] == "qwen3.8-27b-oq4e-mtp")["traits"])
    assert set(cell["requires"]) <= traits, set(cell["requires"]) - traits
