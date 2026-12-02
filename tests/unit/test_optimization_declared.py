"""An optimization cannot ship on one layer kind only without saying so.

path_matrix.json rows describe serving paths (batch / generic); the layer kinds inside a path (Qwen3.5, Flash-Next, the
dense text layer, the generic layer) were where half-wired optimizations hid (prompt-copy drafting existed for two
families while the matrix said "engaged"). A row may carry ``layers`` (arch -> engaged / "excluded: <reason>"); a row
that is not in ``layers_legacy`` must carry it, and ``layers_legacy`` only shrinks. A row that names an ``arch_feature``
must agree with that feature in every arch MANIFEST (supported <=> engaged), and every manifest feature declared as an
optimization is checked by ``arch.manifest.validate`` (engaged or unsupported with a reason)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MATRIX = json.loads(
    (ROOT / "python" / "yunshu_engine" / "path_matrix.json").read_text()
)
ARCHES = ("qwen35", "qwen4", "dense", "generic")
LEGACY_BUDGET = (
    52  # rows still without a per-layer declaration; lower it when one gains `layers`
)


def test_a_new_row_declares_every_layer_kind():
    legacy = set(MATRIX["layers_legacy"])
    for name, row in MATRIX["features"].items():
        if name in legacy:
            assert "layers" not in row, (
                f"{name}: has layers, remove it from layers_legacy"
            )
            continue
        layers = row.get("layers")
        assert layers is not None, (
            f"{name}: a new feature declares `layers` (engaged / excluded: reason per layer kind)"
        )
        assert set(layers) == set(ARCHES), f"{name}: layers must name exactly {ARCHES}"
        for arch, status in layers.items():
            assert status == "engaged" or (
                status.startswith("excluded: ") and len(status) > 14
            ), f"{name}.{arch}: 'engaged' or 'excluded: <reason>', got {status!r}"


def test_layers_legacy_only_shrinks_and_names_real_rows():
    legacy = MATRIX["layers_legacy"]
    assert len(legacy) <= LEGACY_BUDGET, (
        "layers_legacy grew: declare `layers` for the new row instead"
    )
    assert legacy == sorted(set(legacy))
    assert set(legacy) <= set(MATRIX["features"]), (
        "layers_legacy names a row that does not exist"
    )


def test_arch_features_agree_with_the_manifests():
    pytest.importorskip("mlx.core")
    from yunshu_engine.arch import registry
    from yunshu_engine.arch.manifest import Feature

    for name, row in MATRIX["features"].items():
        fid = row.get("arch_feature")
        if fid is None:
            continue
        assert "layers" in row, f"{name}: arch_feature needs `layers`"
        feature = Feature(fid)
        for arch in ARCHES:
            supported = registry.load(arch).MANIFEST[feature].supported
            declared = row["layers"][arch] == "engaged"
            assert supported == declared, (
                f"{name}.{arch}: matrix says {row['layers'][arch]!r}, manifest {feature.value} supported={supported}"
            )


ENGINE = ROOT / "python" / "yunshu_engine"
# a shared optimization has ONE implementation; a family adopts it through a layer capability, never with its own copy
SHARED = {
    "copy_drafter": {
        "blocks/copy_draft.py",
        "round_driver/ngram.py",
    },  # the proposer behind every prompt-copy window
    "mtp_head": {
        "engine.py",
        "round_driver/draftlm.py",
    },  # the generic MTP head: built by the engine, driven by the draft layer
    "keyed_sampling": {
        "arch/qwen35/dflash_tree.py",
        "arch/qwen4/flashnext_dflash.py",
    },  # the one keyed draw behind sampled drafted rows
    "sampling_processors": {"batch_runner.py"},  # the one logits-processor chain
}


def test_a_shared_optimization_is_not_reimplemented_per_family():
    for module, owners in SHARED.items():
        users = {
            str(f.relative_to(ENGINE))
            for f in ENGINE.rglob("*.py")
            if f.name != f"{module}.py"
            and (
                f"{module} import" in f.read_text()
                or f"import {module}" in f.read_text()
            )
        }
        assert users <= owners, (
            f"{module} is used outside its block {sorted(owners)}: {sorted(users - owners)}"
        )
    per_family = [
        str(f.relative_to(ENGINE)) for f in (ENGINE / "arch").rglob("*copy*.py")
    ]
    assert not per_family, f"a per-family copy module is back: {per_family}"
