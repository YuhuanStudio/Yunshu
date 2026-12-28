"""The source-pinned public catalog is reproducible offline and never treats missing data as zero."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "mflux_catalog", ROOT / "scripts/dev/mflux_catalog.py"
)
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)


def test_all_families_and_variants_have_a_reproducible_answer():
    data = json.loads(catalog.EVIDENCE.read_text())
    assert set(data["main"]["families"]) == set(catalog.FEATURES)
    assert set(data["baseline"]["families"]) <= set(data["main"]["families"])
    assert catalog.GUIDE.read_text() == catalog.render(data)
    for item in data["main"]["configs"].values():
        assert item["model_name"] in data["models"]
    for key in data["main"]["configs"]:
        assert catalog.family_of(key) in data["main"]["families"]


def test_published_bytes_and_unavailable_sizes_have_different_meanings():
    item = {
        "model_name": "example/model",
        "mflux_repo_stem": "example",
        "aliases": ["example"],
    }
    models = {
        "example/model": {"files": {"model.safetensors": 1600}},
        "mflux-community/example-mflux-q4": {
            "files": {"model.safetensors": 500, "tokenizer.json": 20}
        },
    }
    description, size = catalog.size_for(item, 4, models)
    assert "published" in description and size == 520 / 1e9
    description, size = catalog.size_for(item, 8, models)
    assert "estimate" in description and size == 1600 * 8 / 16 * 1.15 / 1e9
    description, size = catalog.size_for(item, 8, {})
    assert description == "unknown (not zero)" and size == 0


def test_a_community_conversion_does_not_remove_the_original_agreement():
    _, explanation, agreement = catalog.licence(
        "Qwen/Qwen-Image-2.1",
        {
            "gated": False,
            "license": {"license": "other", "license_name": "qwen-research"},
        },
    )
    assert agreement and "research" in explanation
    _, _, agreement = catalog.licence(
        "example/public", {"gated": False, "license": {"license": "apache-2.0"}}
    )
    assert not agreement


def test_source_registries_are_read_without_importing_model_code(tmp_path):
    file = tmp_path / "registry.py"
    file.write_text(
        'raise RuntimeError("never execute model source")\nAVAILABLE_MODELS={"small":ModelConfig(model_name="org/small", aliases=["small"], priority=1)}\n'
    )
    assert catalog.literal_registry(tmp_path, "registry.py", "AVAILABLE_MODELS") == {
        "small": {"model_name": "org/small", "aliases": ["small"], "priority": 1}
    }
