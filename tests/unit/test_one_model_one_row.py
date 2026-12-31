"""A model held both in the models directory and in the Hugging Face cache is one model, and it is listed."""

import json

from yunshu_engine import model_discovery, model_offer


def row(name, path, source):
    return {"name": name, "path": path, "type": "llm", "size": 1, "source": source}


def test_the_models_directory_copy_stands_for_the_name(monkeypatch, tmp_path):
    here = row("org/m", "/models/org/m", "models-dir")
    cached = row("org/m", "/hf/snapshots/abc", "hf-cache")
    monkeypatch.setattr(model_discovery, "scan_models_dir", lambda base: [here])
    monkeypatch.setattr(model_discovery, "scan_hf_cache", lambda: [cached])
    assert model_discovery.scan_local(tmp_path) == [here]
    assert model_discovery.scan_local(tmp_path, hf_cache=False) == [here]


def test_a_name_is_never_a_copy_of_itself(tmp_path):
    paths = [tmp_path / "models" / "m", tmp_path / "snapshots" / "m"]
    for path in paths:
        path.mkdir(parents=True)
        (path / "config.json").write_text('{"model_type": "llama"}')
        header = json.dumps(
            {"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}
        ).encode()
        (path / "model.safetensors").write_bytes(
            len(header).to_bytes(8, "little") + header + b"\1" * 16
        )
    assert model_offer.aliases([("org/m", str(p)) for p in paths]) == {}
    other = model_offer.aliases([("org/m", str(paths[0])), ("second", str(paths[1]))])
    assert other == {"second": "org/m"}
