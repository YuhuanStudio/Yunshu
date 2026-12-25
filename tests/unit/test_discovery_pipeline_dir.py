"""An mflux-saved picture model has nothing but folders at its root: it is one model, not its parts."""

from yunshu_engine.model_discovery import discover_models, scan_models_dir


def _mflux(root):
    for part in ("text_encoder", "transformer", "vae", "tokenizer"):
        (root / part).mkdir(parents=True)
        if part != "tokenizer":
            (root / part / "0.safetensors").write_bytes(b"\0" * 16)


def test_an_mflux_folder_is_one_picture_model(tmp_path):
    _mflux(tmp_path / "Z-Image-Turbo-mflux-4bit")
    _mflux(tmp_path / "org" / "Z-Image-Turbo-mflux-8bit")
    found = discover_models(tmp_path)
    assert sorted(found) == ["Z-Image-Turbo-mflux-4bit", "Z-Image-Turbo-mflux-8bit"]
    assert {m.model_type for m in found.values()} == {"image_gen"}
    assert [m["name"] for m in scan_models_dir(tmp_path)] == [
        "Z-Image-Turbo-mflux-4bit",
        "org/Z-Image-Turbo-mflux-8bit",
    ]
