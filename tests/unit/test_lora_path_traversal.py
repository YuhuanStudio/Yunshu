"""``<lora:NAME:WEIGHT>`` comes from an untrusted prompt: a name only matches a file listed in a models directory, so a
path (absolute or ``..``) never reaches a file elsewhere."""

from __future__ import annotations

import pytest

from yunshu_engine.diffusion_adapters import resolve_lora_file


def _mkfile(d, name):
    d.mkdir(exist_ok=True)
    (d / name).write_bytes(b"")
    return d / name


def test_a_path_is_not_a_name(tmp_path):
    inside, outside = tmp_path / "in", tmp_path / "out"
    _mkfile(inside, "mine.safetensors")
    secret = _mkfile(outside, "secret.safetensors")
    for name in (str(secret), "../out/secret", "../out/secret.safetensors"):
        with pytest.raises(ValueError, match="not found"):
            resolve_lora_file(name, [inside])


def test_names_match_whole_then_part_and_url_decoded(tmp_path):
    a = _mkfile(tmp_path, "style.safetensors")
    _mkfile(tmp_path, "style-extra.safetensors")
    encoded = _mkfile(tmp_path, "%E6%98%9F_soft.safetensors")
    assert resolve_lora_file("style", [tmp_path]) == a
    assert resolve_lora_file("style.safetensors", [tmp_path]) == a
    assert resolve_lora_file("星_soft", [tmp_path]) == encoded
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_lora_file("sty", [tmp_path])


def test_a_missing_file_says_where_it_looked(tmp_path):
    with pytest.raises(ValueError, match=str(tmp_path)):
        resolve_lora_file("nothing", [tmp_path])
