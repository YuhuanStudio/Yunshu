import json

import pytest

from yunshu_verify.session import resolve_model_dir


def _ckpt(d, shards=("a.safetensors",), size=100, total=100, write_index=True):
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    for f in shards:
        (d / f).write_bytes(b"x" * size)
    if write_index:
        (d / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": {"w": shards[0]}})
        )
    return d


ENTRY = {"id": "m", "dir": "M"}


def test_a_complete_copy_resolves(tmp_path):
    _ckpt(tmp_path / "M")
    assert resolve_model_dir(ENTRY, [tmp_path]) == tmp_path / "M"


def test_a_streamed_only_copy_never_satisfies_a_resident_entry(tmp_path):
    stripped = tmp_path / "s"
    _ckpt(stripped / "M", size=10, total=100)  # shards hold a tenth of what the index says
    with pytest.raises(FileNotFoundError, match="streamed-only or incomplete"):
        resolve_model_dir(ENTRY, [stripped])
    marked = tmp_path / "k"
    _ckpt(marked / "M")
    (marked / "M" / "streamed-only").write_text("")
    with pytest.raises(FileNotFoundError, match="marked streamed-only"):
        resolve_model_dir(ENTRY, [marked])
    missing = tmp_path / "x"
    _ckpt(missing / "M")
    (missing / "M" / "a.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="absent"):
        resolve_model_dir(ENTRY, [missing])


def test_a_later_complete_dir_wins_over_an_earlier_streamed_copy(tmp_path):
    _ckpt(tmp_path / "s" / "M", size=10, total=100)
    _ckpt(tmp_path / "full" / "M")
    assert resolve_model_dir(ENTRY, [tmp_path / "s", tmp_path / "full"]) == tmp_path / "full" / "M"
