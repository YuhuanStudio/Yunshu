"""The prefetch thread checks the chunks it reads from the SSD against the hash in their name (B-246)."""

import os

import numpy as np

from yunshu_engine import apc_chunks, apc_prefetch


def _chunk(tmp_path):
    data = np.arange(96, dtype=np.uint8).reshape(2, 24, 2)
    part = {"k": ("BF16", [2, 24], data)}
    path = apc_chunks.chunk_path(tmp_path, apc_chunks.chunk_id(part))
    apc_chunks.write_safetensors(path, part)
    apc_chunks._VERIFIED.clear()  # written by an earlier process
    return path


def _prefetch(monkeypatch, *files):
    monkeypatch.setattr(apc_prefetch, "looks_resident", lambda p: False)
    apc_prefetch.DiskPrefetcher(apc_chunks.remove_if_same)._run(tuple(files))


def test_a_damaged_chunk_is_removed_before_the_restore_reads_it(tmp_path, monkeypatch):
    path = _chunk(tmp_path)
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF  # right size, wrong bytes
    path.write_bytes(bytes(raw))
    _prefetch(monkeypatch, path)
    assert not path.exists()


def test_a_whole_chunk_and_other_files_are_kept(tmp_path, monkeypatch):
    path = _chunk(tmp_path)
    tail = tmp_path / "exact_aa.safetensors"
    tail.write_bytes(os.urandom(64))
    _prefetch(monkeypatch, path, tail)
    assert path.exists() and tail.exists()


def test_a_read_error_is_not_damage(tmp_path):
    assert apc_chunks.damaged(tmp_path / "chunk_00.apcchunk") is None
    (tmp_path / "chunk_11.apcchunk").mkdir()  # opening it raises OSError
    assert apc_chunks.damaged(tmp_path / "chunk_11.apcchunk") is None


def test_a_repair_between_the_check_and_the_delete_survives(tmp_path, monkeypatch):
    path = _chunk(tmp_path)
    good = path.read_bytes()
    raw = bytearray(good)
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))
    real = apc_chunks.damaged

    def then_a_store_repairs_it(p, **kwargs):
        seen = real(p)
        new = tmp_path / "new.tmp"
        new.write_bytes(good)
        os.replace(new, p)  # what write_safetensors does
        return seen

    monkeypatch.setattr(apc_chunks, "damaged", then_a_store_repairs_it)
    _prefetch(monkeypatch, path)
    assert path.read_bytes() == good
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_a_chunk_already_in_the_page_cache_is_checked_too(tmp_path, monkeypatch):
    path = _chunk(tmp_path)
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))
    monkeypatch.setattr(apc_prefetch, "looks_resident", lambda p: True)
    apc_prefetch.DiskPrefetcher(apc_chunks.remove_if_same)._run((path,))
    assert not path.exists()


def _checkpoint(tmp_path, metadata):
    data = np.arange(96, dtype=np.uint8).reshape(2, 24, 2)
    path = tmp_path / "exact_aa.safetensors"
    apc_chunks.write_safetensors(path, {"k": ("BF16", [2, 24], data)}, metadata)
    return path


def test_a_checkpoint_file_with_changed_data_is_found(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path, {"layout": "exact_cache_v1"})
    assert apc_chunks.damaged(path) is None
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))
    _prefetch(monkeypatch, path)
    assert not path.exists()


def test_a_checkpoint_file_without_a_hash_is_left_alone(tmp_path):
    path = _checkpoint(tmp_path, None)
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))
    assert apc_chunks.damaged(path) is None


def test_first_hash_pass_also_warms_the_file_without_a_second_read(
    tmp_path, monkeypatch
):
    path = _chunk(tmp_path)

    def redundant_read(*args, **kwargs):
        raise AssertionError("verification already read the file")

    monkeypatch.setattr(apc_prefetch, "warm_files", redundant_read)
    reader = apc_prefetch.DiskPrefetcher(apc_chunks.remove_if_same)
    try:
        assert reader._run((path,)) > 0
        assert path.exists()
    finally:
        reader.shutdown()
