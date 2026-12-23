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
    apc_prefetch.DiskPrefetcher()._run(tuple(files))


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
    assert not apc_chunks.chunk_damaged(tmp_path / "chunk_00.apcchunk", "00")
    (tmp_path / "chunk_11.apcchunk").mkdir()  # opening it raises OSError
    assert not apc_chunks.chunk_damaged(tmp_path / "chunk_11.apcchunk", "11")


def test_a_chunk_already_in_the_page_cache_is_checked_too(tmp_path, monkeypatch):
    path = _chunk(tmp_path)
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))
    monkeypatch.setattr(apc_prefetch, "looks_resident", lambda p: True)
    apc_prefetch.DiskPrefetcher()._run((path,))
    assert not path.exists()
