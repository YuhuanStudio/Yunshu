"""A bad safetensors header must not kill the readers (SPEC-47 L144, omlx 52252850 parity):
bound the header length by the file size, treat a non-dict header as unreadable, and one bad
shard no longer kills the count / the expert scan."""

import json
import struct

import pytest

from yunshu_engine import expert_stream as es
from yunshu_engine import model_card, mtp_checkpoint

GOOD = {
    "model.layers.0.mlp.switch_mlp.gate_proj.weight": {
        "dtype": "BF16",
        "shape": [256, 64, 32],
        "data_offsets": [0, 524288],
    }
}
GOOD_PARAMS = 256 * 64 * 32


def _st(path, header, payload: bytes = b"") -> None:
    body = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(body)) + body + payload)


def _truncated(path, claimed: int, body: bytes = b'{"a": 1}') -> None:
    """A file whose header claims more bytes than it holds. The default body is valid JSON, so
    on main the short read parses and the truncation goes unnoticed; a garbage body makes the
    callers' failure modes differ too."""
    path.write_bytes(struct.pack("<Q", claimed) + body)


class TestModelCardHeader:
    def test_truncated_header_is_unreadable(self, tmp_path):
        f = tmp_path / "model-00001.safetensors"
        _truncated(f, 10_000)
        # on main the short read parses the valid-JSON body and returns a dict silently
        with pytest.raises(ValueError):
            model_card._safetensors_header(f)

    def test_non_dict_header_is_unreadable(self, tmp_path):
        f = tmp_path / "model-00001.safetensors"
        _st(f, [1, 2, 3])
        # on main this returned the list and the caller crashed with AttributeError
        with pytest.raises(ValueError):
            model_card._safetensors_header(f)

    def test_good_header_reads(self, tmp_path):
        f = tmp_path / "model-00001.safetensors"
        _st(f, GOOD)
        assert model_card._safetensors_header(f) == GOOD


class TestCountParameters:
    def test_one_bad_shard_no_longer_kills_the_count(self, tmp_path):
        _st(tmp_path / "model-00001.safetensors", GOOD)
        _truncated(
            tmp_path / "model-00002.safetensors", 9_000_000, body=b"not json at all"
        )
        # on main the JSONDecodeError escaped the whole loop and the count came back None
        params, total = model_card.count_parameters(tmp_path, None)
        assert params == GOOD_PARAMS  # the good shard still counts
        assert total > 0

    def test_non_dict_shard_is_skipped(self, tmp_path):
        _st(tmp_path / "model-00001.safetensors", GOOD)
        _st(tmp_path / "model-00002.safetensors", "not a dict")
        params, _ = model_card.count_parameters(tmp_path, None)
        assert params == GOOD_PARAMS


class TestMtpCheckpointHeader:
    def test_huge_claimed_header_is_skipped_without_a_huge_read(self, tmp_path):
        _st(
            tmp_path / "mtp-weights-0.safetensors",
            {
                "model.mtp.layers.0.self_attn.q_proj.weight": GOOD[
                    "model.layers.0.mlp.switch_mlp.gate_proj.weight"
                ]
            },
        )
        # on main f.read(2**40) attempts a 1 TiB read (MemoryError is not in the caught tuple);
        # the bound check refuses it before any read
        _truncated(tmp_path / "mtp-weights-1.safetensors", 2**40, body=b"not json")
        out = mtp_checkpoint.standalone_mtp_map(str(tmp_path))
        assert list(out) == ["model.mtp.layers.0.self_attn.q_proj.weight"]


class TestExpertStreamHeader:
    def test_bad_shard_is_skipped_good_one_still_scans(self, tmp_path):
        _st(tmp_path / "model-00001.safetensors", GOOD)
        _truncated(tmp_path / "model-00002.safetensors", 5_000_000, body=b"not json")
        # on main _scan had no guard at all: the JSONDecodeError escaped ExpertFiles
        ef = es.ExpertFiles(tmp_path)
        assert 0 in ef.layers

    def test_non_dict_shard_is_skipped(self, tmp_path):
        _st(tmp_path / "model-00001.safetensors", GOOD)
        _st(tmp_path / "model-00002.safetensors", "just a string")
        ef = es.ExpertFiles(tmp_path)
        assert 0 in ef.layers

    def test_every_shard_bad_still_raises(self, tmp_path):
        _truncated(tmp_path / "model-00001.safetensors", 5_000, body=b"not json")
        with pytest.raises(es.StreamError):
            es.ExpertFiles(tmp_path)
