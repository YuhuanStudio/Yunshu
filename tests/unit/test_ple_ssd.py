"""Flash-Next PLE table served from the checkpoint files (ple_ssd): config rewrite, skipped tensors and
the load-time memory plan, on a fake pack (headers only; no MLX)."""

import json
import os
import struct

import pytest

from yunshu_engine import memory_admission
from yunshu_engine.arch.qwen4 import ple_ssd

PLE = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight"
DENSE = "language_model.model.layers.1.mlp.gate_proj.weight"


def _shard(path, tensors):
    header, offset = {}, 0
    for name, nbytes in tensors.items():
        # a Q4 PLE shard's packed weight is U32 (mlx_vlm ple_storage._QUANTIZATION_LAYOUTS); U8 is for the scales
        dtype = "U32" if name.endswith(".ngram_embedding.shards.0.weight") else "U8"
        header[name] = {
            "dtype": dtype,
            "shape": [nbytes],
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)


@pytest.fixture
def pack(tmp_path):
    _shard(tmp_path / "model-00001-of-00002.safetensors", {DENSE: 1000})
    _shard(tmp_path / "model-00002-of-00002.safetensors", {PLE: 5000})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    DENSE: "model-00001-of-00002.safetensors",
                    PLE: "model-00002-of-00002.safetensors",
                }
            }
        )
    )
    config = {
        "model_type": "qwen4_exp",
        "text_config": {"hidden_size": 8},
        "quantization": {
            "bits": 2,
            "group_size": 64,
            PLE.rsplit(".", 1)[0]: {"bits": 4},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path, config


@pytest.fixture
def no_build(monkeypatch, tmp_path):
    built = []

    def fake(model_path):
        built.append(model_path)
        return tmp_path / "ple-store.json"

    monkeypatch.setattr(ple_ssd, "manifest_for", fake)
    return built


def test_default_reads_the_table_from_the_files(pack, no_build, monkeypatch):
    monkeypatch.delenv("YUNSHU_PLE_STORAGE", raising=False)
    path, config = pack
    assert ple_ssd.external_ple(config, path) is True
    assert config["text_config"]["ple_storage"]["manifest"].endswith("ple-store.json")
    assert not any(ple_ssd.PLE_MARKER in k for k in config["quantization"])
    assert config["quantization"]["bits"] == 2
    assert ple_ssd.is_ple_tensor(PLE) and not ple_ssd.is_ple_tensor(DENSE)
    assert no_build == [path]


def test_memory_mode_and_prepared_views_are_left_alone(pack, no_build, monkeypatch):
    path, config = pack
    monkeypatch.setenv("YUNSHU_PLE_STORAGE", "memory")
    assert ple_ssd.external_ple(config, path) is False
    monkeypatch.delenv("YUNSHU_PLE_STORAGE")
    view = dict(config, text_config={"ple_storage": {"manifest": "ple-store.json"}})
    assert ple_ssd.external_ple(view, path) is False
    other = dict(config, model_type="qwen3_5")
    assert ple_ssd.external_ple(other, path) is False
    assert no_build == []


def test_memory_plan_does_not_count_the_table(pack, monkeypatch):
    path, _ = pack
    monkeypatch.delenv("YUNSHU_PLE_STORAGE", raising=False)
    on_disk = sum(p.stat().st_size for p in path.glob("*.safetensors"))
    assert ple_ssd.bytes_read_from_files(path) == 5000
    assert memory_admission.weights_bytes_on_disk(path) == on_disk - 5000
    monkeypatch.setenv("YUNSHU_PLE_STORAGE", "memory")
    assert memory_admission.weights_bytes_on_disk(path) == on_disk


def test_scale_tensors_are_recognised():
    scale = (
        "language_model.model.layers.3.ple.ple_embedding.ngram_embedding.weight_scale"
    )
    assert ple_ssd.is_ple_scale(scale) and not ple_ssd.is_ple_tensor(scale)
    assert not ple_ssd.is_ple_scale(PLE)


def test_rows_mode_uses_the_repacked_table(pack, monkeypatch, tmp_path):
    built = []

    def fake_rows(model_path):
        built.append(model_path)
        return tmp_path / "ple-rows.json"

    monkeypatch.setattr(ple_ssd, "rows_manifest_for", fake_rows)
    monkeypatch.setattr(
        ple_ssd, "manifest_for", lambda p: pytest.fail("ranges manifest not wanted")
    )
    monkeypatch.setenv("YUNSHU_PLE_STORAGE", "ssd-rows")
    path, config = pack
    assert ple_ssd.external_ple(config, path) is True
    assert config["text_config"]["ple_storage"]["manifest"].endswith("ple-rows.json")
    assert built == [path]
    assert (
        ple_ssd.bytes_read_from_files(path) == 5000
    )  # still read from disk, not memory


def test_rows_store_is_built_once_under_the_rows_dir(pack, monkeypatch, tmp_path):
    from types import SimpleNamespace

    calls = []

    def materialize(model_path, manifest_path, *, data_file):
        calls.append(data_file)
        assert not (manifest_path.parent / data_file).exists()  # stale data removed
        (manifest_path.parent / data_file).write_bytes(b"\0" * 300)
        manifest_path.write_text(
            json.dumps(
                {
                    "layout": "interleaved_q4",
                    "data_file": data_file,
                    "row_count": 3,
                    "row_stride": 100,
                    "source_root": os.path.relpath(model_path, manifest_path.parent),
                }
            )
        )

    monkeypatch.setattr(
        ple_ssd,
        "qwen4_first_module",
        lambda name: SimpleNamespace(materialize_interleaved_ple_store=materialize),
    )
    rows_dir = tmp_path / "rows"
    monkeypatch.setenv("YUNSHU_PLE_ROWS_DIR", str(rows_dir))
    path, _ = pack
    key = ple_ssd._cache_key(path)
    (rows_dir / key).mkdir(parents=True)
    (rows_dir / key / "ple-q4.rows").write_bytes(b"torn")  # an interrupted build
    first = ple_ssd.rows_manifest_for(path)
    assert first == rows_dir / key / "ple-rows.json" and first.exists()
    assert (rows_dir / key / "ple-q4.rows").stat().st_size == 300
    assert ple_ssd.rows_manifest_for(path) == first
    assert calls == ["ple-q4.rows"]  # the second call reuses the store
    assert not list((rows_dir / key).glob("*.partial.json"))


def test_explicit_auto_storage_reads_the_table_from_the_files(
    pack, no_build, monkeypatch
):
    monkeypatch.setenv("YUNSHU_PLE_STORAGE", "auto")
    path, config = pack
    assert ple_ssd.external_ple(config, path) is True
    assert config["text_config"]["ple_storage"]["manifest"].endswith("ple-store.json")
    assert no_build == [path]
    monkeypatch.setenv("YUNSHU_PLE_STORAGE", "memory")  # control: the value matters
    assert ple_ssd.external_ple(config, path) is False


def test_default_rows_dir_is_under_the_yunshu_home(pack, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("YUNSHU_PLE_ROWS_DIR", raising=False)
    path, _ = pack
    key = ple_ssd._cache_key(path)
    assert ple_ssd.rows_dir_for(path) == (
        tmp_path / "home" / ".yunshu" / "cache" / "ple" / key
    )
    monkeypatch.setenv("YUNSHU_PLE_ROWS_DIR", str(tmp_path / "elsewhere"))  # control
    assert ple_ssd.rows_dir_for(path) == tmp_path / "elsewhere" / key


def test_bf16_table_loads_to_memory_and_refuses_explicit_ssd(tmp_path, monkeypatch):
    import pytest

    from yunshu_engine import settings
    from yunshu_engine.arch.qwen4 import ple_ssd

    monkeypatch.setattr(ple_ssd, "is_qwen4_family", lambda c: True)
    monkeypatch.setattr(ple_ssd, "ple_layout", lambda c, p: "bf16")

    def boom(_p):
        raise AssertionError("a bf16 table must not build a row manifest")

    monkeypatch.setattr(ple_ssd, "manifest_for", boom)
    config = {"text_config": {}}
    monkeypatch.setattr(settings, "get", lambda k, *a: "auto")
    assert ple_ssd.external_ple(config, tmp_path) is False
    assert "ple_storage" not in config["text_config"]
    monkeypatch.setattr(settings, "get", lambda k, *a: "ssd")
    with pytest.raises(ValueError, match="bf16"):
        ple_ssd.external_ple(config, tmp_path)


@pytest.fixture(autouse=True)
def _ssd_by_default(monkeypatch):
    """These tests are about the SSD choices: the resident-table budget check (its own tests are in test_ple_prepare.py) says no."""
    from yunshu_engine.arch.qwen4 import ple_ssd as _ple_ssd

    monkeypatch.setattr(_ple_ssd, "resident_fit", lambda path, config: (False, "test"))


def test_paging_guard_keeps_a_77_gib_checkpoint_off_a_128_gib_host():
    gib = 1 << 30
    assert not ple_ssd.paging_free(77 * gib, 128 * gib)
    assert ple_ssd.paging_free(50 * gib, 128 * gib)
    assert ple_ssd.paging_free(77 * gib, 256 * gib)


# ── One-file Qwen4-Exp packs (no index.json; omlx f0861689 / #5439) ─────────


def _single_pack(tmp_path):
    """A one-file pack in the fake wire format: the whole checkpoint in
    model.safetensors, no index."""
    _shard(tmp_path / "model.safetensors", {DENSE: 1000, PLE: 5000})
    config = {
        "model_type": "qwen4_exp",
        "text_config": {"hidden_size": 8},
        "quantization": {
            "bits": 2,
            "group_size": 64,
            PLE.rsplit(".", 1)[0]: {"bits": 4},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path, config


def test_single_file_pack_reads_the_table_from_the_files(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_PLE_STORAGE", raising=False)
    path, config = _single_pack(tmp_path)
    built = []

    def fake(model_path):
        built.append(model_path)
        return tmp_path / "ple-store.json"

    monkeypatch.setattr(ple_ssd, "manifest_for", fake)
    assert ple_ssd.external_ple(config, path) is True
    assert built == [path]
    assert config["text_config"]["ple_storage"]["manifest"].endswith("ple-store.json")
    assert not any(ple_ssd.PLE_MARKER in k for k in config["quantization"])


def test_single_file_layout_and_memory_plan_see_the_table(tmp_path):
    path, config = _single_pack(tmp_path)
    assert ple_ssd.ple_layout(config, path) != ple_ssd.NONE
    assert ple_ssd.has_ple_table(path) is True
    assert ple_ssd.ple_payload_bytes(path) == 5000
    assert ple_ssd.bytes_read_from_files(path) == 5000


def test_cache_key_fingerprints_the_single_file(tmp_path):
    import hashlib

    path, _ = _single_pack(tmp_path)
    single = path / "model.safetensors"
    st = single.stat()
    raw = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    assert ple_ssd._cache_key(path) == hashlib.sha256(raw.encode()).hexdigest()[:16]
    os.utime(single, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    st2 = single.stat()
    raw2 = f"{path.resolve()}|{st2.st_size}|{st2.st_mtime_ns}"
    assert ple_ssd._cache_key(path) == hashlib.sha256(raw2.encode()).hexdigest()[:16]


def test_builder_view_makes_the_single_file_look_indexed(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    path, _ = _single_pack(tmp_path)
    key = ple_ssd._cache_key(path)
    view = ple_ssd._builder_target(path, key)
    assert view == tmp_path / "home" / ".yunshu" / "cache" / "ple" / key / "view"
    weight_map = json.loads((view / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    assert weight_map == {DENSE: "model.safetensors", PLE: "model.safetensors"}
    assert (view / "config.json").resolve() == (path / "config.json").resolve()
    assert (view / "model.safetensors").resolve() == (
        path / "model.safetensors"
    ).resolve()
    # an indexed pack needs no view, and the view build is idempotent
    assert ple_ssd._builder_target(path, key) == view


def test_a_malformed_single_file_stays_unsupported(tmp_path):
    # omlx f0861689's title claim: a header declaring more than the file holds
    # must not raise MemoryError — the pack simply has no readable table.
    (tmp_path / "model.safetensors").write_bytes(
        struct.pack("<Q", 1 << 40) + b"\0" * 16
    )
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
    assert ple_ssd.has_ple_table(tmp_path) is False
    assert ple_ssd.ple_payload_bytes(tmp_path) == 0
    with pytest.raises(ValueError):
        ple_ssd.ple_layout({"model_type": "qwen4_exp"}, tmp_path)


def _valid_q4_pack(directory, *, indexed):
    """A pack the real build_quantized_ple_manifest accepts: (4, 32, affine) —
    weight U32 [rows, 16] (row_width 128 bits), scales/biases BF16 [rows, 4]."""
    prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0"
    rows = 3
    header, offset = {}, 0
    for name, dtype, shape, word in (
        ("weight", "U32", [rows, 16], 4),
        ("scales", "BF16", [rows, 4], 2),
        ("biases", "BF16", [rows, 4], 2),
    ):
        nbytes = shape[0] * shape[1] * word
        header[f"{prefix}.{name}"] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    raw = json.dumps(header).encode()
    shard_name = "model-00001-of-00001.safetensors" if indexed else "model.safetensors"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / shard_name).write_bytes(
        struct.pack("<Q", len(raw)) + raw + b"\0" * offset
    )
    if indexed:
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: shard_name for k in header}})
        )
    config = {
        "model_type": "qwen4_exp",
        "text_config": {"hidden_size": 8},
        "quantization": {"bits": 4, "group_size": 32, "mode": "affine"},
    }
    (directory / "config.json").write_text(json.dumps(config))
    return directory, prefix, rows


def test_single_file_manifest_equals_the_indexed_one(tmp_path, monkeypatch):
    """The real upstream builder runs on both layouts: the view path produces
    the same manifest (same bytes, same offsets, same geometry) — only
    source_root and the shard file name differ (omlx f0861689, end to end)."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    single, _, rows = _valid_q4_pack(tmp_path / "single", indexed=False)
    indexed, _, _ = _valid_q4_pack(tmp_path / "indexed", indexed=True)

    single_manifest = json.loads(ple_ssd.manifest_for(single).read_text())
    indexed_manifest = json.loads(ple_ssd.manifest_for(indexed).read_text())
    assert single_manifest["layout"] == "safetensors_ranges"
    assert single_manifest["row_count"] == rows
    assert single_manifest["source_root"] == "view"

    def normalize(manifest):
        manifest = {k: v for k, v in manifest.items() if k != "source_root"}
        for shard in manifest["shards"]:
            for tensor in shard.values():
                if isinstance(tensor, dict):
                    tensor["file"] = "F"
        return manifest

    assert normalize(single_manifest) == normalize(indexed_manifest)


def test_external_ple_end_to_end_on_a_single_file_pack(tmp_path, monkeypatch):
    """The full load decision on a one-file pack: layout detected, the real
    builder runs through the view, ple_storage points at the manifest."""
    from pathlib import Path

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("YUNSHU_PLE_STORAGE", raising=False)
    path, _prefix, _rows = _valid_q4_pack(tmp_path / "e2e", indexed=False)
    config = json.loads((path / "config.json").read_text())
    assert ple_ssd.external_ple(config, path) is True
    manifest_path = Path(config["text_config"]["ple_storage"]["manifest"])
    manifest = json.loads(manifest_path.read_text())
    assert manifest["layout"] == "safetensors_ranges"
    assert manifest["row_count"] == 3
    assert manifest["shards"][0]["weight"]["file"] == "model.safetensors"
    # the offsets read through the view's symlink into the real file
    with (path / "model.safetensors").open("rb") as fh:
        fh.seek(manifest["shards"][0]["weight"]["offset"])
        assert fh.read(4) == b"\0" * 4


def test_rows_manifest_source_names_the_checkpoint_for_a_single_file(
    tmp_path, monkeypatch
):
    """materialize records the directory it was given — the view, for a
    one-file pack — and prepared_manifest rejects a manifest whose source is
    not this pack, so the rows manifest's source_root names the checkpoint."""
    from types import SimpleNamespace

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("YUNSHU_PLE_ROWS_DIR", str(tmp_path / "rows"))
    path, _ = _single_pack(tmp_path)

    def materialize(model_path, manifest_path, *, data_file):
        (manifest_path.parent / data_file).write_bytes(b"\0" * 300)
        manifest_path.write_text(
            json.dumps(
                {
                    "layout": "interleaved_q4",
                    "data_file": data_file,
                    "row_count": 3,
                    "row_stride": 100,
                    "source_root": os.path.relpath(model_path, manifest_path.parent),
                }
            )
        )

    monkeypatch.setattr(
        ple_ssd,
        "qwen4_first_module",
        lambda name: SimpleNamespace(materialize_interleaved_ple_store=materialize),
    )
    target = ple_ssd.rows_manifest_for(path)
    manifest = json.loads(target.read_text())
    assert (target.parent / manifest["source_root"]).resolve() == path.resolve()
    assert ple_ssd.prepared_manifest(path) is not None
