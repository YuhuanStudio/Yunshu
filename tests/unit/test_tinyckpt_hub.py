"""Header-only Hub sources must never download checkpoint payloads."""

import json
import struct

import httpx
import pytest

from yunshu_verify.tinyckpt import fetch_header_source, read_headers


def test_fetch_header_source_uses_bounded_ranges(tmp_path, monkeypatch):
    import huggingface_hub
    import huggingface_hub.utils

    header = json.dumps(
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    ).encode()
    content = struct.pack("<Q", len(header)) + header + b"DATA"
    ranges = []

    def handle(request):
        value = request.headers["Range"]
        ranges.append(value)
        end = int(value.split("-")[1])
        return httpx.Response(206, content=content[: end + 1])

    class Api:
        def list_repo_files(self, repo, *, revision, token):
            assert (repo, revision, token) == ("org/model", "abc", False)
            return ["model.safetensors"]

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **kw: None)
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_url", lambda *a, **kw: "https://example.test/model"
    )
    monkeypatch.setattr(
        huggingface_hub.utils,
        "get_session",
        lambda: httpx.Client(transport=httpx.MockTransport(handle)),
    )
    fetch_header_source({"hf_repo": "org/model", "revision": "abc"}, tmp_path)
    assert read_headers(tmp_path) == {"weight": ("F32", [1])}
    assert ranges == ["bytes=0-7", f"bytes=0-{len(header) + 7}"]
    assert (tmp_path / "model.safetensors").stat().st_size == len(header) + 8


def test_fetch_rejects_server_ignoring_range(tmp_path, monkeypatch):
    import huggingface_hub
    import huggingface_hub.utils

    class Api:
        def list_repo_files(self, *args, **kwargs):
            return ["model.safetensors"]

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **kw: None)
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_url", lambda *a, **kw: "https://example.test/model"
    )
    monkeypatch.setattr(
        huggingface_hub.utils,
        "get_session",
        lambda: httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content=b"payload")
            )
        ),
    )
    with pytest.raises(ValueError, match="did not honor Range"):
        fetch_header_source({"hf_repo": "org/model", "revision": "abc"}, tmp_path)


def test_vision_depth_is_independent_of_text_depth():
    from yunshu_verify.tinyckpt import normalize_key

    assert normalize_key("vision_tower.encoder.layers.1.weight", 3, 2)
    assert normalize_key("vision_tower.encoder.layers.2.weight", 3, 2) is None
    assert normalize_key("language_model.model.layers.2.weight", 3, 2)


def test_a_hub_built_tiny_records_the_repo_and_revision_not_the_scratch_dir(
    tmp_path, monkeypatch
):
    from yunshu_verify import tinyckpt

    seen = {}

    def fake_builder(profile, out):
        seen.update(profile)
        return {}

    monkeypatch.setitem(
        tinyckpt.PROFILES,
        "zz_hub",
        {
            "source": str(tmp_path / "absent"),
            "hf_repo": "org/model",
            "revision": "a" * 40,
            "builder": "header",
        },
    )
    monkeypatch.setattr(tinyckpt, "scratch_root", lambda: tmp_path / "scratch")
    monkeypatch.setattr(tinyckpt, "build_from_header", fake_builder)
    monkeypatch.setattr(tinyckpt, "fetch_header_source", lambda prof, dest: None)
    tinyckpt.build("zz_hub", tmp_path / "out")
    assert seen["source_label"] == "hf://org/model@" + "a" * 40
    assert seen["source"] != seen["source_label"]


def test_every_pinned_revision_is_a_full_commit_sha():
    from yunshu_verify import tinyckpt

    for name, prof in tinyckpt.PROFILES.items():
        if "revision" in prof:
            assert len(prof["revision"]) == 40 and set(prof["revision"]) <= set(
                "0123456789abcdef"
            ), name
