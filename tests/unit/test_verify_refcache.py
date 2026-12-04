"""The reference cache: deterministic key, nonce-free prompt sets, atomic store round trip and device class parsing."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from yunshu_verify import paths as _vpaths

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import refcache  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))

BASE = dict(
    model_identity="qwen3.5-27b",
    main_sha="abc123",
    device="m5",
    prompt_set_sha="p" * 64,
    settings={"kv": "bf16", "spec": "off"},
    runtime='{"mlx":"0.32.4"}',
)


def test_key_changes_with_each_input():
    k0 = refcache.key(**BASE)
    assert len(k0) == 24
    variants = {
        "model_identity": "flashnext",
        "main_sha": "def456",
        "device": "m3",
        "prompt_set_sha": "q" * 64,
        "settings": {"kv": "int8", "spec": "off"},
    }
    for name, value in variants.items():
        assert refcache.key(**{**BASE, name: value}) != k0, name


def test_key_is_stable_across_dict_order():
    a = refcache.key(**BASE)
    reordered = {**BASE, "settings": dict(reversed(list(BASE["settings"].items())))}
    assert refcache.key(**reordered) == a


def test_key_rejects_non_string_settings():
    with pytest.raises(ValueError):
        refcache.key(**{**BASE, "settings": {"kv": 8}})


def test_prompt_set_sha_is_deterministic_and_order_sensitive():
    assert refcache.prompt_set_sha(["a", "b"]) == refcache.prompt_set_sha(["a", "b"])
    assert refcache.prompt_set_sha(["a", "b"]) != refcache.prompt_set_sha(["b", "a"])


def test_nonce_prompts_are_rejected():
    with pytest.raises(ValueError):
        refcache.prompt_set_sha(["hello 1b2c3d4e-5f60 world"])
    with pytest.raises(ValueError):
        refcache.prompt_set_sha(["ok", "[session 42] hi"])
    refcache.prompt_set_sha(["plain prompt with no nonce"])


def test_put_get_round_trip(tmp_path):
    k = refcache.key(**BASE)
    written = refcache.put(tmp_path, k, {"tokens": [1, 2, 3]})
    assert written == refcache.path(tmp_path, k) / "record.json"
    got = refcache.get(tmp_path, k)
    assert got is not None
    assert got["key"] == k
    assert got["tokens"] == [1, 2, 3]
    assert isinstance(got["created"], float)
    assert not list(refcache.path(tmp_path, k).glob(".tmp-*"))


def test_get_absent_is_none(tmp_path):
    assert refcache.get(tmp_path, refcache.key(**BASE)) is None


def test_torn_file_gives_none(tmp_path):
    k = refcache.key(**BASE)
    refcache.path(tmp_path, k).mkdir(parents=True)
    (refcache.path(tmp_path, k) / "record.json").write_text(
        "{not json", encoding="utf-8"
    )
    assert refcache.get(tmp_path, k) is None


def test_device_class_parses_brand_string(monkeypatch):
    seen = {}

    def fake_run(args, **kw):
        seen["args"] = args
        seen["timeout"] = kw.get("timeout")
        return subprocess.CompletedProcess(args, 0, stdout="Apple M5 Max\n", stderr="")

    monkeypatch.setattr(refcache.subprocess, "run", fake_run)
    assert refcache.device_class() == "m5"
    assert seen["args"] == ["sysctl", "-n", "machdep.cpu.brand_string"]
    assert seen["timeout"] == 10


def test_device_class_unknown_and_never_raises(monkeypatch):
    def boom(args, **kw):
        raise OSError("no sysctl")

    monkeypatch.setattr(refcache.subprocess, "run", boom)
    assert refcache.device_class() == "unknown"
    monkeypatch.setattr(
        refcache.subprocess,
        "run",
        lambda args, **kw: subprocess.CompletedProcess(
            args, 0, stdout="Intel Xeon", stderr=""
        ),
    )
    assert refcache.device_class() == "unknown"


def test_import_does_not_touch_micron_or_mlx():
    assert str(refcache.ROOT) == f"{_vpaths.KLD_CACHE}/ref"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import yunshu_verify.refcache; "
        "assert 'mlx' not in sys.modules, 'mlx imported'"
    )
    subprocess.run(
        [sys.executable, "-c", code, str(ROOT / "python")], check=True, timeout=60
    )


def test_two_mlx_versions_make_two_keys(tmp_path):
    from kldcap import stage

    other = {**BASE, "runtime": '{"mlx":"0.32.5.dev1@abc"}'}
    assert refcache.key(**other) != refcache.key(**BASE)
    a = stage.cache_key("base", "s", "m", {}, "c", "prefill", '{"mlx":"0.32.4"}')
    assert a != stage.cache_key(
        "base", "s", "m", {}, "c", "prefill", '{"mlx":"0.33.0"}'
    )


def test_runtime_id_reads_metadata_without_importing_mlx_and_fails_closed():
    rid = refcache.runtime_id()
    assert rid.startswith("{") or rid.startswith("unknown:")
    assert refcache.runtime_id("/nonexistent/python").startswith("unknown:")
