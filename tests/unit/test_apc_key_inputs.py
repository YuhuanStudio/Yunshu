"""The inventory of the prefix-cache key (B-144, SPEC-115): a new input or a new lossy setting fails here
until it is listed.

Two keys, and every part of each:

* **RAM** — ``apc_manager._sequence_hash(tokens[:n], extra_hash, block_size)``: a block-hash chain over the
  row's key ids under its salt. The salt is ``RoundDriver.apc_salt`` over the row's ``extra_hash``
  (``BatchRunner._driver_extra_hash``), and that ``extra_hash`` is ``semantic_extra_hash`` over the model /
  processor's ``apc_key_dependencies``, which ``Engine._install_apc_identity`` fills with the checkpoint
  identity and the prefill kernel id.
* **SSD** — the namespace directory (``Engine._apc_disk_namespace``) plus the ``extra_hash`` written beside
  every checkpoint file and checked on read (``apc_storage.SSDTier.find``).

Nothing here changes a key: each test only says what a key is built from, so a part dropped from its builder,
or a builder that starts reading one this file does not name, fails until the inventory says what it protects.
"""

import inspect
import re
from pathlib import Path

import pytest

from yunshu_engine import settings
from yunshu_engine.apc import key_settings

ARCH = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine" / "arch"

SOURCES = {}


def test_picture_quantization_has_no_language_prefix_cache_to_invalidate(monkeypatch):
    # Already inventoried on main: image engines never store language-model KV.
    assert (
        key_settings.KEYED_ELSEWHERE["YUNSHU_IMAGE_QUANTIZE"]
        == "picture models; they keep no prefix cache"
    )
    before = key_settings.numeric_settings_key()
    monkeypatch.setenv("YUNSHU_IMAGE_QUANTIZE", "8")
    assert key_settings.numeric_settings_key() == before


def _source(obj) -> str:
    return SOURCES.setdefault(obj, inspect.getsource(obj))


def test_every_lossy_setting_is_in_the_inventory():
    text = inspect.getsource(settings)
    lossy = {
        m.group(1)
        for m in re.finditer(r'^_add\("(YUNSHU_[A-Z0-9_]+)".*$', text, re.M)
        if "lossy" in m.group(0).lower()
    }
    listed = set(key_settings.KEYED_WHEN_SET) | set(key_settings.KEYED_ELSEWHERE)
    assert lossy - listed == set(), "say how these reach the cache key"
    for name in listed:
        settings.get(name)  # gone settings leave the inventory


def test_only_non_default_values_change_the_namespace(monkeypatch):
    assert key_settings.numeric_settings_key() == {}
    real = settings.get
    for name, value in (
        ("YUNSHU_QUANT_MODE", "mxfp4"),
        ("YUNSHU_MLX_INT8_QMM", "on"),
        ("YUNSHU_SDPA_CHUNK", True),
        ("YUNSHU_APC_WARM", "int8"),
        ("YUNSHU_QUANT_CONFIG", "4,64"),
        ("YUNSHU_QUANT_CONFIG", "8,64"),
        ("YUNSHU_ANE_FFN_SHARE", 0.25),
        ("YUNSHU_ANE_FFN_MIN_ROWS", 512),
    ):
        monkeypatch.setattr(settings, "get", lambda n: value if n == name else real(n))
        assert key_settings.numeric_settings_key() == {name: str(value)}


def test_the_row_salt_takes_exactly_these_inputs():
    pytest.importorskip("mlx.core")
    from yunshu_engine.batch_runner import BatchRunner
    from yunshu_engine.round_driver.driver import RoundDriver

    assert list(inspect.signature(RoundDriver.apc_salt).parameters) == [
        "self",
        "extra_hash",
        "drafting",
        "ngram",
    ]
    read = set(re.findall(r"job\.([a-z_]+)", _source(BatchRunner._driver_extra_hash)))
    assert read == {"salt", "prompt_kwargs", "adapter", "cache_salt", "cache_plan"}


def test_the_namespace_takes_exactly_these_inputs():
    pytest.importorskip("mlx.core")
    from yunshu_engine.engine import Engine

    keys = set(re.findall(r'"([a-z_]+)":', _source(Engine._apc_disk_namespace)))
    assert keys == {
        "estream_prune",
        "estream_prune_mode",
        "estream_prune_criterion",
        "kv_precision",
        "yarn",  # a checkpoint whose YaRN window is untruncated computes other values
        "apc_adapter_schema",
        "apc_layout",
        "prefill_kernel",
        "shared_prefix_invariant",
    }


def test_the_namespace_reads_no_setting_outside_the_inventory():
    """The namespace builders read settings directly (the pruning share) and through the family hooks
    (YaRN, decode attention quantization): every one of them is named in ``key_settings``."""
    pytest.importorskip("mlx.core")
    from yunshu_engine.engine import Engine

    read = set(
        re.findall(r'"(YUNSHU_[A-Z0-9_]+)"', _source(Engine._apc_disk_namespace))
    )
    read |= set(
        re.findall(r'"(YUNSHU_[A-Z0-9_]+)"', _source(Engine._prefill_kernel_id))
    )
    for path in sorted(ARCH.glob("*/hooks.py")):
        for block in re.finditer(
            r"def fingerprint_extra\(.*?\n(?=    def |\Z)", path.read_text(), re.S
        ):
            read |= set(re.findall(r'"(YUNSHU_[A-Z0-9_]+)"', block.group(0)))
    listed = set(key_settings.KEYED_WHEN_SET) | set(key_settings.KEYED_ELSEWHERE)
    assert read, "the builders read no setting at all: the inventory moved"
    assert read - listed == set(), "say how these reach the cache key"


def test_the_checkpoint_fingerprint_folds_exactly_these_files():
    """What the fingerprint hashes by content (behaviour) and by name / size / mtime (weights): a new
    behaviour-defining file of a checkpoint changes the stored states without appearing here."""
    from yunshu_engine.apc import fingerprint

    assert fingerprint.FORMAT_VERSION == 1
    assert fingerprint._CONTENT_FILES == (
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "chat_template.json",
        "chat_template.jinja",
        "added_tokens.json",
        "model.safetensors.index.json",
    )
    assert fingerprint._STAT_GLOBS == (
        "*.safetensors",
        "tokenizer.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
    )
    src = _source(fingerprint.checkpoint_fingerprint)
    # the path, the files of both kinds, the adapters and the caller's ``extra``
    for part in (
        "FORMAT_VERSION",
        "path:",
        "_STAT_GLOBS",
        "_CONTENT_FILES",
        "adapter",
        "extra:",
    ):
        assert part in src, part


def test_the_row_salt_appends_exactly_these_arithmetic_suffixes():
    """``RoundDriver.apc_salt``: the row's extra hash, whether it drafts, the prefill arithmetic of the
    plan, the layer's own suffix, and the three variants that change what a reply appends."""
    pytest.importorskip("mlx.core")
    from yunshu_engine.round_driver.driver import RoundDriver

    src = _source(RoundDriver.apc_salt)
    assert re.findall(r'arith \+= "(:[a-z0-9-]+)"', src) == [
        ":head-bf16",  # the head's K/V an earlier version stored in fp32
        ":narrow-norms",  # the target's fp32 norms now hand on bf16
        ":ngram",  # T>1 windows round differently from T=1
    ]
    assert "arithmetic_id.gdn_id(self.plan)" in src
    assert "self.layer.apc_suffix()" in src
    assert 'f"{extra_hash}:round-driver:{int(drafting)}:{arith}"' in src


def test_the_ram_key_takes_exactly_these_parts():
    """RAM: a block-hash chain of the row's key ids, under its salt, at the manager's block size. A fourth
    input, or one of these dropped, moves every key at once."""
    from yunshu_engine import apc_manager, media_keys

    assert list(inspect.signature(apc_manager._sequence_hash).parameters) == [
        "token_ids",
        "extra_hash",
        "block_size",
    ]
    # a media prompt's key ids stand for the media itself; the schema names what they mean
    assert media_keys.SCHEMA == b"yunshu-media-span-2"


def test_a_drafting_row_stores_its_head_beside_the_target():
    """The drafting variant (MTP / DFlash / off), from the code: the target's own K/V are the row's caches
    either way, but a drafting row's *entry* carries the MTP head's caches too, so the salt that names the
    layout says whether the row drafted, and a DFlash-only lane says it does not."""
    pytest.importorskip("mlx.core")
    from yunshu_engine.arch.qwen4 import flashnext
    from yunshu_engine.batch_runner import BatchRunner
    from yunshu_engine.round_driver.driver import RoundDriver

    assert "return list(row.cache) + list(caches)" in _source(flashnext.decode_caches)
    salt = _source(RoundDriver.apc_salt)
    assert (
        "self.dflash is not None and self.head is None" in salt
    )  # the ring is not target KV
    store = _source(BatchRunner._driver_store_decode)
    # the head goes beside the target only when the row drafted
    assert re.search(r"if row\.drafting else None", store)
    # the packed MTP batch's row keeps its head cache the same way
    assert re.search(
        r"caches = list\(row\.cache\) \+ list\(\s*row\.head_cache\s*\)", store
    )
