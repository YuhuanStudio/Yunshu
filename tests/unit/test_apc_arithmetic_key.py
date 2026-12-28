"""Which settings and options that change K/V values are in the APC key (RAM and SSD), and what removes old entries.

The table is the record: ``in_key`` names what carries the setting, or says why it stays out. A change to K/V that is
"bits only" is another rounding that the quality gate accepts; a LOSSY one must never be read back by a lossless run.

Which settings those are is ``tests/unit/test_apc_key_inputs.py``'s to say (B-144): it scans ``settings.py`` for the
word lossy and fails when one is in neither ``key_settings`` table. That file is mlx tier, so the check below runs the
same scan here against the same two tables — the cpu tier has no MLX to run it with — and keeps its own rows only for
what ``arithmetic_extra`` carries, not a second inventory to drift from it."""

from __future__ import annotations

import inspect
import os
import re
import time

import pytest

from yunshu_engine import settings
from yunshu_engine.apc import fingerprint as fp
from yunshu_engine.apc import key_settings
from yunshu_engine.apc.disk_budget import DiskBudget, write_marker

# setting / option -> (changes K/V how, what carries it in the key)
ARITHMETIC = "arithmetic_extra"  # apc/fingerprint.py: only while it is on
TABLE = {
    "MLX version and build": ("other rounding or more", ARITHMETIC),
    "mlx-vlm version": ("model code", ARITHMETIC),
    "YUNSHU_MLX_INT8_QMM": ("lossy", ARITHMETIC),
    "YUNSHU_QUANT_MODE": ("lossy", ARITHMETIC),
    "YUNSHU_QUANT_CONFIG": ("lossy", ARITHMETIC),
    "YUNSHU_DECODE_ATTN_QUANT": ("lossy", ARITHMETIC),
    "YUNSHU_APC_WARM": ("lossy when int8 / int4", ARITHMETIC),
    "YUNSHU_ESTREAM_PRUNE_CRITERION": ("lossy, with coverage > 0", ARITHMETIC),
    "YUNSHU_ESTREAM_PRUNE_COVERAGE": ("lossy", "engine.py extra estream_prune"),
    "YUNSHU_ESTREAM_PRUNE_MODE": ("lossy", "engine.py extra estream_prune_mode"),
    "YUNSHU_KV_PRECISION": ("lossy", "engine.py extra kv_precision"),
    "YUNSHU_YARN_FACTOR": ("other model", "arch/qwen35/hooks.py fingerprint_extra"),
    "LoRA adapter (per request)": (
        "other model",
        "batch_runner.py salt, adapter digest",
    ),
    "YUNSHU_PREFILL_MATMUL": ("bits only", "prefill_kernel (lane layer)"),
    "YUNSHU_PREFILL_ATTENTION": ("bits only", "prefill_kernel (split id)"),
    "YUNSHU_PREFILL_GDN": ("bits / recurrence", "prefill_kernel (gdn id)"),
    "YUNSHU_ANE_FFN_SPLIT": ("lossy", "prefill_kernel (ane suffix)"),
    "YUNSHU_SHARED_PREFIX": ("bits only", "engine.py extra shared_prefix_invariant"),
    "YUNSHU_QSA_SPARSE_PREFILL": (
        "bits only",
        "not in the key: a quality-neutral variant",
    ),
    "YUNSHU_SDPA_CHUNK": ("bits only, about one ulp", "not in the key"),
    "YUNSHU_APC_DISK_ENCODING": ("none, lossless", "not in the key"),
    "YUNSHU_NEXT_TURN_PREFILL": ("bits only (decode kernels)", "not in the key"),
    "expert-prune profile contents": ("lossy, with coverage > 0", "NOT in the key"),
}


def _settings(**over):
    base = {
        "YUNSHU_QUANT_MODE": "",
        "YUNSHU_QUANT_CONFIG": None,
        "YUNSHU_DECODE_ATTN_QUANT": "off",
        "YUNSHU_APC_WARM": "off",
        "YUNSHU_ESTREAM_PRUNE_COVERAGE": 0.0,
        "YUNSHU_ESTREAM_PRUNE_CRITERION": "frequency",
    }
    base.update(over)
    return base.__getitem__


def test_the_default_key_carries_only_the_runtime_versions(monkeypatch):
    monkeypatch.setattr(fp, "_installed", lambda name: {"mlx": "0.33.0"}.get(name, "9"))
    assert fp.arithmetic_extra(_settings(), {}) == {"mlx": "0.33.0", "mlx_vlm": "9"}
    off = {"MLX_ENABLE_INT8_QMM": "0"}
    assert fp.arithmetic_extra(_settings(), off) == fp.arithmetic_extra(_settings(), {})


@pytest.mark.parametrize(
    ("over", "env", "key"),
    [
        ({}, {"MLX_ENABLE_INT8_QMM": "1"}, "int8_qmm"),
        ({"YUNSHU_QUANT_MODE": "mxfp4"}, {}, "quant_mode"),
        ({"YUNSHU_DECODE_ATTN_QUANT": "8"}, {}, "decode_attn_quant"),
        ({"YUNSHU_APC_WARM": "int4"}, {}, "apc_warm"),
        ({"YUNSHU_ESTREAM_PRUNE_COVERAGE": 0.9}, {}, "estream_prune_criterion"),
    ],
)
def test_an_option_that_changes_kv_moves_the_key(over, env, key):
    plain = fp.arithmetic_extra(_settings(), {})
    changed = fp.arithmetic_extra(_settings(**over), env)
    assert key in changed and key not in plain


def test_another_mlx_build_is_another_namespace(tmp_path, monkeypatch):
    names = []
    for version in ("0.33.0", "0.33.0.dev1+9898e992"):
        monkeypatch.setattr(fp, "_installed", lambda name, v=version: v)
        extra = fp.arithmetic_extra(_settings(), {})
        names.append(fp.checkpoint_fingerprint(tmp_path, extra=extra))
    assert names[0] != names[1]


def test_every_setting_that_says_lossy_is_in_the_inventory():
    """A new lossy option needs a row in ``key_settings`` (and a key, unless it cannot reach K/V). The inventory is
    the one ``key_settings`` holds; this is its check where MLX does not run (B-144)."""
    # source-scan: reason: the registry is the list of options; importing it would not tell which are lossy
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


def test_old_namespaces_are_removed_by_the_budget(tmp_path):
    """After an upgrade the old namespace keeps its marker (the checkpoint is unchanged): the age rule removes it,
    with the drafter windows written beside the root."""
    root = tmp_path / "apc"
    windows = tmp_path / "apc.dflash-window"
    model = tmp_path / "model"
    model.mkdir()
    sig = fp.checkpoint_fingerprint(str(model), digest_size=8)
    old = time.time() - 8 * 86400
    for name in ("oldbuild", "newbuild"):
        ns = root / name
        write_marker(ns, str(model), sig)
        (ns / "exact_a.safetensors").write_bytes(b"x" * 10)
        (windows / name).mkdir(parents=True)
        (windows / name / "w.bf16.npy").write_bytes(b"x")
    for p in (root / "oldbuild").iterdir():
        os.utime(p, (old, old))
    os.utime(root / "oldbuild", (old, old))
    budget = DiskBudget(root, stale_days=7.0)
    budget.enforce(keep={"newbuild"})
    assert not (root / "oldbuild").exists() and (root / "newbuild").exists()
    assert not (windows / "oldbuild").exists() and (windows / "newbuild").exists()
