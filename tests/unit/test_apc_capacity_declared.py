"""The APC resident-size calibration is declared per family (arch tables), not inline in the engine."""

from __future__ import annotations

import ast
import contextlib
from pathlib import Path
from types import SimpleNamespace

from yunshu_engine.arch import registry
from yunshu_engine.engine import Engine

ENGINE_PY = (
    Path(__file__).resolve().parents[2] / "python" / "yunshu_engine" / "runner_build.py"
)
QWEN27_TEXT = {
    "model_type": "qwen3_5_text",
    "num_hidden_layers": 64,
    "full_attention_interval": 4,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "hidden_size": 5120,
}


class _Ids(list):
    """Stands in for an mx array: len() and tolist() are all the gate reads."""

    def tolist(self):
        return list(self)


def _engine(text_config, budget_bytes):
    engine = object.__new__(Engine)
    engine._config = {"text_config": dict(text_config)}
    engine._apc_semantic_hash = 123
    engine._apc_backend = SimpleNamespace(
        memory_max_bytes=budget_bytes,
        lock=contextlib.nullcontext(),
        _exact_cache={},
    )
    return engine


def test_27b_config_declares_the_calibration():
    entry = registry.apc_capacity({"text_config": QWEN27_TEXT})
    assert entry is not None
    assert (entry.fixed_bytes, entry.per_token_bytes, entry.margin) == (
        160 << 20,
        130 << 10,
        1.2,
    )
    assert entry.calibrated_from


def test_unmeasured_shapes_have_no_calibration():
    assert (
        registry.apc_capacity({"text_config": dict(QWEN27_TEXT, hidden_size=4096)})
        is None
    )
    gemma = {"model_type": "gemma4_text", "num_hidden_layers": 64, "hidden_size": 5120}
    assert registry.apc_capacity({"text_config": gemma}) is None
    assert registry.apc_capacity({"text_config": {}}) is None
    assert registry.apc_capacity({}) is None
    assert registry.apc_capacity(None) is None


def test_same_shape_under_another_family_is_not_calibrated():
    # The family comes from the arch that declares the table, not from the shape alone.
    assert (
        registry.apc_capacity({"text_config": dict(QWEN27_TEXT, model_type="qwen4")})
        is None
    )


def test_admit_decision_follows_the_declared_table(monkeypatch):
    from yunshu_engine.arch import qwen35

    ids = _Ids(range(8426))
    engine = _engine(QWEN27_TEXT, int(1.5 * 2**30))
    assert engine._apc_capacity_allows(ids)
    assert not engine._apc_capacity_allows(_Ids(range(32226)))

    # Doubling the declared per-token size must flip the same 8426-token prompt to refused.
    (entry,) = qwen35.APC_CAPACITY
    doubled = (
        type(entry)(
            match=entry.match,
            fixed_bytes=entry.fixed_bytes,
            per_token_bytes=entry.per_token_bytes * 2,
            margin=entry.margin,
            calibrated_from=entry.calibrated_from,
        ),
    )
    monkeypatch.setattr(qwen35, "APC_CAPACITY", doubled)
    assert not engine._apc_capacity_allows(ids)

    # An empty table means no calibration: every prompt is admitted (the old 'not 27B' answer).
    monkeypatch.setattr(qwen35, "APC_CAPACITY", ())
    assert engine._apc_capacity_allows(_Ids(range(32226)))


def test_uncalibrated_backend_build_counts_once_per_engine():
    """The build path records apc_capacity_unmeasured exactly once, outside any loop, in the function that
    constructs the APC manager (an MLX build cannot run on CPU, so the check reads the source)."""
    tree = ast.parse(ENGINE_PY.read_text())
    builders = [
        fn
        for fn in ast.walk(tree)
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any(
            isinstance(n, ast.Call) and getattr(n.func, "id", "") == "YunshuAPCManager"
            for n in ast.walk(fn)
        )
    ]
    assert len(builders) == 1
    fn = builders[0]
    records = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and getattr(n.func, "attr", "") == "record"
        and n.args
        and isinstance(n.args[0], ast.Constant)
        and n.args[0].value == "apc_capacity_unmeasured"
    ]
    assert len(records) == 1
    loops = [
        n for n in ast.walk(fn) if isinstance(n, (ast.For, ast.While, ast.AsyncFor))
    ]
    for loop in loops:
        assert records[0] not in ast.walk(loop)


def test_a_family_without_a_table_gets_its_capacity_from_the_measured_cache_cost():
    """Qwen4-35B-A3B declares no table: the admission probe's per-token cache cost (20 KiB) and fixed state size the APC."""
    engine = _engine({"model_type": "qwen4_moe_text"}, 1 << 30)
    engine._batch_runner = SimpleNamespace(
        memory_gate=SimpleNamespace(kv_per_token=20480, cache_fixed=64 << 20)
    )
    got = engine._derived_apc_capacity()
    assert (got.fixed_bytes, got.per_token_bytes, got.margin) == (64 << 20, 20480, 1.2)
    # 64 MiB + 30000 x 20 KiB, x1.2: fits 1 GiB
    assert engine._apc_capacity_allows(_Ids(range(30000)))
    assert not engine._apc_capacity_allows(_Ids(range(60000)))  # does not


def test_without_a_probe_every_prompt_is_admitted():
    engine = _engine({"model_type": "qwen4_moe_text"}, 1 << 20)
    assert engine._derived_apc_capacity() is None
    assert engine._apc_capacity_allows(_Ids(range(10**6)))
    engine._batch_runner = SimpleNamespace(memory_gate=SimpleNamespace(kv_per_token=0))
    assert engine._derived_apc_capacity() is None
