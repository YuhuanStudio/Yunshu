"""The Metal op cap: the setting, then the operator's environment, then the family's declared value; one value per process."""

from __future__ import annotations

import pytest

from yunshu_engine import mlx_env, settings


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("MLX_MAX_OPS_PER_BUFFER", raising=False)
    monkeypatch.setattr(mlx_env, "_applied", [])


def test_a_family_default_applies_when_nothing_else_is_set(monkeypatch):
    monkeypatch.setattr(settings, "get", lambda k, *a: None)
    assert mlx_env.apply_ops_cap(200) == "200"
    import os

    assert os.environ["MLX_MAX_OPS_PER_BUFFER"] == "200"


def test_the_operators_environment_beats_the_family_default(monkeypatch):
    monkeypatch.setattr(settings, "get", lambda k, *a: None)
    monkeypatch.setenv("MLX_MAX_OPS_PER_BUFFER", "64")
    assert mlx_env.apply_ops_cap(200) == "64"


def test_the_setting_beats_both(monkeypatch):
    monkeypatch.setattr(settings, "get", lambda k, *a: 100)
    monkeypatch.setenv("MLX_MAX_OPS_PER_BUFFER", "64")
    assert mlx_env.apply_ops_cap(200) == "100"


def test_a_later_load_asking_for_another_value_is_told_not_silently_given_the_first(
    monkeypatch, caplog
):
    monkeypatch.setattr(settings, "get", lambda k, *a: None)
    assert mlx_env.apply_ops_cap(200) == "200"
    monkeypatch.setattr(settings, "get", lambda k, *a: 50)
    assert mlx_env.apply_ops_cap(None) == "200"
    assert "already runs with 200" in caplog.text


def test_no_family_value_and_nothing_set_leaves_mlx_alone(monkeypatch):
    monkeypatch.setattr(settings, "get", lambda k, *a: None)
    assert mlx_env.apply_ops_cap(None) is None


@pytest.fixture(autouse=True)
def _clean_watchdog(monkeypatch):
    monkeypatch.delenv("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", raising=False)


def test_the_watchdog_relaxation_is_set_when_nothing_else_is(monkeypatch):
    import os

    assert mlx_env.relax_gpu_watchdog() == "1"
    assert os.environ["AGX_RELAX_CDM_CTXSTORE_TIMEOUT"] == "1"


def test_the_operators_own_value_is_kept_including_zero(monkeypatch):
    import os

    monkeypatch.setenv("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "0")
    assert mlx_env.relax_gpu_watchdog() == "0"
    assert os.environ["AGX_RELAX_CDM_CTXSTORE_TIMEOUT"] == "0"


def test_the_first_set_is_logged_for_the_production_record(monkeypatch, caplog):
    import logging

    with caplog.at_level(logging.INFO, logger="yunshu_engine.mlx_env"):
        assert mlx_env.relax_gpu_watchdog() == "1"
    assert "AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1" in caplog.text


def test_mb_cap_defaults_to_the_large_value_and_the_operator_env_wins(monkeypatch):
    import os

    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    monkeypatch.setattr(mlx_env, "_mb_applied", [])
    monkeypatch.setattr(settings, "get", lambda k, *a: None)
    assert mlx_env.apply_mb_cap() == str(mlx_env.DEFAULT_MB_CAP)
    monkeypatch.setattr(mlx_env, "_mb_applied", [])
    monkeypatch.setenv("MLX_MAX_MB_PER_BUFFER", "100")
    assert mlx_env.apply_mb_cap() == "100"
    monkeypatch.setattr(settings, "get", lambda k, *a: 200)
    assert mlx_env.apply_mb_cap() == "200"
    assert os.environ["MLX_MAX_MB_PER_BUFFER"] == "200"


def test_int8_qmm_option(monkeypatch):
    import os

    monkeypatch.delenv("MLX_ENABLE_INT8_QMM", raising=False)
    monkeypatch.setattr(mlx_env, "_int8_applied", [])
    monkeypatch.setattr(settings, "get", lambda k, *a: "auto")
    assert mlx_env.apply_int8_qmm() is None
    monkeypatch.setenv("MLX_ENABLE_INT8_QMM", "1")
    assert mlx_env.apply_int8_qmm() == "1"
    monkeypatch.setattr(settings, "get", lambda k, *a: "off")
    assert mlx_env.apply_int8_qmm() == "0"
    assert os.environ["MLX_ENABLE_INT8_QMM"] == "0"
    monkeypatch.setattr(settings, "get", lambda k, *a: "on")
    assert mlx_env.apply_int8_qmm() == "0"  # the first value of the process stays


def test_int8_qmm_default_is_off():
    assert settings.REGISTRY["YUNSHU_MLX_INT8_QMM"].default == "off"


def test_the_gpu_thread_sets_the_int8_switch_before_any_closure(monkeypatch):
    """A speech or embedding model may be the first on the GPU; only a language model's load set the switch."""
    import os

    from yunshu_engine import mlx_executor

    monkeypatch.delenv("MLX_ENABLE_INT8_QMM", raising=False)
    monkeypatch.setattr(mlx_env, "_int8_applied", [])
    seen = []
    monkeypatch.setattr(
        mlx_executor,
        "generation_stream",
        lambda: seen.append(os.environ.get("MLX_ENABLE_INT8_QMM")),
    )
    mlx_executor._init_mlx_thread()
    assert seen == ["0"]
