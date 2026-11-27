"""Kill tests for yunshu_gateway/sampling_defaults.py (resolution of a request's sampling fields and the
sampling report published to the request info)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine import request_tracker
from yunshu_engine import settings as engine_settings
from yunshu_gateway import sampling_defaults as gsd


@pytest.fixture(autouse=True)
def no_env_model(monkeypatch):
    monkeypatch.setattr(engine_settings, "get", lambda name: None)


def _registry(manager=None, engine=None):
    return SimpleNamespace(model_manager=manager, engine=engine)


def _all_fields(**over):
    base = dict(
        temperature=None,
        top_p=None,
        top_k=None,
        min_p=None,
        repetition_penalty=None,
        presence_penalty=None,
        frequency_penalty=None,
    )
    base.update(over)
    return SimpleNamespace(**base)


def test_model_path_from_engine_attribute_without_manager(tmp_path):
    reg = _registry(manager=None, engine=SimpleNamespace(_model_path=str(tmp_path)))
    assert gsd.model_path_for(reg, "m") == str(tmp_path)


def test_model_path_from_manager_entry(tmp_path):
    mgr = SimpleNamespace(
        get_entry=lambda model: SimpleNamespace(model_path=str(tmp_path))
    )
    assert gsd.model_path_for(_registry(manager=mgr, engine=None), "m") == str(tmp_path)


def test_manager_entry_without_model_path_falls_through_to_engine(tmp_path):
    mgr = SimpleNamespace(get_entry=lambda model: SimpleNamespace(model_path=None))
    reg = _registry(manager=mgr, engine=SimpleNamespace(_model_path=str(tmp_path)))
    assert gsd.model_path_for(reg, "m") == str(tmp_path)


def test_non_string_engine_attribute_is_not_a_path(tmp_path):
    reg = _registry(
        manager=None, engine=SimpleNamespace(_model_path=tmp_path)
    )  # a Path, not a str
    assert gsd.model_path_for(reg, "m") is None


def test_request_mode_plain_response_format_is_not_constrained():
    req = SimpleNamespace(
        response_format={"type": "text"},
        enable_thinking=None,
        chat_template_kwargs=None,
        reasoning_effort=None,
    )
    assert gsd.request_mode(req, None) == ("non_thinking", "model_default")


def test_request_mode_json_schema_is_constrained():
    req = SimpleNamespace(
        response_format={"type": "json_schema"},
        enable_thinking=None,
        chat_template_kwargs=None,
        reasoning_effort=None,
    )
    assert gsd.request_mode(req, None) == ("non_thinking", "constrained")


def test_all_fields_given_publishes_request_sources(monkeypatch):
    info = SimpleNamespace(sampling=None)
    tok = request_tracker.current_request_info.set(info)
    try:
        req = _all_fields(
            temperature=0.7,
            top_p=0.9,
            top_k=20,
            min_p=0.0,
            repetition_penalty=1.0,
            presence_penalty=0.0,
            frequency_penalty=0.0,
        )
        gsd.resolve_sampling(_registry(), req, "m")
    finally:
        request_tracker.current_request_info.reset(tok)
    assert info.sampling is not None
    assert info.sampling["temperature"] == 0.7
    assert set(info.sampling["source"].values()) == {"request"}


def test_fill_overwrites_stale_report_and_records_exact_fields():
    info = SimpleNamespace(sampling={"stale": True})
    tok = request_tracker.current_request_info.set(info)
    try:
        gsd.resolve_sampling(_registry(), _all_fields(), "m")
    finally:
        request_tracker.current_request_info.reset(tok)
    assert "stale" not in info.sampling
    api = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }
    assert info.sampling == {
        **api,
        "source": {k: "api_default" for k in api},
        "mode": "non_thinking",
        "mode_from": "model_default",
    }


def test_fill_fills_request_fields_with_report_values():
    req = _all_fields(temperature=0.3)
    gsd.resolve_sampling(_registry(), req, "m")
    assert req.temperature == 0.3 and req.top_p == 1.0 and req.top_k == 0
