from tests.support.gateway_registry import registry
from yunshu_gateway.x_yunshu import served_model


def test_single_model_mode_shows_the_served_model_not_the_client_alias(monkeypatch):
    monkeypatch.setattr(registry(), "model_manager", None)
    monkeypatch.setattr(registry(), "display_model_id", "Qwen3.8-27B-oQ4e-mtp")
    assert served_model(registry(), "m") == "Qwen3.8-27B-oQ4e-mtp"


def test_multi_model_mode_keeps_the_requested_id(monkeypatch):
    monkeypatch.setattr(registry(), "model_manager", object())
    monkeypatch.setattr(registry(), "display_model_id", "other")
    assert served_model(registry(), "org/real-id") == "org/real-id"


def test_falls_back_to_the_engine_model_name_when_no_display_id(monkeypatch):
    monkeypatch.setattr(registry(), "model_manager", None)
    monkeypatch.setattr(registry(), "display_model_id", None)
    monkeypatch.setattr(
        registry(), "engine", type("E", (), {"model_name": "Qwen3.8-27B"})()
    )
    assert served_model(registry(), "m") == "Qwen3.8-27B"
