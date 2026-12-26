"""A model_type no arch entry claims says so once at load; a claimed one stays quiet."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine import engagement
from yunshu_engine.engine_load import LoadMixin


class _Log:
    def __init__(self):
        self.lines: list[str] = []

    def info(self, fmt, *args):
        self.lines.append(fmt % args)


def _note(monkeypatch, config, family="generic"):
    log = _Log()
    monkeypatch.setattr("yunshu_engine.engine_load.logger", log)
    LoadMixin._note_generic_family(
        SimpleNamespace(), config, SimpleNamespace(family=family)
    )
    return "\n".join(log.lines)


def test_an_unclaimed_model_type_is_logged_and_counted(monkeypatch):
    engagement.reset()
    text = _note(
        monkeypatch,
        {
            "model_type": "some_new_family",
            "text_config": {"model_type": "some_new_text"},
        },
    )
    assert "some_new_family" in text and "no Yunshu family entry" in text
    assert "generic_family" in engagement.snapshot()


def test_a_claimed_model_type_or_a_family_layer_stays_quiet(monkeypatch):
    engagement.reset()
    quiet = _note(monkeypatch, {"model_type": "qwen3_5"}, family="qwen35") + _note(
        monkeypatch, {"model_type": "glm5_next"}
    )  # the generic arch lists glm5_next
    assert "no Yunshu family entry" not in quiet
    assert "generic_family" not in engagement.snapshot()


def test_families_with_declared_traits_or_an_entry_do_not_count(monkeypatch):
    from yunshu_engine import engagement

    engagement.reset()
    for config in (
        # Traits only, generic layer
        {"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}},
        {"model_type": "qwen3_5"},
        {"model_type": "qwen4_exp"},  # Flash-Next
    ):
        family = "generic" if config["model_type"] == "gemma4" else "qwen35"
        assert "no Yunshu family entry" not in _note(monkeypatch, config, family=family)
    assert "generic_family" not in engagement.snapshot()


def test_an_undeclared_tiny_counts(monkeypatch):
    from yunshu_engine import engagement

    engagement.reset()
    assert "no Yunshu family entry" in _note(
        monkeypatch, {"model_type": "a_tiny_undeclared_family"}
    )
    assert engagement.snapshot()["generic_family"]["count"] == 1


def test_unknown_type_with_known_structure_names_properties(monkeypatch, caplog):
    import logging

    from yunshu_engine import fallbacks
    from yunshu_engine.arch import registry

    for properties, family in (
        (
            {
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_num_key_heads": 2,
                "full_attention_interval": 4,
            },
            "qwen35",
        ),
        ({"hc_count": 2, "indexer_head_dim": 128, "ple_layer_ids": [1]}, "qwen4"),
    ):
        fallbacks.reset()
        engagement.reset()
        config = {"model_type": "next_qwen", "text_config": properties}
        assert registry.load_hooks(config).family == "generic"
        with caplog.at_level(logging.WARNING):
            _note(monkeypatch, config)
        detail = str(fallbacks.counts()["generic_known_structure"]["first"])
        assert family in detail and "next_qwen" in detail
        assert all(key in detail for key in properties)
        assert engagement.snapshot()["generic_known_structure_refused"]["count"] == 1
        assert "generic hooks" in caplog.text


def test_partial_structural_signature_does_not_guess_a_family():
    from yunshu_engine.arch import registry

    assert (
        registry.structural_family_hint(
            {"hidden_size": 5120, "num_attention_heads": 40}
        )
        is None
    )
    assert registry.structural_family_hint({"hc_count": 2}) is None
