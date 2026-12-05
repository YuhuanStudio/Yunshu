"""The model card says where a model sits in the support table and, for a loaded engine, what it really runs."""

from types import SimpleNamespace

from yunshu_engine.model_card import ModelCard, _apply_engine, _support


def _p(name, tmp_path):
    d = tmp_path / name
    d.mkdir()
    return d


def test_support_tiers_follow_the_support_table(tmp_path):
    q27 = {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 64,
            "full_attention_interval": 4,
            "hidden_size": 5120,
        },
    }
    assert (
        _support("chat", _p("Qwen3.8-27B-oQ4e-mtp", tmp_path), q27)["tier"]
        == "first_tier"
    )
    assert (
        _support(
            "chat",
            _p("Qwen3.8-Flash-Next-oQ2.5e-mtp", tmp_path),
            {"model_type": "qwen4_exp"},
        )["tier"]
        == "first_tier"
    )
    assert (
        _support("chat", _p("Qwen3.5-0.8B", tmp_path), {"model_type": "qwen3_5"})[
            "tier"
        ]
        == "tuned_family"
    )
    assert (
        _support("chat", _p("Llama-3-8B", tmp_path), {"model_type": "llama"})["tier"]
        == "generic_text"
    )
    assert (
        _support("vlm", _p("gemma-4-e2b", tmp_path), {"model_type": "gemma4"})["tier"]
        == "generic_vision"
    )
    assert _support("decision", _p("Clef", tmp_path), {})["tier"] == "decisions"
    assert _support("tts", _p("kokoro", tmp_path), {})["tier"] == "other_modality"


def _engine(drafter, kind, layer, arenas):
    runner = SimpleNamespace(
        drafter=drafter,
        draft_kind=kind,
        driver=SimpleNamespace(layer=SimpleNamespace(name=layer)),
    )
    return SimpleNamespace(
        _batch_runner=runner, _estream_arenas=arenas, get_stats=lambda: {}
    )


def test_a_loaded_engine_reports_layer_drafter_and_expert_share():
    arena = lambda slots, n, resident: SimpleNamespace(
        slots=slots, num_experts=n, slot_of=dict.fromkeys(range(resident))
    )  # noqa: E731
    card = ModelCard.__new__(ModelCard)
    card.prefix_cache = {"supported": False}
    _apply_engine(
        card,
        _engine(
            object(), "dflash", "packed-qwen35", [arena(16, 64, 9), arena(16, 64, 12)]
        ),
    )
    assert card.serving["layer"] == "packed-qwen35"
    assert card.serving["drafter"] == {"in_use": True, "kind": "dflash"}
    es = card.serving["expert_streaming"]
    assert (
        es["active"] and es["resident_share"] == 0.25 and es["resident_experts"] == 21
    )


def test_no_drafter_attached_is_not_reported_as_mtp():
    """The runner's draft_kind defaults to "mtp" even on a model with no drafter: the card must not claim one."""
    card = ModelCard.__new__(ModelCard)
    card.prefix_cache = {"supported": False}
    _apply_engine(card, _engine(None, "mtp", "generic", None))
    assert card.serving["drafter"] == {"in_use": False, "kind": None}
    assert card.serving["expert_streaming"] == {"active": False}
