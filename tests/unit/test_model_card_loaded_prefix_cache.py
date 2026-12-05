"""A loaded engine with a prefix cache overrides the config-only card claim (gemma-4 has sliding-window layers: the static
prediction said unsupported while the engine served cached_tokens > 0; found by the O23-9 apc cell)."""

from types import SimpleNamespace

from yunshu_engine.model_card import ModelCard, _apply_engine, _prefix_cache


def test_sliding_window_config_predicts_unsupported_but_the_loaded_engine_wins():
    pred = _prefix_cache(
        "vlm", {}, {"layer_types": ["sliding_attention", "full_attention"]}
    )
    assert pred["supported"] is False and pred["reason"]
    card = ModelCard.__new__(ModelCard)
    card.prefix_cache = dict(pred)
    engine = SimpleNamespace(get_stats=lambda: {"apc": {"memory_max_bytes": 123}})
    _apply_engine(card, engine)
    assert (
        card.prefix_cache["supported"] is True and card.prefix_cache["active"] is True
    )
    assert (
        card.prefix_cache["reason"] is None
        and card.prefix_cache["memory_max_bytes"] == 123
    )


def test_an_engine_without_a_prefix_cache_leaves_the_claim_alone():
    card = ModelCard.__new__(ModelCard)
    card.prefix_cache = {"supported": False, "reason": "x"}
    _apply_engine(card, SimpleNamespace(get_stats=lambda: {"apc": None}))
    assert card.prefix_cache == {"supported": False, "reason": "x"}


def test_an_engine_that_refused_the_prefix_cache_says_why_and_claims_nothing():
    card = ModelCard.__new__(ModelCard)
    card.prefix_cache = {"supported": True, "active": True, "reason": None}
    refusal = "RotatingKVCache cannot be snapshotted"
    _apply_engine(card, SimpleNamespace(get_stats=lambda: {"apc_refusal": refusal}))
    assert card.prefix_cache == {"supported": False, "active": False, "reason": refusal}


def test_effort_rungs_the_regexes_cannot_read_come_from_the_loaded_profile():
    from yunshu_engine import chat_profile

    card = ModelCard.__new__(ModelCard)
    card.reasoning = {"supported": True, "effort_levels": [], "default_effort": None}
    card.prefix_cache = {}
    profile = chat_profile.ChatProfile(
        effort_levels=("none", "low", "high"), effort_default="high"
    )
    _apply_engine(
        card, SimpleNamespace(_chat_profile=lambda: profile, get_stats=lambda: {})
    )
    assert (
        card.reasoning["effort_levels"] == ["none", "low", "high"]
        and card.reasoning["default_effort"] == "high"
    )
    assert card.reasoning["effort_field"] == "reasoning_effort"
