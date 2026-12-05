"""The card claims default_enabled for a template without an enable flag that reasons on an empty request (Inkling-2-Mini card_vs_measured)."""

from types import SimpleNamespace

from yunshu_engine.model_card import _claim_default_reasoning


def _profile(**kw):
    base = dict(
        thinking_switch=None,
        prompt_preopens=False,
        reasoning_open="<|content_thinking|>",
        effort_default="xhigh",
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_effort_template_without_a_switch_reasons_by_default():
    r = {
        "supported": True,
        "toggle": None,
        "default_enabled": None,
        "effort_levels": ["low", "high", "xhigh"],
        "default_effort": "xhigh",
    }
    _claim_default_reasoning(r, _profile())
    assert r["default_enabled"] is True


def test_a_preopened_block_without_a_switch_reasons_by_default():
    r = {
        "supported": True,
        "toggle": None,
        "default_enabled": None,
        "effort_levels": [],
        "default_effort": None,
    }
    _claim_default_reasoning(r, _profile(prompt_preopens=True))
    assert r["default_enabled"] is True


def test_an_off_effort_or_a_switch_or_an_existing_claim_is_left_alone():
    base = {
        "supported": True,
        "toggle": None,
        "default_enabled": None,
        "effort_levels": ["none", "high"],
        "default_effort": "none",
    }
    r = dict(base)
    _claim_default_reasoning(r, _profile())
    assert r["default_enabled"] is None
    r = dict(base, default_effort="high", toggle="enable_thinking")
    _claim_default_reasoning(r, _profile())
    assert r["default_enabled"] is None
    r = dict(base, default_effort="high", default_enabled=False)
    _claim_default_reasoning(r, _profile())
    assert r["default_enabled"] is False
    r = dict(base, default_effort="high")
    _claim_default_reasoning(r, _profile(thinking_switch="enable_thinking"))
    assert r["default_enabled"] is None
