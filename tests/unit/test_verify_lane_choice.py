"""`yunshu-verify gpu` picks the helper Mac for correctness-only sessions of allowlisted models (VERIFY2 b44)."""

from types import SimpleNamespace as NS

from yunshu_verify import m3

SMALL = {"id": "qwen3-1.7b-4bit", "devices": ["m3", "m5"]}
BIG = {"id": "qwen3.8-27b-oq4e-mtp", "devices": ["m5"]}


def cell(cid, kind="http_case", timing=False):
    return NS(id=cid, kind=kind, timing=timing)


def test_allowlisted_correctness_goes_to_m3():
    assert m3.lane_choice(SMALL, [cell("a"), cell("b", "sdk_case")])[0] == "m3"


def test_big_model_stays_on_m5():
    lane, why = m3.lane_choice(BIG, [cell("a")])
    assert lane == "m5" and "allowlist" in why


def test_timing_flag_and_timing_cells_stay_on_m5():
    assert m3.lane_choice(SMALL, [cell("a")], timing=True)[0] == "m5"
    assert m3.lane_choice(SMALL, [cell("a", timing=True)])[0] == "m5"


def test_memory_speed_golden_kinds_stay_on_m5():
    for kind in ("memory_ladder", "speed", "long_ladder", "soak", "golden", "identity"):
        lane, why = m3.lane_choice(SMALL, [cell("ok"), cell("x", kind)])
        assert lane == "m5" and "x" in why


def test_record_golden_stays_on_m5():
    assert m3.lane_choice(SMALL, [cell("a")], record_golden=True)[0] == "m5"


def test_a_diffusers_checkpoint_resolves_by_model_index(tmp_path):
    """The hol probe failed 'Z-Image-Turbo-MLX-4bit not found' because a diffusers layout has model_index.json, not config.json."""
    from yunshu_verify import session

    d = tmp_path / "Pipe"
    d.mkdir()
    (d / "model_index.json").write_text("{}")
    assert session.resolve_model_dir({"id": "p", "dir": "Pipe"}, [tmp_path]) == d


def test_thinking_on_only_for_toggle_models_that_default_off():
    from yunshu_verify.executors import _wire as w

    card = lambda **r: {"yunshu": {"reasoning": {"supported": True, **r}}}  # noqa: E731
    assert w.thinking_on(card(toggle="enable_thinking", default_enabled=False)) == {
        "enable_thinking": True
    }
    assert w.thinking_on(card(toggle="enable_thinking", default_enabled=None)) == {
        "enable_thinking": True
    }
    assert w.thinking_on(card(toggle="enable_thinking", default_enabled=True)) == {}
    assert w.thinking_on(card(toggle=None, default_enabled=True)) == {}
