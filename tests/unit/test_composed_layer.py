"""ComposedLayer: every ModelLayer method delegates to the family adapter's stage (MODM M-1, DESIGN section 1)."""

from __future__ import annotations

from typing import Any

from tests.support.span_plans_support import _atoms, _row, aligned_run
from yunshu_engine.arch.adapter import FamilyAdapter, Stages
from yunshu_engine.arch.manifest import caps_view
from yunshu_engine.arch.registry import load
from yunshu_engine.round_driver.composed import ComposedLayer
from yunshu_engine.round_driver.layer import Drafters, LayerCaps, _LayerBase


def _rec(calls: list, name: str, ret: Any = None):
    def stage(layer, *args, **kw):
        calls.append((name, layer, args, kw))
        return ret

    return stage


def _adapter(stages: Stages, **over: Any) -> FamilyAdapter:
    fields: dict[str, Any] = dict(
        name="fake", arch="qwen35", probe=lambda lm: None, stages=stages, init=None
    )
    fields.update(over)
    return FamilyAdapter(**fields)


def test_every_stage_is_called_with_the_layer_first() -> None:
    calls: list = []
    stages = Stages(
        decode_set=_rec(calls, "decode_set", "DS"),
        prefill=_rec(calls, "prefill", "PF"),
        new_cache=_rec(calls, "new_cache", "NC"),
        logits=_rec(calls, "logits", "LG"),
        drafters=_rec(calls, "drafters", "DR"),
        admit=_rec(calls, "admit", "AD"),
        begin_step=_rec(calls, "begin_step", "BS"),
        ple_prefetch=_rec(calls, "ple_prefetch", "PP"),
        clear_verify_state=_rec(calls, "clear_verify_state", "CV"),
        verify_path=_rec(calls, "verify_path", "VP"),
        apc_suffix=_rec(calls, "apc_suffix", "AS"),
        decode_caches=_rec(calls, "decode_caches", "DC"),
        apc_view=_rec(calls, "apc_view", "AV"),
    )
    layer = ComposedLayer(_adapter(stages), "LM")
    cap: list = []

    assert layer.new_cache() == "NC"
    assert layer.logits("H") == "LG"
    assert (
        layer.drafters(
            "M", drafter="d", dflash_drafter="df", plain_verify=True, kv_format="fp16"
        )
        == "DR"
    )
    assert layer.decode_set("fp16", "DF") == "DS"
    assert layer.admit("row", "req") == "AD"
    assert layer.prefill("row", "seg", 0, 64, capture_ids=(1,), captured=cap) == "PF"
    assert layer.begin_step("M", True) == "BS"
    assert layer.ple_prefetch("lm") == "PP"
    assert layer.clear_verify_state() == "CV"
    assert layer.verify_path() == "VP"
    assert layer.apc_suffix() == "AS"
    assert layer.decode_caches("drv", "row") == "DC"
    assert layer.apc_view([1]) == "AV"

    assert [c[0] for c in calls] == [
        "new_cache",
        "logits",
        "drafters",
        "decode_set",
        "admit",
        "prefill",
        "begin_step",
        "ple_prefetch",
        "clear_verify_state",
        "verify_path",
        "apc_suffix",
        "decode_caches",
        "apc_view",
    ]
    assert all(c[1] is layer for c in calls)
    assert calls[2][3] == {
        "drafter": "d",
        "dflash_drafter": "df",
        "plain_verify": True,
        "kv_format": "fp16",
    }
    assert calls[5][3] == {"capture_ids": (1,), "captured": cap}


def test_absent_stages_fall_back_to_the_base_defaults() -> None:
    stages = Stages(decode_set=_rec([], "decode_set"), prefill=_rec([], "prefill"))
    layer = ComposedLayer(_adapter(stages), "LM")
    hidden = object()
    cache = [1, 2]

    assert layer.admit("row", "req") is None
    assert layer.begin_step("M", False) is None
    assert layer.ple_prefetch("lm") is None
    assert layer.clear_verify_state() is None
    assert layer.verify_path() is None
    assert layer.apc_suffix() == ""
    assert layer.decode_caches("drv", "row") is None
    assert layer.apc_view(cache) is cache
    assert layer.logits(hidden) is hidden
    assert layer.drafters(
        "M", drafter=None, dflash_drafter=None, plain_verify=False, kv_format="fp16"
    ) == Drafters(None, None, 0)
    assert layer.lm == "LM"


def test_name_caps_and_span_flags_come_from_the_adapter() -> None:
    stages = Stages(decode_set=_rec([], "decode_set"), prefill=_rec([], "prefill"))
    adapter = _adapter(
        stages, name="fake", arch="qwen35", aligned_spans=True, scoring_span=32
    )
    layer = ComposedLayer(adapter, "LM")

    assert layer.name == "fake"
    assert layer.aligned_spans is True
    assert layer.scoring_span == 32
    assert isinstance(layer.caps, LayerCaps)
    assert layer.caps == LayerCaps(**caps_view(load("qwen35").MANIFEST))


def test_init_runs_once_with_the_kw_dict_and_state_is_per_instance() -> None:
    seen: list = []

    def init(layer, kw):
        seen.append(dict(kw))
        layer.state.x = kw["x"]

    stages = Stages(decode_set=_rec([], "decode_set"), prefill=_rec([], "prefill"))
    adapter = _adapter(stages, init=init)

    first = ComposedLayer(adapter, "LM1", x=7)
    assert seen == [{"x": 7}]
    assert first.state.x == 7

    second = ComposedLayer(adapter, "LM2", x=9)
    assert seen == [{"x": 7}, {"x": 9}]
    assert second.state.x == 9
    assert first.state.x == 7
    assert first.state is not second.state


def test_span_end_matches_the_base_layer_rules() -> None:
    atoms = _atoms()
    rows = [_row(700, [128]), _row(2100, [64, 640])]
    for aligned, scoring_span in ((True, 32), (False, None), (True, None), (False, 32)):

        class Base(_LayerBase):
            pass

        Base.aligned_spans = aligned
        Base.scoring_span = scoring_span
        stages = Stages(decode_set=_rec([], "decode_set"), prefill=_rec([], "prefill"))
        composed = ComposedLayer(
            _adapter(stages, aligned_spans=aligned, scoring_span=scoring_span), "LM"
        )
        base = Base("LM")
        assert ComposedLayer.span_end is _LayerBase.span_end
        for row in rows:
            for atom in (atoms["flat64"], atoms["long"]):
                for start in (0, 64, 128, 640):
                    for budget in (1, 512, 4096):
                        for scoring in (False, True):
                            want = base.span_end(
                                row, start, budget, atom=atom, scoring=scoring
                            )
                            got = composed.span_end(
                                row, start, budget, atom=atom, scoring=scoring
                            )
                            assert got == want
    # the base plan itself is the one test_span_plans pins
    atom = atoms["flat64"]
    row = _row(700, [128])
    flat = ComposedLayer(
        _adapter(
            Stages(decode_set=_rec([], "d"), prefill=_rec([], "p")),
            aligned_spans=True,
            scoring_span=32,
        ),
        "LM",
    )
    assert flat.span_end(row, 0, 4096, atom=atom, scoring=True) == min(
        aligned_run(row, 0, 4096, atom), 0 + 32
    )
    assert flat.span_end(row, 0, 4096, atom=atom, scoring=False) == aligned_run(
        row, 0, 4096, atom
    )
