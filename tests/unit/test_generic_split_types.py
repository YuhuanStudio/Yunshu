"""Which generic families get split-invariant prefill: only those whose real-checkpoint bisect is clean."""

from yunshu_engine.arch.generic import hooks


def test_deepseek_v4_waits_for_its_compressor_row():
    assert "deepseek_v4" not in hooks.SPLIT_TYPES


def test_gemma4_and_glm5_are_split_families():
    assert {"gemma4", "gemma4_text", "glm5_next", "glm5_next_text"} <= hooks.SPLIT_TYPES


class _Lm:
    def named_modules(self):
        return []


def test_split_prefill_is_gated_off_until_p2_1_lands(monkeypatch):
    h = hooks.GenericHooks()
    h.before_load({"model_type": "gemma4"})
    assert hooks.ENGAGE_SPLIT_PREFILL is False
    assert h.install_split_prefill(_Lm()) is None
    monkeypatch.setattr(hooks, "ENGAGE_SPLIT_PREFILL", True)
    assert h.install_split_prefill(_Lm()) == hooks.SPLIT_LABEL
