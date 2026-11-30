import sys

from yunshu_engine import gil_switch, settings


def test_apply_sets_and_zero_keeps(monkeypatch):
    old = sys.getswitchinterval()
    # module state: an earlier apply() in this process leaves the interval it first changed in
    # _original, and "0" would restore that instead of this test's 5 ms (random-order pass)
    monkeypatch.setattr(gil_switch, "_original", None)
    try:
        # and the interval itself is process state: an earlier test that started the app left it at 0.5 ms
        sys.setswitchinterval(0.005)
        settings.set_override("YUNSHU_GIL_SWITCH_MS", "0.5")
        assert abs(gil_switch.apply() - 0.0005) < 1e-9
        sys.setswitchinterval(0.005)
        settings.set_override("YUNSHU_GIL_SWITCH_MS", "0")
        assert abs(gil_switch.apply() - 0.005) < 1e-9
    finally:
        settings.clear_overrides()
        sys.setswitchinterval(old)


def test_zero_after_nonzero_restores_the_original_interval():
    old = sys.getswitchinterval()
    try:
        sys.setswitchinterval(0.005)
        gil_switch._original = None
        settings.set_override("YUNSHU_GIL_SWITCH_MS", "0.5")
        assert abs(gil_switch.apply() - 0.0005) < 1e-9
        settings.set_override("YUNSHU_GIL_SWITCH_MS", "0")
        assert abs(gil_switch.apply() - 0.005) < 1e-9  # not left at 0.5 ms
    finally:
        settings.clear_overrides()
        gil_switch._original = None
        sys.setswitchinterval(old)


def test_engine_load_applies_the_setting(monkeypatch, tmp_path):
    """The post-load step re-reads YUNSHU_GIL_SWITCH_MS: a load with the setting at 0.5 ms leaves that switch interval."""
    from types import SimpleNamespace

    from yunshu_engine import runner_build
    from yunshu_engine.arch import plan_build
    from yunshu_engine.engine import Engine

    old = sys.getswitchinterval()
    monkeypatch.setattr(gil_switch, "_original", None)
    eng = Engine("gil-test")
    eng._text_only = True
    eng._model = object()
    eng._config = {}
    eng._model_path = str(tmp_path)
    monkeypatch.setattr(eng, "_quantize_language_model", lambda: None)
    monkeypatch.setattr(plan_build, "register_checkpoint_config", lambda *a: None)
    monkeypatch.setattr(
        runner_build,
        "build_batch_runner",
        lambda eng, path: SimpleNamespace(gc_guard=None),
    )
    try:
        sys.setswitchinterval(0.005)
        settings.set_override("YUNSHU_GIL_SWITCH_MS", "0.5")
        eng._finish_engine_load(tmp_path)
        assert abs(sys.getswitchinterval() - 0.0005) < 1e-9
    finally:
        settings.clear_overrides()
        monkeypatch.setattr(gil_switch, "_original", None)
        sys.setswitchinterval(old)
