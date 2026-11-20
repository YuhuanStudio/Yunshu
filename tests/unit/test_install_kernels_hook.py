"""Every family's install_kernels tells the shared verify seam whether its dense positions verify row-exact."""

from yunshu_engine.arch import registry
from yunshu_engine.arch.manifest import LoadHooks
from yunshu_engine.arch.qwen35.kernels.omlx import qwen35_verify_sdpa_split as seam


def test_default_hooks_reset_the_seam_flag(monkeypatch):
    seen = []
    monkeypatch.setattr(
        seam, "set_model_row_exact", lambda flag, family=None: seen.append(flag)
    )
    LoadHooks().install_kernels()
    assert seen == [False]


def test_a_row_exact_family_keeps_the_base_call():
    import inspect

    hooks = registry.load_hooks({"model_type": "qwen4_exp"})
    assert hooks.row_exact_verify is True
    # the Flash-Next install patches upstream modules (not run here): it must start with the base call
    src = inspect.getsource(type(hooks).install_kernels)
    assert src.split("\n", 2)[1].strip() == "super().install_kernels()"
