"""A stopped engine's Flash-Next plans (which hold its expert weights) are dropped."""

from yunshu_engine import module_cache
from yunshu_engine.arch.qwen4.kernels import tf_hc_forward


class _Module:
    def __init__(self, children=()):
        self.children = list(children)

    def modules(self):
        out = [self]
        for c in self.children:
            out.extend(c.modules())
        return out


def test_forget_drops_only_that_models_plans():
    mlp, hc = _Module(), _Module()
    model = _Module([_Module([mlp, hc])])
    other = _Module()
    kept = [
        (hc, tf_hc_forward._PLAN),
        (mlp, tf_hc_forward._MOE),
        (model, tf_hc_forward._ELIGIBLE),
        (other, tf_hc_forward._MOE),
    ]
    for module, slot in kept:
        module_cache.put(module, slot, "plan")
    tf_hc_forward.forget(model)
    assert [module_cache.get(m, s) for m, s in kept] == [None, None, None, "plan"]
    tf_hc_forward.forget(None)
    assert module_cache.get(other, tf_hc_forward._MOE) == "plan"
