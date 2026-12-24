"""``kernels.router_fp32`` changes no dtype: every MoE family mlx-vlm implements, as a tiny random model, gives the same
layer-output, K/V and logits types with the router installed as without it (H98 R1: a router module of its own left its
block's output in fp32, and everything behind it, K/V included, followed)."""

import importlib
import json
import pkgutil
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
mlx_vlm_models = pytest.importorskip("mlx_vlm.models")

from mlx.utils import tree_flatten, tree_map  # noqa: E402

from tests.support.text_family_sweep_support import tiny_config  # noqa: E402
from yunshu_engine import engagement  # noqa: E402
from yunshu_engine.kernels import router_fp32  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Metal GPU")

MOE_MARKS = ("switch_mlp", "SwitchGLU", "SwitchMLP")


def _families() -> list[str]:
    """Every mlx-vlm family whose language module routes experts."""
    out = []
    for info in pkgutil.iter_modules(mlx_vlm_models.__path__):
        source = Path(mlx_vlm_models.__path__[0]) / info.name / "language.py"
        if source.is_file() and any(m in source.read_text() for m in MOE_MARKS):
            out.append(info.name)
    return sorted(out)


def _build(family: str):
    module = importlib.import_module(f"mlx_vlm.models.{family}.language")
    config_module = importlib.import_module(f"mlx_vlm.models.{family}.config")
    config = config_module.TextConfig.from_dict(
        tiny_config(config_module.TextConfig, family)
    )
    model = module.LanguageModel(config)
    mx.random.seed(0)

    def fill(p):
        if not mx.issubdtype(p.dtype, mx.floating):
            return p
        value = (mx.random.normal(p.shape) * 0.05) if p.ndim >= 2 else p
        return value.astype(mx.bfloat16)

    model.update(tree_map(fill, model.parameters()))
    mx.eval(model.parameters())
    return model


def _layers(model):
    for holder in (getattr(model, "model", None), model):
        layers = getattr(holder, "layers", None)
        if layers:
            return list(layers)
    raise AssertionError("no decoder layers found")


def _types(model) -> dict:
    """The dtype of every layer's output, every cache array and the logits of one forward with a cache."""
    from mlx_vlm.models.cache import make_prompt_cache

    seen: dict = {}
    swapped = []
    for i, layer in enumerate(_layers(model)):
        base = type(layer)

        def call(self, *args, _i=i, _base=base, **kwargs):
            out = _base.__call__(self, *args, **kwargs)
            first = out[0] if isinstance(out, tuple) else out
            seen[f"layer {_i}"] = first.dtype
            return out

        layer.__class__ = type(base.__name__, (base,), {"__call__": call})
        swapped.append((layer, base))
    try:
        cache = make_prompt_cache(model)
        out = model(mx.array([[1, 2, 3, 4, 5]]), cache=cache)
        logits = getattr(out, "logits", out)
        mx.eval(logits)
        seen["logits"] = logits.dtype
        for k, entry in enumerate(cache):
            for j, leaf in enumerate(tree_flatten(entry.state)):
                if isinstance(leaf[1], mx.array):
                    seen[f"cache {k} {leaf[0] or j}"] = leaf[1].dtype
    finally:
        for layer, base in swapped:
            layer.__class__ = base
    return seen


@pytest.mark.parametrize("family", _families())
def test_the_fp32_router_leaves_every_type_as_it_was(family):
    try:
        model = _build(family)
        before = _types(model)
    except Exception as exc:  # noqa: BLE001 - listed below, never passed silently
        assert family in UNBUILT, f"{family}: cannot be built tiny: {exc!r}"
        pytest.skip(f"cannot be built tiny: {exc!r}"[:200])
    assert family not in UNBUILT, f"{family} builds now: take it out of UNBUILT"
    kinds = ("linear", "module", "native")
    count = lambda: sum(engagement.value(f"router_fp32_{k}") for k in kinds)  # noqa: E731
    try:
        found = router_fp32.install(model)
        if not found:
            assert family in NO_ROUTER, (
                f"{family}: has routed experts but no router found"
            )
            return
        start = count()
        after = _types(model)
        assert count() > start, "installed, and no router call went through it"
    finally:
        router_fp32.uninstall()
    changed = {
        k: (before[k], after.get(k)) for k in before if after.get(k) != before[k]
    }
    assert not changed, json.dumps(
        {k: [str(a), str(b)] for k, (a, b) in changed.items()}
    )


# families this test cannot build as a tiny model, and families whose experts no router of the ``gate`` / ``router``
# kind picks: each is a gap that is written down, filled from the run
UNBUILT: set = set()
NO_ROUTER: set = set()
