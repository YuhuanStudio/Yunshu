"""``kernels.router_fp32`` changes no dtype: every MoE family mlx-vlm implements, as a tiny random model, gives the same
layer-output, K/V and logits types with the router installed as without it (H98 R1: a router module of its own left its
block's output in fp32, and everything behind it, K/V included, followed)."""

import dataclasses
import importlib
import json
import pkgutil
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
mlx_vlm_models = pytest.importorskip("mlx_vlm.models")

from mlx.utils import tree_flatten, tree_map  # noqa: E402

from tests.support.text_family_sweep_support import _TXT, tiny_config  # noqa: E402
from yunshu_engine import engagement  # noqa: E402
from yunshu_engine.kernels import router_fp32  # noqa: E402

MOE_MARKS = ("switch_mlp", "SwitchGLU", "SwitchMLP")
# tiny values the shared names of the sweep leave to a default that does not fit four experts
TINY = dict(
    num_experts_per_tok=2,
    num_experts=4,
    n_routed_experts=4,
    num_local_experts=4,
    moe_top_k=2,
    top_k=2,
)
_HYBRID = dict(layer_types=["linear_attention", "full_attention"])
FIX = {
    # This family spells its dimensions differently: the shared tiny values
    # otherwise leave a 32-layer, width-2560 model (20.36 GiB peak in ci-local).
    "phixtral": dict(
        num_vocab=256, model_dim=64, num_heads=4, num_layers=2, rotary_dim=16
    ),
    "qwen3_5_moe": _HYBRID,
    "gemma4": dict(layer_types=["sliding_attention", "full_attention"]),
    "gemma4_text": dict(layer_types=["sliding_attention", "full_attention"]),
    "ernie5_5_moe": dict(o_groups=2),
    "glm5_next": dict(qk_rope_head_dim=0, num_key_value_heads=4, mla_use_nope=True),
    "step3p7": dict(num_attention_groups=2),
}


def _families() -> list[str]:
    """Every mlx-vlm family whose language module routes experts."""
    out = []
    for info in pkgutil.iter_modules(mlx_vlm_models.__path__):
        source = Path(mlx_vlm_models.__path__[0]) / info.name / "language.py"
        if source.is_file() and any(m in source.read_text() for m in MOE_MARKS):
            out.append(info.name)
    return sorted(out)


def _configs(family: str):
    """Tiny configs to try for the family's language model: its ``TextConfig`` (else ``ModelConfig``) with the sweep's
    values, then the vision family's ``ModelConfig`` wrapping that text config."""
    module = importlib.import_module(f"mlx_vlm.models.{family}.config")
    text = getattr(module, "TextConfig", None)
    cls = text or module.ModelConfig
    values = tiny_config(cls, family)
    names = {f.name for f in dataclasses.fields(cls)}
    shared = {**_TXT, **TINY, **FIX.get(family, {})}
    values.update({k: v for k, v in shared.items() if k in names})
    values.pop("text_config", None)
    if text is None:
        yield lambda: (cls.from_dict(values),)
    else:

        def wrapper():
            return module.ModelConfig.from_dict(
                {"model_type": family, "text_config": dict(values), "vision_config": {}}
            )

        # a vision family's language model may read the wrapper's vision config in its forward: give it that first
        yield lambda: (text.from_dict(values), wrapper())
        yield lambda: (text.from_dict(values),)
        yield lambda: (wrapper(),)


def _build(family: str):
    module = importlib.import_module(f"mlx_vlm.models.{family}.language")
    failures = []
    for config in _configs(family):
        try:
            model = module.LanguageModel(*config())
            break
        except Exception as exc:  # noqa: BLE001 - the next form of the config
            failures.append(exc)
    else:
        raise RuntimeError("; ".join(dict.fromkeys(repr(e)[:120] for e in failures)))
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


# The three answers a family can give. A family moves between them only by being moved here: a new one must land in the
# first list (it passes unlisted) or be named below.
# The fp32 router does not engage: no block of the family has both routed experts and a ``gate`` / ``router`` with a top-k
# that ``moe_rows.is_sparse_moe`` recognises, so it runs as it did.
NOT_ENGAGED = frozenset(
    {
        "afmoe", "bailing_hybrid", "ernie4_5_moe", "gemma4_text", "inkling", "inkling2", "kimi_linear", "lfm2",
        "minicpm5_moe", "minimax_m3_vl", "mistral3", "nemotron_h", "zaya1_vl", "glm5_next", "step3p7",
    }
)  # fmt: skip
# No tiny model of these can be built here, with the reason
UNBUILT: dict[str, str] = {
    "deepseek_v4": "its attention reshapes to a layout the tiny sizes do not fit",
    "deepseek_v41": "defaults that the tiny config does not reach allocate 366 GiB",
    "ernie4_5_moe_vl": "the language model wants a full vision config",
    "gemma4": "per-layer lists the tiny config does not fill",
    "glm4v_moe": "the language model wants a full vision config",
    "kimi_k3": "needs its own layer-kind tables",
    "kimi_vl": "nested text config with no tiny form",
    "kolibri1": "needs its own per-layer lists",
    "llama4": "its rotary table does not fit the tiny sizes",
    "llada2_moe": "its router reshape does not fit the tiny sizes",
    "raon1_mini": "its delta-attention layer tables have no tiny form",
    "longcat_flash_sparse": "a default group size divides by zero at tiny sizes",
    "mimo_v2": "per-layer lists the tiny config does not fill",
    "mistral4": "mlx-vlm ships no config module for it",
    "muse_spark": "nested text config with no tiny form",
    "qwen3_omni_moe": "the thinker wants the whole omni config",
}


def test_phixtral_router_fixture_is_tiny_before_allocating_its_weights():
    config = next(_configs("phixtral"))()[0]
    assert (
        config.num_vocab,
        config.model_dim,
        config.num_heads,
        config.num_layers,
        config.rotary_dim,
    ) == (256, 64, 4, 2, 16)


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Metal GPU")
@pytest.mark.parametrize("family", _families())
def test_the_fp32_router_leaves_every_type_as_it_was(family):
    try:
        model = _build(family)
        before = _types(model)
    except Exception as exc:  # noqa: BLE001 - listed above, never passed silently
        assert family in UNBUILT, f"{family}: cannot be built tiny: {exc!r}"[:600]
        pytest.skip(f"cannot be built tiny ({UNBUILT[family]})")
    assert family not in UNBUILT, f"{family} builds now: take it out of UNBUILT"
    kinds = ("linear", "module", "native")
    count = lambda: sum(engagement.value(f"router_fp32_{k}") for k in kinds)  # noqa: E731
    try:
        found = router_fp32.install(model)
        assert bool(found) == (family not in NOT_ENGAGED), (
            f"{family}: {found} routed blocks; NOT_ENGAGED says otherwise"
        )
        if not found:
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
