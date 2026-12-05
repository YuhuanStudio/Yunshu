"""vlm_text_stack_refusal: a vision-language checkpoint's text stack takes the dense layer only with the plain offset rotary."""

import pytest

pytest.importorskip("mlx.core")

from tests.support.round_driver_dense_support import cpu_device, tiny_dense  # noqa: E402,F401
from yunshu_engine.round_driver import dense  # noqa: E402
from yunshu_engine.round_driver.layer import language_model  # noqa: E402


def test_the_plain_rotary_stack_is_not_refused(cpu_device):  # noqa: F811
    assert dense.vlm_text_stack_refusal(language_model(tiny_dense())) is None


def test_a_multimodal_rotary_or_per_row_deltas_keep_the_stack_on_the_generic_layer(
    cpu_device,
):  # noqa: F811
    lm = language_model(tiny_dense())
    body = lm.model if hasattr(lm, "model") else lm
    attn = (body.model if hasattr(body, "model") else body).layers[1].self_attn
    real = attn.rope

    class Qwen2VLRotary:
        __module__ = "mlx_vlm.models.qwen2_vl.language"

        def __call__(self, x, offset=0):
            return x

    attn.rope = Qwen2VLRotary()
    why = dense.vlm_text_stack_refusal(lm)
    assert why and "layer 1" in why and "Qwen2VLRotary" in why
    attn.rope = real
    lm.rope_deltas = 3
    assert "rope deltas" in dense.vlm_text_stack_refusal(lm)


@pytest.mark.parametrize(
    "model_type,refused", [("qwen3_vl", True), ("idefics3", False), ("mistral3", False)]
)
def test_real_vlm_text_classes(cpu_device, model_type, refused):  # noqa: F811
    """mlx-vlm's own text classes (built from their tiny configs): the multimodal-rotary Qwen-VL stacks keep the generic layer, a plain Llama text stack of a llava-style VLM does not."""
    from tests.support.zeroadapt_binding_census import language_model_only

    lm, why = language_model_only(model_type)
    if lm is None:
        pytest.skip(why)
    reason = dense.vlm_text_stack_refusal(lm)
    assert (reason is not None) == refused, reason


def test_a_row_cache_of_an_mlx_vlm_text_stack_is_built_without_make_cache(cpu_device):  # noqa: F811
    """The first real run of this path (SmolVLM): DenseBatch.cut_out called lm.make_cache(), which an mlx-vlm LanguageModel does not have."""
    from tests.support.zeroadapt_binding_census import language_model_only

    lm, why = language_model_only("idefics3")
    if lm is None:
        pytest.skip(why)
    assert not hasattr(lm, "make_cache")
    cache = dense.new_row_cache(lm)
    assert len(cache) == len(dense._parts(lm)[0].layers) and all(
        hasattr(c, "update_and_fetch") for c in cache
    )
    # an mlx-lm model keeps its own make_cache
    assert len(dense.new_row_cache(language_model(tiny_dense()))) == 2
