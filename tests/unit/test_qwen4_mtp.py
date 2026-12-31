"""Qwen4 native-head loader contracts; tiny arrays run on the CPU."""

import json
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tests.support.harness_path import harness_path
from tests.support.qwen4_mtp_support import tiny_config  # noqa: F401,F811
from yunshu_engine.arch.formats.model_patches import sanitize_qwen4_checkpoint
from yunshu_engine.arch.qwen4.mtp import configure_lane, load_native_head


def test_sanitize_preserves_head_and_calls_target_without_it():
    seen = []
    model = SimpleNamespace(sanitize=lambda weights: seen.append(weights) or weights)
    base, head = sanitize_qwen4_checkpoint(model, {"base": 1, "mtp.fc.weight": 2})
    assert base == {"base": 1}
    assert head == {"fc.weight": 2}
    assert seen == [base]
    with pytest.raises(ValueError, match="Duplicate"):
        sanitize_qwen4_checkpoint(model, {"mtp.a": 1, "model.mtp.a": 2})


def test_sanitize_strips_the_model_mtp_head_form():
    """The Qwen4-35B-A3B MLX packs (ukisai/Swift -4bit/-6bit) store their
    31-tensor BF16 head under language_model.model.mtp.* — mlx-serve 3739c4113
    recognizes the same form. Before the prefix was recognized these keys fell
    to the target side and qwen4_exp.sanitize discarded them: the head loaded
    empty (or the pack was served with draft=off)."""
    seen = []
    model = SimpleNamespace(sanitize=lambda weights: seen.append(weights) or weights)
    base, head = sanitize_qwen4_checkpoint(
        model, {"base": 1, "language_model.model.mtp.fc.weight": 2}
    )
    assert base == {"base": 1}
    assert head == {"fc.weight": 2}
    assert seen == [base]


def test_detection_sees_the_model_mtp_head_form(tmp_path):
    from yunshu_engine.mtp_checkpoint import is_mtp_key, ships_mtp_tensors

    assert is_mtp_key("language_model.model.mtp.fc.weight")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {"language_model.model.mtp.fc.weight": "head.safetensors"}}
        )
    )
    assert ships_mtp_tensors(str(tmp_path))


def test_qwen4_checkpoint_detection(tmp_path):
    from yunshu_engine.mtp_checkpoint import is_mtp_capable

    (tmp_path / "config.json").write_text(
        json.dumps(
            {"model_type": "qwen4_exp", "text_config": {"mtp_num_hidden_layers": 1}}
        )
    )
    (tmp_path / "head.safetensors").touch()
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.mtp.fc_hidden.weight": "head.safetensors"}})
    )
    assert is_mtp_capable(str(tmp_path))


def test_lane_admission_and_depth():
    lm = SimpleNamespace(
        speculative_verify_hidden=lambda: None,
        speculative_draft_hidden=lambda: None,
        _supports_batch_invariant_decode=lambda: True,
    )
    assert configure_lane(lm, object(), None) == ({"qwen4_native": True}, 2)
    assert configure_lane(lm, object(), 5)[1] == 5
    assert configure_lane(lm, None, None)[1] is None
    lm._supports_batch_invariant_decode = lambda: False
    with pytest.raises(RuntimeError, match="plain decode"):
        configure_lane(lm, object(), None)


def test_native_head_strict_load_and_hyper_state():
    from mlx.utils import tree_flatten
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import (
        Qwen4ExpMTPDraftModel,
    )

    with mx.stream(mx.cpu):
        config = {"text_config": tiny_config()}
        reference = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig.from_dict(config))
        weights = dict(tree_flatten(reference.parameters()))
        loaded = load_native_head(config, weights)
        # eval mode: the oMLX routed-decode plan refuses a training block (SPEC-69)
        assert loaded.training is False
        assert not any(m.training for _, m in loaded.named_modules())
        embed = mx.ones((1, 2, 32))
        hidden = mx.ones((1, 2, 64))
        assert mx.array_equal(
            reference.fuse_inputs(embed, hidden), loaded.fuse_inputs(embed, hidden)
        ).item()
        assert loaded.make_cache()[0].__class__.__name__ == "QSAKVCache"
        with pytest.raises(ValueError, match="hidden shape"):
            loaded.fuse_inputs(embed, mx.ones((1, 2, 32)))
        with pytest.raises(ValueError):
            load_native_head(
                config, {k: v for k, v in weights.items() if k != "fc_hidden.weight"}
            )


def test_probe_cpu_dry_run(tmp_path):
    import importlib.util

    path = harness_path("qwen4_mtp_probe.py")
    spec = importlib.util.spec_from_file_location("qwen4_probe", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    out = tmp_path / "result.json"
    assert probe.main(["--dry-run", "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["complete"] and result["dry_run"] and result["passed"]


def test_mixed_head_uses_tensor_geometry_not_top_level_quantization():
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import (
        Qwen4ExpMTPDraftModel,
    )

    with mx.stream(mx.cpu):
        config = {
            "text_config": tiny_config(),
            "quantization": {"bits": 3, "group_size": 64},
        }
        reference = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig.from_dict(config))
        nn.quantize(
            reference,
            bits=4,
            group_size=32,
            class_predicate=lambda path, _: path == "fc_hidden",
        )
        loaded = load_native_head(config, dict(tree_flatten(reference.parameters())))
        assert loaded.fc_hidden.bits == 4
        assert loaded.fc_hidden.group_size == 32
        embed, hidden = mx.ones((1, 2, 32)), mx.ones((1, 2, 64))
        assert mx.array_equal(
            reference.fuse_inputs(embed, hidden), loaded.fuse_inputs(embed, hidden)
        ).item()


def test_tiny_target_has_multimodal_rope_configuration():
    from mlx_vlm.models.qwen4_exp.config import ModelConfig
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    with mx.stream(mx.cpu):
        cfg = ModelConfig.from_dict(
            {
                "model_type": "qwen4_exp",
                "text_config": tiny_config(),
                "vision_config": {"deepstack_visual_indexes": []},
            }
        )
        target = LanguageModel(cfg.text_config, cfg)
        positions, _ = target.get_rope_index(mx.array([[1, 3, 5]]))
        assert positions.shape == (1, 3)
        assert positions.tolist() == [[0, 1, 2]]


def test_common_loader_sanitizes_target_once():
    from yunshu_engine.engine_load import _prepare_vlm_weights

    calls = []
    model = SimpleNamespace(sanitize=lambda w: calls.append(w) or {"converted": 1})
    cfg = SimpleNamespace()
    model_class = SimpleNamespace()
    base, head = sanitize_qwen4_checkpoint(
        model,
        {"raw": 1, "mtp.fc_hidden.weight": 2},
        prepare=lambda w: _prepare_vlm_weights(model, model_class, cfg, w),
    )
    assert calls == [{"raw": 1}]
    assert base == {"converted": 1}
    assert head == {"fc_hidden.weight": 2}


def test_native_tiny_rounds_on_cpu(monkeypatch):
    import importlib.util

    import mlx.core as mx

    path = harness_path("qwen4_mtp_probe.py")
    spec = importlib.util.spec_from_file_location("qwen4_native_cpu", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        from mlx_vlm.speculative import common, mtp

        cpu_stream = mx.new_stream(mx.cpu)
        monkeypatch.setattr(common, "generation_stream", cpu_stream)
        monkeypatch.setattr(mtp, "generation_stream", cpu_stream)
        result = probe.probe()
        assert result["device"] == "cpu"
        assert result["passed"], json.dumps(result)
        assert len(result["checks"]) == 7
    finally:
        mx.set_default_device(previous)


def _quantized_head(bits):
    import mlx.nn as nn

    head = nn.QuantizedLinear(512, 512, bias=False, group_size=64, bits=bits)
    head.scales = head.scales.astype(mx.bfloat16)
    head.biases = head.biases.astype(mx.bfloat16)
    return head


def _lane_head(monkeypatch):
    from yunshu_engine.blocks import linear as lane_linear

    swapped = object()
    monkeypatch.setattr(lane_linear, "eligible", lambda module: True)
    monkeypatch.setattr(
        lane_linear.LaneLinear, "from_quantized", classmethod(lambda cls, m: swapped)
    )
    return swapped


def test_adapt_head_swaps_only_a_head_the_exact_kernel_cannot_read(monkeypatch):
    from yunshu_engine.arch.qwen4 import mtp as qwen4_mtp

    swapped = _lane_head(monkeypatch)
    six = SimpleNamespace(lm_head=_quantized_head(6))
    assert qwen4_mtp.adapt_head(six) is True and six.lm_head is swapped
    four = SimpleNamespace(lm_head=_quantized_head(4))
    head = four.lm_head
    assert qwen4_mtp.adapt_head(four) is False and four.lm_head is head
    assert qwen4_mtp.adapt_head(SimpleNamespace()) is False


def test_a_head_upstream_reads_is_still_swapped_when_it_refuses_wide_rows(monkeypatch):
    """mlx-vlm 0.8.6 reads a 6-bit head at any width yet its kernel refuses more than four tokens.

    ``supports_optimized_affine_head`` then says the head is served, so a gate built on it alone leaves the
    per-row singleton fallback in place: measured 6.6 ms a call at 8 rows against 1.1 ms of the lane matmul
    (rsi/results/s148-1228/headshapes). Support is not speed."""
    from mlx_vlm.models import quantized_verifier

    from yunshu_engine.arch.qwen4 import mtp as qwen4_mtp

    swapped = _lane_head(monkeypatch)
    reads = lambda head: getattr(head, "bits", 0) in (2, 3, 4, 5, 6, 8)  # noqa: E731
    monkeypatch.setattr(quantized_verifier, "supports_optimized_affine_head", reads)
    assert reads(_quantized_head(6)) is True
    for bits in (2, 3, 6):
        lm = SimpleNamespace(lm_head=_quantized_head(bits))
        assert qwen4_mtp.exact_head_serves_every_width(lm.lm_head) is False, bits
        assert qwen4_mtp.adapt_head(lm) is True and lm.lm_head is swapped, bits
    for bits in (4, 5, 8):
        lm = SimpleNamespace(lm_head=_quantized_head(bits))
        assert qwen4_mtp.exact_head_serves_every_width(lm.lm_head) is True, bits
        assert qwen4_mtp.adapt_head(lm) is False and lm.lm_head.bits == bits, bits


def test_a_head_upstream_cannot_read_at_all_is_swapped(monkeypatch):
    from mlx_vlm.models import quantized_verifier

    from yunshu_engine.arch.qwen4 import mtp as qwen4_mtp

    swapped = _lane_head(monkeypatch)
    monkeypatch.setattr(
        quantized_verifier, "supports_optimized_affine_head", lambda head: False
    )
    lm = SimpleNamespace(lm_head=_quantized_head(4))
    assert qwen4_mtp.exact_head_serves_every_width(lm.lm_head) is False
    assert qwen4_mtp.adapt_head(lm) is True and lm.lm_head is swapped


def test_a_head_lane_cannot_read_is_left_alone(monkeypatch):
    from yunshu_engine.arch.qwen4 import mtp as qwen4_mtp
    from yunshu_engine.blocks import linear as lane_linear

    _lane_head(monkeypatch)
    monkeypatch.setattr(lane_linear, "eligible", lambda module: False)
    lm = SimpleNamespace(lm_head=_quantized_head(6))
    head = lm.lm_head
    assert qwen4_mtp.adapt_head(lm) is False and lm.lm_head is head
