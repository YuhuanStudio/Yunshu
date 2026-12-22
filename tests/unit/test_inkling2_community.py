"""A community-layout Inkling-2 build (oQ4e naming, 8-bit affine attention) loads through the engine into the same model as the official one.

The tiny community checkpoint is built from the tiny official one (tests/support/inkling2_community.py, the inverse of the loader's remap):
every tensor that is not quantized in the community file must come back bit for bit, every quantized one dequantized-close, and the two models'
logits must stay close. The row orders the remap uses were read off the real oQ4e checkpoint (scripts/research/inkling2_community_probe.py)."""

import os
from pathlib import Path

import pytest

from yunshu_verify import paths as _vpaths

mx = pytest.importorskip("mlx.core")


def _tiny() -> Path | None:
    root = os.environ.get("M3_MODELS")
    path = (
        Path(root) / "tiny" / "inkling2"
        if root
        else Path(f"{_vpaths.MODELS_SECONDARY}/tiny/inkling2")
    )
    return path if (path / "config.json").exists() else None


# the comparison loads two builds: it passed 300 s beside eleven other workers (R3-TESTS T6)
@pytest.mark.timeout(900)
def test_a_community_build_loads_to_the_official_tensors(tmp_path):
    official = _tiny()
    if official is None or not (
        mx.metal.is_available() and mx.default_device() == mx.gpu
    ):
        pytest.skip(
            "needs the tiny Inkling-2 checkpoint and the Metal GPU as default device"
        )
    from mlx.utils import tree_flatten

    from tests.support import inkling2_community as ic

    quant = ic.build(official, tmp_path / "community")
    assert "model.embed" in quant
    a = ic.load_official(official)
    b = ic.load_official(tmp_path / "community")
    pa = dict(tree_flatten(a.parameters()))
    pb = dict(tree_flatten(b.parameters()))
    quantized = {
        k[: -len(".scales")]
        for k in pb
        if k.endswith(".scales") and k not in pa and "switch_mlp" not in k
    }
    assert any("q_proj" in q or "in_proj" in q or "gate_proj" in q for q in quantized)
    for key, want in pa.items():
        stem = key[: -len(".weight")] if key.endswith(".weight") else None
        if stem in quantized:
            got = mx.dequantize(
                pb[key],
                pb[stem + ".scales"],
                pb[stem + ".biases"],
                group_size=64,
                bits=8,
            )
            assert got.shape == want.shape, key
            err = float(mx.abs(got.astype(mx.float32) - want.astype(mx.float32)).max())
            assert err <= 0.02 * float(mx.abs(want.astype(mx.float32)).max()) + 1e-6, (
                key,
                err,
            )
        elif key.endswith("gate_weight"):
            # the community build stores the router weight fp32 (the official one is bf16); the values are the same
            assert key in pb and pb[key].shape == want.shape, key
            assert mx.array_equal(
                pb[key].astype(mx.float32), want.astype(mx.float32)
            ).item(), key
        else:
            assert key in pb, key
            assert pb[key].shape == want.shape and pb[key].dtype == want.dtype, (
                key,
                pb[key].dtype,
                want.dtype,
            )
            assert mx.array_equal(pb[key], want).item(), key
    extra = set(pb) - set(pa)
    assert all(
        k.rsplit(".", 1)[0] in quantized and k.endswith((".scales", ".biases"))
        for k in extra
    ), sorted(extra)[:5]
    ids = mx.array([list(range(200, 264))])
    la = a.language_model(ids)
    lb = b.language_model(ids)
    la, lb = (
        getattr(la, "logits", la).astype(mx.float32),
        getattr(lb, "logits", lb).astype(mx.float32),
    )
    mx.eval(la, lb)
    assert float(mx.abs(la - lb).max()) < 0.25 * float(mx.abs(la).max())
    assert float((mx.argmax(la, axis=-1) == mx.argmax(lb, axis=-1)).mean()) > 0.6
