"""YUNSHU_FUSED_EXPERTS is an experimental option, off until the paired per-family runs decide it, and the serving install is behind it."""

from pathlib import Path

from yunshu_engine import settings

ROOT = Path(__file__).resolve().parents[2]


def test_fused_experts_is_an_experimental_option_off_by_default():
    spec = settings.REGISTRY["YUNSHU_FUSED_EXPERTS"]
    assert spec.stability == "experimental" and spec.default is False and spec.decide


def test_the_serving_install_is_behind_the_setting():
    # source-scan: the install runs on a loaded model (GPU); the guard checks the call sits under the setting
    source = (ROOT / "python" / "yunshu_engine" / "serving_kernels.py").read_text()
    gate = source.index('settings.get("YUNSHU_FUSED_EXPERTS")')
    assert "mlp_experts.install(lm)" in source[gate : gate + 200]
