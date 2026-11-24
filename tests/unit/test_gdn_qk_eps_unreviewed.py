"""An unreviewed mlx-vlm version leaves the stock q/k norm and says so (a counted fallback), never silently."""

from importlib import metadata

from yunshu_engine import fallbacks
from yunshu_engine.kernels import gdn_qk_eps


def test_an_unreviewed_version_is_counted_with_its_reason(monkeypatch):
    fallbacks.reset()
    monkeypatch.setattr(metadata, "version", lambda name: "9.9.9")
    assert gdn_qk_eps.install_lossless_default() is False
    got = fallbacks.counts()["gdn_lossless_qk_unreviewed"]
    assert got["count"] == 1 and "9.9.9" in str(got["first"])


def test_a_missing_package_is_counted(monkeypatch):
    fallbacks.reset()

    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", missing)
    assert gdn_qk_eps.install_lossless_default() is False
    assert fallbacks.counts()["gdn_lossless_qk_unreviewed"]["count"] == 1
