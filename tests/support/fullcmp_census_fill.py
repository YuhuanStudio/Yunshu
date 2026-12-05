"""Fill a synthetic fullcmp census with every entry ``fullcmp_audit_manifest.build_pins`` reads, so a test that exercises the pin logic
does not break each time a new engine version is added to the manifest. Existing values are kept; only absent ones are added."""

from __future__ import annotations

_H = "a" * 64
_NEED = {
    "tensorfold": ({"1.1.8 tarball", "1.2.1 tarball", "1.3.4 tarball"}, {"1.3.4"}),
    "splash": ({"1.5.0 tarball", "1.7.1 tarball"}, {"1.7.1"}),
    "omlx": (
        {
            "0.7.3 wheel cp313",
            "0.7.3rc1 wheel cp313",
            "0.7.4.dev1 wheel cp313",
            "0.8.3 wheel cp313",
        },
        {"0.8.3"},
    ),
    "llama_cpp": (
        {"b12061 macos-arm64 tarball", "b12651 macos-arm64 tarball"},
        {"b12651"},
    ),
    "mlx-serve": ({"26.11.1 binary mlx-serve"}, set()),
    "mlx_lm_server": ({"mlx_lm-0.32.2-py3-none-any.whl (PyPI digest)"}, set()),
    "mlx_vlm_server": ({"mlx_vlm-0.8.0-py3-none-any.whl (PyPI digest)"}, {"0.8.0"}),
    "kapitsa": ({"0.2.26 tarball", "0.2.31 tarball"}, {"0.2.31"}),
}


def fill(census: dict) -> dict:
    for engine, (shas, dates) in _NEED.items():
        entry = census.setdefault(engine, {})
        entry.setdefault("latest_date", "2026-11-01T00:00:00Z")
        for key in shas:
            entry.setdefault("sha256", {}).setdefault(key, _H)
        for ver in dates:
            entry.setdefault("release_dates", {}).setdefault(ver, "2026-11-01")
    return census
