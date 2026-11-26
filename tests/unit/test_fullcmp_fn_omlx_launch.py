"""The Flash-Next oMLX cell runs the pinned 0.8.3 binary with the 0.8.3 settings-file version (the old recipe pointed
at an unpinned 0.7.1.dev1 'latest' env, 11-26)."""

from __future__ import annotations

import json

from tests.support.harness_path import use_harness

use_harness()
import bench_engines as be  # noqa: E402


def test_fn_omlx_launch_uses_the_083_binary_and_settings_version():
    launch = be.build_launch(
        "fn-omlx-latest", 18990, "/tmp/h", {}, ctx_tokens=9216, parallel=1
    )
    assert launch.cmd[0] == be.OMLX_BIN_083
    (settings,) = [
        v for k, v in launch.files.items() if k.endswith("model_settings.json")
    ]
    cfg = json.loads(settings)
    assert cfg["version"] == be.OMLX_SETTINGS_VERSION["omlx-0.8.3"]
    assert list(cfg["models"].values()) == [{"mtp_enabled": True}]
    assert be.STATIC_VERSIONS["fn-omlx-latest"][0] == "0.8.3"
    assert be.OMLX_BIN_083 in be.required_paths("fn-omlx-latest")
