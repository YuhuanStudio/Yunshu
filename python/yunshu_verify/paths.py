"""Where the verify tool's machine-level directories live: the only place a volume or home path is written.

Each root can be moved with one environment variable; everything else derives from them. The repo itself is
``REPO_ROOT`` (``yunshu_verify.REPO_ROOT``), never a literal."""

from __future__ import annotations

import os
from pathlib import Path

BUILD_ROOT = Path(os.environ.get("YV_BUILD_ROOT", "/Volumes/P5Plus/yunshu-build"))
RESULTS = BUILD_ROOT / "verify-results"
SNAPSHOTS = BUILD_ROOT / "snapshots"
METALRT = BUILD_ROOT / "metalrt"
M3SWEEP = BUILD_ROOT / "m3sweep"
AUDIT_PARITY = BUILD_ROOT / "lead/audit_1124/PARITY.tsv"

GPUQ_DIR_DEFAULT = "/Volumes/P5Plus/yunshu-gpuq"  # callers read $GPUQ_DIR at call time
MODELS_PRIMARY = Path(os.environ.get("YV_MODELS_PRIMARY", "/Volumes/P5Plus/models"))
MODELS_SECONDARY = Path(os.environ.get("YV_MODELS_SECONDARY", "/Volumes/Micron/models"))
KLD_CACHE = Path(os.environ.get("YV_KLD_CACHE", "/Volumes/Micron/yunshu-kld-cache"))
PAIRED_PY = os.environ.get(
    "PAIRED_PY", "/Volumes/P5Plus/yunshu-test-envs/paired-eval/bin/python"
)
MAIN_CHECKOUT = os.environ.get(
    "VERIFY_MAIN_CHECKOUT", "/Users/yuhuan/Documents/YuhuanStudio/Yunshu"
)
