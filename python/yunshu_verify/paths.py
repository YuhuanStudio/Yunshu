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


def _main_checkout() -> str:
    """The main checkout: from $VERIFY_MAIN_CHECKOUT, else through git's common dir (a worktree finds its main)."""
    env = os.environ.get("VERIFY_MAIN_CHECKOUT")
    if env:
        return env
    here = Path(__file__).resolve().parents[2]
    try:
        import subprocess

        common = subprocess.run(
            [
                "git",
                "-C",
                str(here),
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        return str(Path(common).parent)
    except Exception:
        return str(here)


MAIN_CHECKOUT = _main_checkout()


def _helper() -> str:
    """Whose Mac helps is this machine's business: ``git config yunshu.m3-host user@address``, never a file of the repository."""
    try:
        import subprocess

        return subprocess.run(
            ["git", "-C", MAIN_CHECKOUT, "config", "--get", "yunshu.m3-host"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except Exception:
        return ""


# Helper Mac (m3run / gpuq_remote). The helper keeps its Yunshu checkout at the same path as this machine's.
M3_HOST = os.environ.get("M3_HOST") or _helper()
M3_REPO = os.environ.get("M3_REPO", MAIN_CHECKOUT)
MODEL_ROOTS = (str(MODELS_PRIMARY), str(MODELS_SECONDARY))
DATASETS = Path(os.environ.get("YV_DATASETS", "/Volumes/P5Plus/datasets"))
TINY_ROOT = MODELS_SECONDARY / "tiny"  # `tiny://<arch>` resolves to TINY_ROOT/<arch>
H3_AUX = (
    MODELS_SECONDARY / "H3-aux"
)  # MiniMax-H3 text encoder, VAEs and 8-bit DiT shards (SPEC-41)
REFERENCE_ROOT = os.environ.get("REFSYNC_ROOT", "/Volumes/Micron/yunshu-reference")
GATE_FLASHNEXT = os.environ.get(
    "M_FLASHNEXT", str(MODELS_SECONDARY / "Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp")
)
GATE_GEMMA_E2B = os.environ.get(
    "M_GEMMA_E2B", str(MODELS_PRIMARY / "gemma-4-e2b-it-4bit")
)
FLAGSHIP_MODEL = os.environ.get(
    "YV_FLAGSHIP_MODEL", str(MODELS_PRIMARY / "Jundot/Qwen3.8-27B-oQ4e-mtp")
)
FLAGSHIP_DRAFT = os.environ.get(
    "YV_FLAGSHIP_DRAFT", str(MODELS_PRIMARY / "incoai/Qwen3.8-27B-DFlash2")
)
PYTHON = os.environ.get("YV_PYTHON", str(Path(MAIN_CHECKOUT) / ".venv/bin/python"))
TEST_CACHE = Path(os.environ.get("YV_TEST_CACHE", "/Volumes/P5Plus/yunshu-test-cache"))
PERIPH_TOOLS = os.environ.get("YV_RANDOM_TOOLS", str(BUILD_ROOT / "periph-pytools"))
SVC_FIXTURES = Path(os.environ.get("SVC_FIXTURES", str(BUILD_ROOT / "svc/fixtures")))
ZIMAGE_MODEL = os.environ.get(
    "SVC_ZIMAGE", str(MODELS_PRIMARY / "Z-Image-Turbo-mflux-4bit")
)
# the code sandbox (srt + node) the HumanEval grader runs in
SRT_BIN = BUILD_ROOT / "srt/node_modules/.bin"
KLD_CORPUS = BUILD_ROOT / "kld-corpus"
UPSTREAM_SCAN = Path(os.environ.get("VENDOR_SCAN_DIR") or BUILD_ROOT / "upstream-scan")
TEST_ENVS = Path(os.environ.get("YV_TEST_ENVS", "/Volumes/P5Plus/yunshu-test-envs"))
FULLCMP_ROOT = Path(
    os.environ.get("YV_FULLCMP_ROOT", str(MODELS_SECONDARY.parent / "yunshu-fullcmp"))
)
COMPETITORS = BUILD_ROOT / "competitors"
CODEX_DIR = BUILD_ROOT / "codex"
MLXMAIN_WHEELS = BUILD_ROOT / "mlxmain-wheels"
# SSD prefix-cache tier of the bench runs
APC_ROOT = Path(
    os.environ.get("YV_APC_ROOT", str(MODELS_SECONDARY.parent / "yunshu-apc"))
)
# throwaway work dirs of research scripts
SCRATCH_ROOT = Path(
    os.environ.get("YV_SCRATCH_ROOT", str(MODELS_SECONDARY.parent / "tmp"))
)
VENVS = Path(os.environ.get("YV_VENVS", str(MODELS_PRIMARY.parent / "venvs")))
HF_CACHE = Path(os.environ.get("YV_HF_CACHE", str(MODELS_PRIMARY.parent / "hf-cache")))
GPUQ_BIN = str(Path(MAIN_CHECKOUT) / "scripts/dev/gpuq")


def shell_exports() -> str:
    """``eval "$(python3 python/yunshu_verify/paths.py --sh)"`` gives shell scripts the same values."""
    import shlex

    names = {
        "YVP_BUILD_ROOT": BUILD_ROOT,
        "YVP_GPUQ_DIR": os.environ.get("GPUQ_DIR", GPUQ_DIR_DEFAULT),
        "YVP_MODELS_PRIMARY": MODELS_PRIMARY,
        "YVP_MODELS_SECONDARY": MODELS_SECONDARY,
        "YVP_MAIN_CHECKOUT": MAIN_CHECKOUT,
        "YVP_PYTHON": PYTHON,
        "YVP_TEST_CACHE": TEST_CACHE,
        "YVP_PERIPH_TOOLS": PERIPH_TOOLS,
        "YVP_REFERENCE_ROOT": REFERENCE_ROOT,
        "YVP_M_FLASHNEXT": GATE_FLASHNEXT,
        "YVP_M_GEMMA_E2B": GATE_GEMMA_E2B,
        "YVP_MLXMAIN_WHEELS": MLXMAIN_WHEELS,
        "YVP_RESULTS": RESULTS,
        "YVP_FLAGSHIP_MODEL": FLAGSHIP_MODEL,
        "YVP_M3_HOST": M3_HOST,
        "YVP_M3_REPO": M3_REPO,
    }
    return "\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in names.items())


if __name__ == "__main__":
    import sys

    if "--sh" in sys.argv:
        print(shell_exports())
