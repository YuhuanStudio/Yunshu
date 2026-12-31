"""Doctor checks of the machine: platform, Python, MLX, memory, package versions."""

from __future__ import annotations

import contextlib
import platform
import sys
from typing import Any, cast

from yunshu_common.extras import AFTER_IMAGEGEN, MFLUX

from .common import Check, _pkg, _sysctl, _vkey

MIN_MACOS = (15, 0)


MIN_PYTHON = (3, 13)


def check_platform() -> list[Check]:
    out = []
    if sys.platform != "darwin" or platform.machine() != "arm64":
        translated = _sysctl("sysctl.proc_translated") == "1"
        if sys.platform == "darwin" and translated:
            out.append(
                Check(
                    "platform",
                    "fail",
                    "Python runs under Rosetta (x86_64) on an Apple Silicon Mac",
                    "Use a native arm64 Python: `uv python install 3.13`, then "
                    "reinstall Yunshu with it.",
                )
            )
        else:
            out.append(
                Check(
                    "platform",
                    "fail",
                    f"{sys.platform} / {platform.machine()}",
                    "Yunshu runs on MLX, which needs a Mac with Apple Silicon.",
                )
            )
        return out
    chip = _sysctl("machdep.cpu.brand_string") or "Apple Silicon"
    out.append(Check("platform", "ok", f"{chip}, arm64"))
    ver = platform.mac_ver()[0]
    try:
        parts = tuple(int(x) for x in ver.split(".")[:2])
        major_minor = (parts + (0,))[:2]
    except ValueError:
        major_minor = (0, 0)
    if major_minor < MIN_MACOS:
        out.append(
            Check(
                "macOS",
                "fail",
                f"macOS {ver}",
                f"MLX 0.33 needs macOS {MIN_MACOS[0]}.{MIN_MACOS[1]} or newer: update macOS. "
                "Yunshu 0.1.9 is the last release that installs on macOS 14.",
            )
        )
    else:
        out.append(Check("macOS", "ok", f"macOS {ver}"))
    return out


def check_python() -> Check:
    v = sys.version_info
    if (v.major, v.minor) < MIN_PYTHON:
        return Check(
            "python",
            "fail",
            f"Python {v.major}.{v.minor}",
            "Yunshu needs Python 3.13+: `uv python install 3.13`.",
        )
    return Check("python", "ok", f"Python {v.major}.{v.minor}.{v.micro}")


def check_mlx() -> tuple[list[Check], dict]:
    """MLX + Metal, and the GPU memory facts later checks need."""
    info: dict = {}
    try:
        import mlx.core as mx
    except Exception as exc:  # noqa: BLE001 - ImportError or a broken wheel
        return [
            Check(
                "mlx",
                "fail",
                f"cannot import mlx: {exc}",
                "Reinstall Yunshu (MLX is a core dependency) with a native arm64 "
                "Python.",
            )
        ], info
    if not mx.metal.is_available():
        return [
            Check(
                "mlx",
                "fail",
                f"MLX {cast(Any, mx).__version__}, Metal not available",
                "Run on the Mac itself (not in a VM or a sandbox without GPU access).",
            )
        ], info
    with contextlib.suppress(Exception):
        info = dict(mx.device_info())
    device = info.get("device_name", "GPU")
    checks = [
        Check("mlx", "ok", f"MLX {cast(Any, mx).__version__} on {device} (Metal)")
    ]
    vlm = _pkg("mlx-vlm")
    lm = _pkg("mlx-lm")
    checks.append(
        Check(
            "mlx-lm",
            "ok" if lm else "fail",
            lm or "not installed",
            "" if lm else "Reinstall Yunshu; mlx-lm is a core dependency.",
        )
    )
    checks.append(
        Check(
            "mlx-vlm",
            "ok" if vlm else "warn",
            vlm or "not installed",
            ""
            if vlm
            else "Vision models and the Qwen3.5 / 3.6 / 3.8 family need the vision "
            "extra: install `yunshu[vision]` (source checkout: `uv sync --extra "
            "vision`).",
        )
    )
    return checks, info


def check_memory(info: dict) -> Check:
    total = info.get("memory_size") or int(_sysctl("hw.memsize") or 0)
    working = info.get("max_recommended_working_set_size")
    if not total:
        return Check("memory", "warn", "unknown", "")
    detail = f"{total / 1024**3:.0f} GiB unified"
    if working:
        detail += f", GPU working set {working / 1024**3:.0f} GiB"
    return Check("memory", "ok", detail)


# Packages whose minimum version is enforced; the minimums themselves come from this
# release's own dependency metadata (pyproject.toml), so they cannot drift.
CHECKED_PACKAGES = (
    "mlx",
    "mlx-lm",
    "mlx-vlm",
    "mlx-audio",
    "llguidance",
    "transformers",
)


def min_versions() -> dict[str, str]:
    """``name -> minimum version`` for CHECKED_PACKAGES, read from the yunshu distribution's
    requirements (a lower version has known breakage, so it is a failure, not a warning)."""
    from importlib.metadata import PackageNotFoundError, requires

    from packaging.requirements import Requirement

    try:
        reqs = requires("yunshu") or []
    except PackageNotFoundError:
        return {}
    out: dict[str, str] = {}
    for line in reqs:
        r = Requirement(line)
        if r.name not in CHECKED_PACKAGES:
            continue
        for spec in r.specifier:
            if spec.operator in (">=", "=="):  # an exact requirement is a floor too
                out[r.name] = spec.version
    return out


# Minimums mirror pyproject.toml; a lower version has known breakage (APC, MTP, llguidance
# schemas), so it is a failure with the upgrade command, not a warning.
MIN_VERSIONS = {
    "mlx": "0.33.0",
    "mlx-lm": "0.32.2",
    "mlx-vlm": "0.8.6",
    "mlx-audio": "0.6.13",
    "llguidance": "1.9.1",
}


# extra name -> (package, what it enables)
EXTRAS = {
    "vision": ("mlx-vlm", "image/video input and the Qwen3.5 / 3.6 / 3.8 family"),
    "audio": ("mlx-audio", "speech-to-text, text-to-speech and the Realtime voice WS"),
}


def check_versions(pkg=_pkg) -> list[Check]:
    """Installed packages below the minimum this release needs."""
    out = []
    # a source tree that is not installed has no metadata: the mirrored floors stand, never "all current"
    for name, minimum in (min_versions() or MIN_VERSIONS).items():
        have = pkg(name)
        if have is None or _vkey(have) >= _vkey(minimum):
            continue
        out.append(
            Check(
                f"version {name}",
                "fail",
                f"{name} {have} < {minimum}",
                f"Upgrade: `uv pip install -U '{name}>={minimum}'` (or reinstall "
                "Yunshu).",
            )
        )
    if not out:
        out.append(
            Check("versions", "ok", "mlx / mlx-lm / mlx-vlm / llguidance current")
        )
    return out


def check_extras(pkg=_pkg) -> list[Check]:
    """Optional extras (what is installed, what each one unlocks) and llguidance."""
    out = []
    for extra, (name, enables) in EXTRAS.items():
        have = pkg(name)
        if name == "mlx-vlm":
            continue  # reported by check_mlx with its own fix text
        out.append(
            Check(
                f"extra {extra}",
                "ok" if have else "warn",
                f"{name} {have}" if have else f"{name} not installed ({enables})",
                "" if have else f"Install `yunshu[{extra}]`.",
            )
        )
    # mflux is added by a command, not by the extra, so an upgrade or reinstall can drop it
    mflux, wanted = pkg("mflux"), MFLUX.partition("==")[2]
    if mflux != wanted and (mflux or pkg("opencv-python")):
        out.append(
            Check(
                "pictures",
                "warn",
                f"mflux {mflux}, this release draws with {wanted}"
                if mflux
                else "mflux not installed (image generation)",
                f"Run `{AFTER_IMAGEGEN}`.",
            )
        )
    llg = pkg("llguidance")
    out.append(
        Check(
            "llguidance",
            "ok" if llg else "fail",
            llg or "not installed",
            ""
            if llg
            else "CFG grammars and JSON schemas beyond the in-house subset need it: "
            "reinstall Yunshu (it is a core dependency).",
        )
    )
    return out
