"""Hardware probes that always ask the GPU, whatever device the caller has made the default.

Kernel modules decide once per process what the GPU can do (lane matmul variant and self-test, NAX / M5
gates, thread limits) and cache the answer in module state. ``device_info()`` and the self-test kernels read
the *default* device, so a probe first made while the default device was the CPU (a CPU unit test, a CPU-side
tool in the same process) cached "portable / not ready" for the whole process and later GPU work silently ran
another arithmetic. Every such probe goes through here: it runs under the GPU stream when Metal exists, so
the cached answer is the hardware's, not the caller's."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import mlx.core as mx


@contextlib.contextmanager
def gpu_scope() -> Iterator[None]:
    """Default device and stream are the GPU inside the block (a no-op without Metal)."""
    try:
        has_gpu = bool(mx.metal.is_available())
    except Exception:  # pragma: no cover - an mlx without the metal module
        has_gpu = False
    if has_gpu:
        with mx.stream(mx.gpu):
            yield
    else:
        yield


def device_info() -> dict[str, Any]:
    """The GPU's ``device_info``."""
    with gpu_scope():
        if hasattr(mx, "device_info"):
            return dict(mx.device_info())
        return dict(mx.metal.device_info())  # pragma: no cover - older mlx


# ── DeviceCaps: the one place that says what this GPU can do ──────────────────────────────────────────────
# Every kernel module used to re-derive "is this an M5 / does it have NAX" from the architecture string with its own rule and cache (docs/research/
# modv2/HW_VARIANTS.md lists them). ``caps()`` reads the hardware once, under the GPU stream, and the modules read the answer.

import dataclasses
import functools
import re

MLX_NAX_MIN = (0, 32, 3)  # the first MLX the NAX arithmetic (nax_prefill, attn_prefill headers) was qualified on
NAX_OS_MIN = (26, 2)  # macOS releases before this do not ship NAX kernels MLX can use
NAX_SYMBOL = b"affine_qmm_t_nax"  # present in mlx.metallib when the wheel carries the NAX kernels
M5_GENERATIONS = (17, 18)  # the fragment layout of the M5 tensor units (lane_m5, qsa_sparse_prefill)


def parse_architecture(architecture: str) -> tuple[int | None, str]:
    """``applegpu_g17s`` -> (17, "s"); anything else -> (None, "")."""
    match = re.fullmatch(r"applegpu_g(\d+)([a-z]+)", architecture or "")
    return (int(match[1]), match[2]) if match else (None, "")


@dataclasses.dataclass(frozen=True)
class DeviceCaps:
    name: str
    architecture: str
    generation: int | None
    suffix: str
    paravirtual: bool
    os_version: tuple[int, ...]
    mlx_version: tuple[int, ...]
    metallib_nax: bool  # the installed mlx.metallib carries the NAX kernels

    @property
    def m5_fragments(self) -> bool:
        """The hardware has the M5 tensor-unit fragment layout (the lane m5 variant, the QSA prefill kernel's header)."""
        return self.generation in M5_GENERATIONS

    @property
    def nax(self) -> bool:
        """MLX's NAX kernels are usable: generation >= 17 (>= 18 for the ``p`` suffix), macOS >= 26.2, and the metallib has them.
        The one definition every module uses (it replaces three that disagreed on the OS and on the generation range)."""
        gen = self.generation
        if gen is None or self.paravirtual:
            return False
        if gen < (18 if self.suffix == "p" else 17):
            return False
        return self.os_version >= NAX_OS_MIN and self.metallib_nax

    @property
    def mlx_nax_qualified(self) -> bool:
        return self.mlx_version >= MLX_NAX_MIN

    @property
    def pre_nax(self) -> bool:
        """A physical GPU without NAX (M1-M4, or an M5 on a macOS that lacks the NAX kernels)."""
        return self.generation is not None and not self.paravirtual and not self.nax

    def fingerprint(self) -> str:
        parts = [f"g{self.generation}{self.suffix}" if self.generation is not None else "gunknown"]
        parts.append("nax" if self.nax else "nonax")
        if self.paravirtual:
            parts.append("paravirtual")
        parts.append("mlx" + ".".join(str(p) for p in self.mlx_version))
        parts.append("macos" + ".".join(str(p) for p in self.os_version))
        return "+".join(parts)


def is_paravirtual(info: dict[str, Any]) -> bool:
    """Apple's VM Metal device, not a physical M1-M5 GPU: both identifiers (OS version and GPU family alone are insufficient)."""
    return info.get("device_name") == "Apple Paravirtual device" and bool(re.fullmatch(r"air64_v\d+", str(info.get("architecture", ""))))


def _version(text: str, width: int) -> tuple[int, ...]:
    out = []
    for part in text.split(".")[:width]:
        digits = re.match(r"\d+", part)
        out.append(int(digits[0]) if digits else 0)
    return tuple(out + [0] * (width - len(out)))


def build_caps(info: dict[str, Any], *, os_version: str, mlx_version: str, metallib_nax: bool) -> DeviceCaps:
    """The caps of a device from its ``device_info`` and the environment (a pure function: synthetic caps in tests)."""
    architecture = str(info.get("architecture", ""))
    generation, suffix = parse_architecture(architecture)
    name = str(info.get("device_name", ""))
    paravirtual = is_paravirtual(info)
    return DeviceCaps(
        name=name,
        architecture=architecture,
        generation=generation,
        suffix=suffix,
        paravirtual=paravirtual,
        os_version=_version(os_version, 2),
        mlx_version=_version(mlx_version, 3),
        metallib_nax=bool(metallib_nax),
    )


def _metallib_has_nax() -> bool:
    from pathlib import Path

    try:
        lib = Path(mx.__file__).parent / "lib" / "mlx.metallib"
        return lib.is_file() and NAX_SYMBOL in lib.read_bytes()
    except Exception:
        return False


@functools.cache
def caps() -> DeviceCaps:
    """The device's caps, read once per process (always the GPU's, whatever the caller's default device is)."""
    import importlib.metadata
    import platform

    try:
        info = device_info()
    except Exception:
        info = {}
    try:
        mlx = importlib.metadata.version("mlx")
    except Exception:
        mlx = "0"
    return build_caps(info, os_version=platform.mac_ver()[0] or "0", mlx_version=mlx, metallib_nax=_metallib_has_nax())


def reset_caps_for_tests() -> None:
    caps.cache_clear()
