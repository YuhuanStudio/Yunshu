"""Hardware probes that always ask the GPU, whatever device the caller has made the default.

Kernel modules decide once per process what the GPU can do (lane matmul variant and self-test, NAX / M5
gates, thread limits) and cache the answer in module state. ``device_info()`` and the self-test kernels read
the *default* device, so a probe first made while the default device was the CPU (a CPU unit test, a CPU-side
tool in the same process) cached "portable / not ready" for the whole process and later GPU work silently ran
another arithmetic. Every such probe goes through here: it runs under the GPU stream when Metal exists, so
the cached answer is the hardware's, not the caller's."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import Any


@contextlib.contextmanager
def gpu_scope() -> Iterator[None]:
    """Default device and stream are the GPU inside the block (a no-op without Metal)."""
    import mlx.core as mx  # lazy: importing this module (DeviceCaps, build_caps) must not need MLX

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
    import mlx.core as mx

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

MLX_NAX_MIN = (
    0,
    32,
    3,
)  # the first MLX the NAX arithmetic (nax_prefill, attn_prefill headers) was qualified on
NAX_OS_MIN = (26, 2)  # macOS releases before this do not ship NAX kernels MLX can use
NAX_SYMBOL = b"affine_qmm_t_nax"  # present in mlx.metallib when the wheel carries the NAX kernels
M5_GENERATIONS = (
    17,
    18,
)  # the fragment layout of the M5 tensor units (lane_m5, qsa_sparse_prefill)


def parse_architecture(architecture: str) -> tuple[int | None, str]:
    """``applegpu_g17s`` -> (17, "s"); anything else -> (None, "")."""
    match = re.fullmatch(r"applegpu_g(\d+)([a-z]*)", architecture or "")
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
    def nax_qualified(self) -> bool:
        """NAX usable AND on a generation our NAX kernels were measured on (17 / 18) AND an MLX they were qualified on: the gate of
        ``nax_prefill`` / ``attn_prefill``. An unmeasured generation (19+) is NAX for MLX but fails closed for our kernels."""
        return self.nax and self.m5_fragments and self.mlx_nax_qualified

    @property
    def pre_nax(self) -> bool:
        """A physical GPU without NAX (M1-M4, or an M5 on a macOS that lacks the NAX kernels)."""
        return self.generation is not None and not self.paravirtual and not self.nax

    @property
    def threadgroup_capped(self) -> bool:
        """Whether this GPU caps threadgroups below the 1024 threads a kernel with its work
        distribution baked in launches. g13/g14 (M1/M2) cap high-register pipelines at 896 —
        omlx e03190e3 (#5089) saw their 1024-thread combine launches fail there and keep those
        GPUs on the stock path; M3 (g15) and later give every pipeline 1024 (the
        tf_flash_next/threads.py probe boundary). An unknown generation reads False — status quo
        (the paravirtual device reports none, and the generic layer it serves runs no Qwen4
        kernel)."""
        return self.generation in (13, 14)

    def fingerprint(self) -> str:
        parts = [
            f"g{self.generation}{self.suffix}"
            if self.generation is not None
            else "gunknown"
        ]
        parts.append("nax" if self.nax else "nonax")
        if self.paravirtual:
            parts.append("paravirtual")
        parts.append("mlx" + ".".join(str(p) for p in self.mlx_version))
        parts.append("macos" + ".".join(str(p) for p in self.os_version))
        return "+".join(parts)


def is_paravirtual(info: dict[str, Any]) -> bool:
    """Apple's VM Metal device, not a physical M1-M5 GPU: both identifiers (OS version and GPU family alone are insufficient)."""
    return info.get("device_name") == "Apple Paravirtual device" and bool(
        re.fullmatch(r"air64_v\d+", str(info.get("architecture", "")))
    )


def _version(text: str, width: int) -> tuple[int, ...]:
    out = []
    for part in text.split(".")[:width]:
        digits = re.match(r"\d+", part)
        out.append(int(digits[0]) if digits else 0)
    return tuple(out + [0] * (width - len(out)))


def build_caps(
    info: dict[str, Any], *, os_version: str, mlx_version: str, metallib_nax: bool
) -> DeviceCaps:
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
        import mlx.core as mx

        lib = Path(mx.__file__).parent / "lib" / "mlx.metallib"
        return lib.is_file() and NAX_SYMBOL in lib.read_bytes()
    except Exception:
        return False


@functools.cache
def _read_caps() -> DeviceCaps:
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
    return build_caps(
        info,
        os_version=platform.mac_ver()[0] or "0",
        mlx_version=mlx,
        metallib_nax=_metallib_has_nax(),
    )


_CERTS: dict[str, bool] = {}


def caps() -> DeviceCaps:
    """The device's caps, read once per process (always the GPU's, whatever the caller's default device is)."""
    return _read_caps()


def _cert_file():
    from .. import paths

    return paths.home() / "cache" / "device_certs.json"


def certified(name: str, run: Callable[[], bool], *, version: str = "1") -> bool:
    """Run a hardware self-test once per device + OS + MLX (``DeviceCaps.fingerprint``) and remember a PASS.

    The result is memoised in the process and a pass is also stored in ``~/.yunshu/cache/device_certs.json`` under
    ``fingerprint|name|version``, so a restart does not recompile the probe kernels; a failure is never stored (a transient
    GPU error must not disable a kernel until the OS or MLX changes). ``version`` invalidates stored passes when the self-test changes.
    """
    import json
    import os

    key = f"{caps().fingerprint()}|{name}|{version}"
    if key in _CERTS:
        return _CERTS[key]
    path = _cert_file()
    try:
        if json.loads(path.read_text()).get(key) is True:
            _CERTS[key] = True
            return True
    except (OSError, ValueError, AttributeError):
        pass
    with gpu_scope():
        ok = bool(run())
    _CERTS[key] = ok
    if ok:
        try:
            try:
                stored = json.loads(path.read_text())
            except (OSError, ValueError):
                stored = {}
            stored[key] = True
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(stored, indent=1))
            os.replace(tmp, path)
        except OSError:
            pass
    return ok


def recall(name: str, *, version: str = "1") -> Any:
    """The value ``remember`` stored under ``fingerprint|name|version`` in ``device_certs.json`` (KeyError when absent)."""
    import json

    value = json.loads(_cert_file().read_text())[
        f"{caps().fingerprint()}|{name}|{version}"
    ]
    if value is True:
        raise KeyError(name)
    return value


def recall_like(prefix: str) -> list[Any]:
    """Every value ``remember`` stored on this device under a name starting with ``prefix``, oldest first."""
    import json

    try:
        stored = json.loads(_cert_file().read_text())
    except (OSError, ValueError):
        return []
    head = f"{caps().fingerprint()}|{prefix}"
    return [v for k, v in stored.items() if k.startswith(head) and v is not True]


def remember(name: str, value: Any, *, version: str = "1") -> None:
    """Keep a measured value (any JSON) beside the self-test passes, per device + OS + MLX (``DeviceCaps.fingerprint``): the
    pattern of ``certified`` for answers that are not a pass / fail (a spec choice per checkpoint)."""
    import json
    import os

    path = _cert_file()
    try:
        try:
            stored = json.loads(path.read_text())
        except (OSError, ValueError):
            stored = {}
        stored[f"{caps().fingerprint()}|{name}|{version}"] = value
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(stored, indent=1))
        os.replace(tmp, path)
    except OSError:
        pass


def nax_note(c: DeviceCaps) -> str | None:
    """The one-line startup note when the chip is M5-class but its NAX kernels are unusable, else None."""
    if not c.m5_fragments or c.paravirtual or c.nax:
        return None
    if c.os_version < NAX_OS_MIN:
        found = ".".join(str(p) for p in c.os_version)
        return f"NAX disabled: macOS {'.'.join(str(p) for p in NAX_OS_MIN)}+ required (found {found}) \u2014 update macOS for full speed"
    if not c.metallib_nax:
        return "NAX disabled: the installed MLX has no NAX kernels \u2014 update MLX for full speed"
    return None


_NOTE_LOGGED: list[bool] = []


def log_nax_note() -> str | None:
    """Log ``nax_note`` once per process (a warning: the engine runs, slower); returns the note."""
    import logging

    note = nax_note(caps())
    if note and not _NOTE_LOGGED:
        _NOTE_LOGGED.append(True)
        logging.getLogger(__name__).warning(note)
    return note


def reset_caps_for_tests() -> None:
    _read_caps.cache_clear()
    _CERTS.clear()
    _NOTE_LOGGED.clear()
