"""``YUNSHU_TEST_CPU=1``: the suite on the CPU (scripts/dev/cputest sets it).

MLX reads no environment variable for its device (``MLX_DEFAULT_DEVICE`` does nothing): the default is the GPU wherever
Metal is compiled in, every thread's streams follow that one process-wide default, and code that names ``mx.gpu`` or
runs a ``metal_kernel`` uses the GPU whatever the default is. So the switch sets the default, answers "no Metal" to the
skip conditions, and turns each explicit request for the GPU into a skip of the test that made it.
"""

from __future__ import annotations

import os

ENV = "YUNSHU_TEST_CPU"
REASON = "needs Metal (CPU-only run, YUNSHU_TEST_CPU=1)"


def requested(environ=None) -> bool:
    return (os.environ if environ is None else environ).get(ENV) == "1"


def activate() -> bool:
    """Apply the switch when asked; False without it or without MLX."""
    if not requested():
        return False
    try:
        import mlx.core as mx
    except ImportError:
        return False
    import pytest

    def needs_metal():
        pytest.skip(REASON, allow_module_level=True)

    def on_gpu(where) -> bool:
        device = getattr(where, "device", where)  # a Stream carries its device
        kind = getattr(device, "type", None)
        # a thread-local stream carries neither: its device was checked when it was made (and a DeviceType cannot be
        # compared with None)
        return kind is not None and kind == mx.DeviceType.gpu

    def guarded(function):
        def call(where, *args, **kwargs):
            if on_gpu(where):
                needs_metal()
            return function(where, *args, **kwargs)

        return call

    mx.set_default_device(mx.cpu)
    for name in (
        "set_default_device",
        "stream",
        "new_stream",
        "new_thread_local_stream",
    ):
        if hasattr(mx, name):
            setattr(mx, name, guarded(getattr(mx, name)))
    mx.metal.is_available = lambda: False
    # a kernel may be built at import time; running one is what needs the GPU
    mx.fast.metal_kernel = lambda *a, **k: lambda *args, **kwargs: needs_metal()
    return True
