"""the image cancel fix (img2img/variations) was never swept to the
controlnet / inpaint / depth-guided pipelines or the /generations control-image branch — a
client disconnect there ran all n diffusions to completion, head-of-line-blocking the serial
MLX executor. Thread cancel_event through each async wrapper → _run_cancellable (thread-safe
flag + late-disconnect watcher) → the sync pipeline's per-step cancel_flag check, and
register + run_with_disconnect_guard in the 4 router handlers.
"""

from __future__ import annotations

import inspect

from yunshu_engine.image_engine import ImageGenEngine
from yunshu_gateway.routers import images


def test_engine_pipelines_check_cancel_flag_per_step():
    for name in (
        "_run_pipeline",
        "_run_inpaint_pipeline",
    ):
        src = inspect.getsource(getattr(ImageGenEngine, name))
        assert "cancel_flag=None" in src, f"{name} missing cancel_flag param"
        # the per-step check lives in the one shared loop; the pipeline hands it the flag
        assert "self._denoise(" in src and "cancel_flag=cancel_flag" in src, (
            f"{name} does not pass cancel_flag to the denoise loop"
        )
    loop = inspect.getsource(ImageGenEngine._denoise)
    assert "cancel_flag is not None and cancel_flag.is_set()" in loop


def test_engine_wrappers_thread_cancel_event():
    for name in (
        "generate_controlled_image",
        "inpaint",
    ):
        src = inspect.getsource(getattr(ImageGenEngine, name))
        assert "cancel_event=None" in src, f"{name} missing cancel_event param"
        assert "self._run_cancellable(_make, cancel_event)" in src, (
            f"{name} not routed via _run_cancellable"
        )


def test_run_cancellable_helper_present():
    src = inspect.getsource(ImageGenEngine._run_cancellable)
    assert "threading.Event()" in src
    assert "_watch" in src
    assert "make_sync(_cancel)" in src


def test_router_handlers_register_and_guard():
    for name in (
        "create_image_edit",
        "create_image_variation",
        "create_image",
    ):
        src = inspect.getsource(getattr(images, name))
        assert "_register_image_cancel(req.model)" in src, (
            f"{name} no cancel registration"
        )
        assert "run_with_disconnect_guard(" in src, f"{name} no disconnect guard"
        assert "_unregister_image_cancel(_img_tracker, _img_id)" in src, (
            f"{name} no cleanup"
        )
