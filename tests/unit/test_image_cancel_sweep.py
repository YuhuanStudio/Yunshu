"""The per-step cancel check inside the real denoise loop (needs a GPU to run, so it stays a source test).
The engine wrappers' cancel plumbing and the router handlers' disconnect guard are behaviour tests in
test_image_cancel.py and test_image_cancel_wiring.py."""

from __future__ import annotations

import inspect

from yunshu_engine.image_engine import ImageGenEngine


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
    loop = inspect.getsource(ImageGenEngine._step)
    assert "cancel_flag is not None and row.cancel_flag.is_set()" in loop.replace(
        "row.cancel_flag is not None", "cancel_flag is not None"
    )
