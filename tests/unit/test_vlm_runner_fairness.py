"""R11: the batch runner decodes in single-step slices on the shared MLX executor, so another
modality's work (ASR, TTS, OCR) queued during a long generation runs after at most one
slice, not after the whole generation."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from tests.support.vlm_runner_batching_support import FakeDriver, runner  # noqa: F401,F811

STEP_S = 0.01


class _SlowDriver(FakeDriver):
    def step(self):
        time.sleep(STEP_S)
        return super().step()


def test_other_modality_waits_one_slice_not_the_whole_generation(runner):  # noqa: F811
    runner.driver = _SlowDriver()
    ex = ThreadPoolExecutor(max_workers=1)
    runner._executor = ex
    tokens: list[int] = []

    def consume():
        tokens.extend(runner.iter_tokens([1, 2, 3], max_tokens=200, prompt_kwargs={}))

    t = threading.Thread(target=consume, daemon=True)
    t.start()
    time.sleep(0.15)  # well inside the 200-step (about 2 s) generation
    queued = time.perf_counter()
    other = ex.submit(time.perf_counter)  # an ASR / TTS call reaching the executor
    waited = other.result(timeout=5) - queued
    assert t.is_alive(), (
        "the generation must still be running for this to mean anything"
    )
    assert waited < 20 * STEP_S, f"waited {waited:.3f}s behind the generation"
    t.join(120)  # generous: slow when tests run on efficiency cores
    assert len(tokens) == 200
    ex.shutdown(wait=True)
