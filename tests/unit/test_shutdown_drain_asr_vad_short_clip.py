"""+ 952: gateway shutdown-drain reliability + ASR VAD short-clip gate.

(HIGH): the shutdown drain awaited a one-shot asyncio.Event that, once .set() (the
  active-request count touched 0 at ANY point in the server's life), stayed set forever — so
  _drain_event.wait() returned IMMEDIATELY even with a request in-flight at shutdown, letting
  engine.stop() tear the model out from under a running generation. Poll the LIVE counter.
the ASR VAD pre-gate required ~3 consecutive loud frames (streaming turn-detection
  latch), so a short utterance (<~90ms) never latched → the file returned an empty transcript
  on real speech. For a one-shot file gate, any single clearly-loud frame proceeds.
"""

from __future__ import annotations

import inspect

from tests.support.gateway_registry import registry


def test_shutdown_waits_for_live_counter(monkeypatch):
    """A request in flight at shutdown holds the drain until it ends or the timeout passes."""
    import asyncio
    import time

    from yunshu_gateway import lifespan as lf
    from yunshu_gateway.guards import active
    from yunshu_gateway.main import app

    monkeypatch.setattr(lf, "DEFAULT_MODEL", None)
    monkeypatch.setattr(registry(), "engine", None)  # never stop another test's engine
    monkeypatch.setattr(registry(), "model_manager", None)
    monkeypatch.setenv("YUNSHU_OMNI_PRELOAD", "0")
    monkeypatch.setenv("YUNSHU_DRAIN_TIMEOUT", "0.4")
    seen = {}

    async def run():
        async with lf.lifespan(app):
            active.enter()
            active.drained.set()  # the count touched 0 earlier: a one-shot event stays set
            seen["t0"] = time.monotonic()
        seen["waited"] = time.monotonic() - seen["t0"]

    asyncio.run(run())
    assert seen["waited"] >= 0.35
    assert active.count == 0


def test_vad_energy_fallback_in_source():
    from yunshu_engine import asr_engine

    src = inspect.getsource(asr_engine.ASREngine.transcribe)
    assert "vad_result.energy > self._vad.threshold" in src


def test_short_loud_frame_has_energy_above_threshold():
    # a single loud frame must register energy above the base threshold (so the gate
    # proceeds even though the 3-frame latch hasn't engaged).
    import numpy as np

    from yunshu_engine.vad import EnergyVAD

    vad = EnergyVAD()
    sr = vad.sample_rate
    n = int(sr * vad.frame_duration_ms / 1000)
    loud = (np.ones(n, dtype=np.float32) * 0.5 * 32767).astype(np.int16).tobytes()
    r = vad.process_frame(loud, sample_rate=sr)
    # one frame → not yet latched as is_speech, but energy is well above the base threshold
    assert r.energy > vad.threshold
    # and a silent frame stays below
    quiet = (np.zeros(n, dtype=np.float32)).astype(np.int16).tobytes()
    assert vad.process_frame(quiet, sample_rate=sr).energy <= vad.threshold
