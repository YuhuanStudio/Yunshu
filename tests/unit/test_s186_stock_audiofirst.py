"""The SPEC-186 audio-first proof's own fail-closed parts (CPU-only).

The proof hands the engine-rendered audio-first string to stock mlx-vlm and asserts the string reaches the
processor byte-identical. Two pieces are testable without a GPU: the capture that records the first text
the processor class sees, and the order-clip lookup that fails closed unless exactly one clip matches.
"""

from __future__ import annotations

import inspect

from tests.support.harness_path import harness_path, load_script


def _script():
    return load_script(
        "s186_stock_audiofirst", harness_path("s186_stock_audiofirst.py")
    )


class _FakeProcessor:
    def __init__(self):
        self.calls = 0

    def __call__(self, text=None, audio=None):
        self.calls += 1
        return f"out{self.calls}"


def test_capture_records_the_first_text_and_restores_the_class():
    m = _script()
    proc = _FakeProcessor()
    orig = type(proc).__call__
    with m._TextCapture(proc) as cap:
        assert proc(text="the-render") == "out1"
        assert proc(text="the-other") == "out2"
        assert cap.captured == "the-render"
        assert proc.calls == 2
    assert type(proc).__call__ is orig
    assert proc(text="again") == "out3"
    assert cap.captured == "the-render"


def test_capture_keeps_the_signature_so_audio_stays_passable():
    # The first GPU run of this proof died inside mlx_vlm's process_inputs: it inspects the class
    # __call__ signature to decide whether it may forward the audio parameter, and an opaque
    # (*args, **kwargs) spy made it raise "does not support audio parameter". The capture must be
    # signature-transparent while it is installed.
    m = _script()
    proc = _FakeProcessor()
    with m._TextCapture(proc):
        params = inspect.signature(proc).parameters
        assert "audio" in params, "the spy hid audio from inspect.signature"
        assert "text" in params
    assert "audio" in inspect.signature(proc).parameters


def test_capture_unwraps_a_single_element_list():
    m = _script()
    proc = _FakeProcessor()
    with m._TextCapture(proc) as cap:
        proc(text=["the-render"])
        assert cap.captured == "the-render"


def test_find_order_clip_fails_closed():
    m = _script()
    rows = [
        {"file": "/data/libri/031.wav", "ref": "A", "sec": 1.0},
        {"file": "/data/libri/032.wav", "ref": "B", "sec": 9.24},
    ]
    assert m.find_order_clip(rows, "032")["ref"] == "B"
    for stem in ("099", "03"):
        try:
            m.find_order_clip(rows, stem)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"order clip {stem!r} did not fail closed")
    rows.append({"file": "/data/libri/032.wav", "ref": "C", "sec": 1.0})
    try:
        m.find_order_clip(rows, "032")
    except SystemExit:
        pass
    else:
        raise AssertionError("a duplicated order clip did not fail closed")
