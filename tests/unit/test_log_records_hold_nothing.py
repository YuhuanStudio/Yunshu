"""A kept log record must not keep the frames it was written from (and with them an unloaded model)."""

from __future__ import annotations

import gc
import logging
import weakref

import yunshu_engine  # noqa: F401 - installs the record factory


class _Model:
    pass


class _Keep(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)


def test_no_record_keeps_a_frame():
    log = logging.getLogger("yunshu_engine.test_records")
    keep = _Keep()
    log.addHandler(keep)
    refs: list[weakref.ref] = []

    def work():
        model = _Model()  # a local of a frame on the traceback
        refs.append(weakref.ref(model))
        try:
            raise KeyError("lost")
        except KeyError as exc:
            log.warning("one failed", exc_info=True)
            log.exception("two failed")
            log.error("three %s / %r", exc, exc)
            log.error(exc)

    try:
        work()
        gc.collect()
        assert refs[0]() is None, "a record kept the frame that logged it"
    finally:
        log.removeHandler(keep)
    text = [logging.Formatter().format(r) for r in keep.records]
    assert "Traceback" in text[0] and "KeyError: 'lost'" in text[0]
    assert keep.records[0].exc_info[0] is KeyError
    assert text[2] == "three 'lost' / KeyError('lost')" and text[3] == "'lost'"
