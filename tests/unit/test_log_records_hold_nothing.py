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


def test_the_printed_log_is_the_same_and_other_loggers_are_untouched():
    try:
        try:
            raise ValueError("cause")
        except ValueError as cause:
            raise KeyError("effect") from cause
    except KeyError as exc:
        info = (type(exc), exc, exc.__traceback__)

    def printed(name: str) -> str:
        record = logging.getLogger(name).makeRecord(
            name, logging.ERROR, __file__, 1, "failed", (), info
        )
        out = logging.Formatter("%(message)s").format(record)
        return out

    ours, theirs = printed("yunshu_engine.x"), printed("someone_else")
    assert ours == theirs and "ValueError: cause" in ours and "direct cause" in ours
    other = logging.getLogger("someone_else").makeRecord(
        "someone_else", logging.ERROR, __file__, 1, "failed", (), info
    )
    assert other.exc_info is info or other.exc_info[2] is info[2]


def test_make_log_record_pickle_and_a_second_wrapper():
    import pickle

    from yunshu_engine import log_records

    assert logging.makeLogRecord({"msg": "x"}).msg == "x"  # passes name None
    record = logging.getLogger("yunshu_engine.t").makeRecord(
        "yunshu_engine.t", 40, __file__, 1, "%s", (KeyError("k"),), None
    )
    assert str(pickle.loads(pickle.dumps(record.args[0]))) == "'k'"
    previous = logging.getLogRecordFactory()
    try:
        # somebody wraps ours; ours is installed over theirs again
        logging.setLogRecordFactory(lambda *a, **k: previous(*a, **k))
        log_records.install()
        try:
            raise ValueError("deep")
        except ValueError as exc:
            info = (type(exc), exc, exc.__traceback__)
        made = logging.getLogger("yunshu_engine.t").makeRecord(
            "yunshu_engine.t", 40, __file__, 1, "m", (), info
        )
        assert "Traceback" in made.exc_text and "raise ValueError" in made.exc_text
    finally:
        logging.setLogRecordFactory(previous)
