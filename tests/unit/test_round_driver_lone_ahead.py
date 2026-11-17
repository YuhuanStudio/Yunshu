"""Cross-step pipelining of plain decode rows (one ``_decode_step``): which rows pipeline, how the queued
forward is committed or dropped, and that only the token is evaluated."""

from types import SimpleNamespace as NS

import pytest

from yunshu_engine.round_driver import driver as dm
from yunshu_engine.round_driver.driver import RoundDriver


def _row(max_tokens=100, **over):
    row = NS(
        generic=False,
        ngram=None,
        force=[],
        penalty=None,
        ahead=None,
        ahead_logged=False,
        finished=False,
        generated=0,
        pending=1,
        req=NS(
            guide=None,
            processors=[],
            budget=None,
            sampling=None,
            logprobs=False,
            max_tokens=max_tokens,
        ),
    )
    for k, v in over.items():
        setattr(row.req if k in vars(row.req) else row, k, v)
    return row


class Batch:
    def __init__(self, rows):
        self.rows, self.commits, self.dropped, self.forwards = rows, [], 0, []

    def commit_window(self, row, path):
        self._kept = [*getattr(self, "_kept", []), len(path)]

    def begin_window(self, row, n):
        return None

    def abort(self):
        return None

    def end_window(self):
        self.commits.append(self._kept)
        self._kept = []

    def drop_open(self):
        self.dropped += 1

    def forward(self, lens, tokens):
        self.forwards.append((list(lens), tokens))
        return "hidden"


def _driver(rows, **over):
    d = NS(
        dflash=None,
        head=None,
        rows=rows,
        batch=Batch(list(rows)),
        _open=False,
        ahead_steps=0,
        steps=0,
        released=[],
    )
    d._release = lambda gone: d.released.extend(gone)
    for k, v in over.items():
        setattr(d, k, v)
    for n in (
        "_pipeline_blockers",
        "_pipeline_ok",
        "_close_open",
        "_drop_ahead",
        "_settle_ahead",
        "_queue_ahead",
        "_forward",
    ):
        setattr(d, n, getattr(RoundDriver, n).__get__(d))
    return d


def test_plain_rows_pipeline_for_any_row_count():
    for n in (1, 3):
        assert _driver([_row() for _ in range(n)])._pipeline_blockers() == []


@pytest.mark.parametrize(
    "over,name",
    [
        ({"sampling": object()}, "sampling"),
        ({"processors": [1]}, "processors"),
        ({"guide": object()}, "guide"),
        ({"budget": object()}, "budget"),
        ({"logprobs": 1}, "logprobs"),
        ({"force": [5]}, "force"),
        ({"penalty": object()}, "penalty"),
        ({"ngram": object()}, "ngram"),
    ],
)
def test_one_host_dependent_row_blocks_the_step(over, name):
    d = _driver([_row(), _row(**over)])
    assert d._pipeline_blockers() == [name]


def test_drafters_and_unjoined_rows_block():
    assert _driver([_row()], head=object())._pipeline_blockers() == ["head"]
    assert _driver([_row()], dflash=object())._pipeline_blockers() == ["dflash"]
    d = _driver([_row(), _row()])
    d.batch.rows = d.batch.rows[:1]
    assert d._pipeline_blockers() == ["batch"]


def test_blocker_logged_once_for_a_lone_row(caplog):
    d = _driver([_row(sampling=object())])
    with caplog.at_level("INFO"):
        assert not d._pipeline_ok()
        assert not d._pipeline_ok()
    assert sum("not pipelined: sampling" in r.message for r in caplog.records) == 1


class Tok:
    def __init__(self, v):
        self.v = v

    def reshape(self, _):
        return self

    def astype(self, _):
        return self

    def tolist(self):
        return [p.v for p in self.v] if isinstance(self.v, list) else [self.v]


def _stub_mx(mp, seen):
    mp.setattr(dm.mx, "async_eval", lambda *a: seen.append(a))
    mp.setattr(dm.mx, "concatenate", lambda parts: Tok(parts))


def test_queue_ahead_commits_whole_and_leaves_the_next_forward_open(monkeypatch):
    rows = [_row(), _row()]
    d = _driver(rows)
    d._open = True
    seen: list = []
    _stub_mx(monkeypatch, seen)
    toks = [Tok(7), Tok(8)]
    nxt = [Tok(17), Tok(18)]
    d._draw = lambda items, hidden: [
        (it, t, None) for it, t in zip(items, nxt, strict=True)
    ]
    d._queue_ahead(rows, [(None, t, None) for t in toks])
    assert d.batch.commits == [[1, 1]] and d._open
    assert [r.ahead for r in rows] == nxt
    assert d.batch.forwards[0][0] == [1, 1]
    # the tokens only are evaluated, never the cache arrays
    assert all(not hasattr(a, "arrays") for out in seen for a in out)


def test_queue_ahead_skips_the_forward_when_every_row_ends(monkeypatch):
    rows = [_row(max_tokens=3, generated=2)]
    d = _driver(rows)
    d._open = True
    _stub_mx(monkeypatch, [])
    d._queue_ahead(rows, [(None, Tok(7), None)])
    assert not d.batch.forwards and not d._open and rows[0].ahead is None


def test_finish_without_survivors_drops_the_open_forward():
    rows = [_row()]
    d = _driver(rows)
    d._open = True
    rows[0].ahead = Tok(1)
    d._drop_ahead(rows)
    assert d.batch.dropped == 1 and not d.batch.commits and rows[0].ahead is None


def test_one_row_leaving_keeps_the_others_queued_step():
    a, b = _row(), _row()
    a.ahead, b.ahead = Tok(1), Tok(2)
    d = _driver([a, b])
    d._open = True
    d._drop_ahead([a])
    assert d.batch.commits == [[1, 1]] and not d.batch.dropped
    assert a.ahead is None and b.ahead is not None and not d._open


def test_settle_emits_every_queued_token_then_commits_the_open_forward(monkeypatch):
    a, b = _row(), _row()
    a.ahead, b.ahead = Tok(1), Tok(2)
    d = _driver([a, b])
    d._open = True
    emitted: list = []

    def emit(row, toks, extra, out):
        emitted.append(toks)
        return 1

    d._emit = emit
    _stub_mx(monkeypatch, [])
    d._settle_ahead()
    assert emitted == [[1], [2]]
    assert d.batch.commits == [[1, 1]] and a.ahead is None and b.ahead is None
    assert d.ahead_steps == 2 and not d.released


def test_every_blocker_declares_its_reason():
    assert all(len(v) > 10 for v in dm.PIPELINE_BLOCKERS.values())
    assert (
        _driver([_row()])._pipeline_blockers() == []
    )  # also asserts the key sets match
