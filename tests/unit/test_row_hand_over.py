# ruff: noqa: F811  (imported fixtures are used as test arguments)
"""A row goes on in another driver of the same model exactly where it was: the same tokens as the undisturbed run, the rows
beside it untouched, and nothing left behind. At every step of its life, there and back, for each kind of decode batch."""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support import round_driver_dense_support as dense
from tests.support import round_driver_generic_support as textlm
from tests.support.driver_layers import assert_no_row_state, layer, layer_for
from tests.support.round_driver_flashnext_dflash_support import make_dflash
from tests.support.round_driver_flashnext_support import make_tiny
from yunshu_engine.round_driver.driver import Request, RoundDriver

CPU = ("generic", "dense", "dense-ngram", "dense-int8", "flash", "flash-head", "flash-dflash")  # fmt: skip
GPU = ("qwen35-mtp", "qwen35-off", "qwen35-dflash", "qwen35-int8")
SAMPLED = SimpleNamespace(temperature=0.9, top_p=0.95, top_k=20, min_p=0.0, xtc_probability=0.0, seed=17)  # fmt: skip


class Kind:
    """Two drivers of one tiny model, and requests for them."""

    def __init__(self, name: str):
        self.name, self.undo = name, lambda: None
        self.kw: dict = {"stop_tokens": set(), "chunk": 8}
        self.vocab = 60
        if name.startswith("dense"):
            self.model = dense.tiny_dense()
            self.lm = self.model.language_model
            self.kw["kv_format"] = "int8" if name.endswith("int8") else "bf16"
            self.layer = lambda: layer("dense", self.lm)
        elif name == "generic":
            self.model = dense.tiny_dense()
            self.lm = self.model.language_model
            self.layer = lambda: layer("generic", self.lm)
        elif name.startswith("flash"):
            self.lm, head = make_tiny()
            self.model = SimpleNamespace(language_model=self.lm)
            self.layer = lambda: layer_for(self.model)
            if name == "flash-head":
                self.kw |= {"drafter": head, "max_draft": 1}
            elif name == "flash-dflash":
                self.kw["dflash_drafter"], self.undo = make_dflash(self.lm)
            else:
                self.kw["plain_verify"] = True
        else:
            from tests.support import round_driver_dflash_support as dflash
            from tests.support import round_driver_support as packed
            from yunshu_engine.kernels.ragged_attention import tile_ready

            if not mx.metal.is_available() or not tile_ready():
                pytest.skip("needs M5-class tensor ops")
            self.lm, head = packed._tiny()
            self.model, self.vocab = self.lm, 500
            self.layer = lambda: layer_for(self.lm)
            self.kw["chunk"] = 16
            if name == "qwen35-dflash":
                self.kw["dflash_drafter"] = dflash._draft(self.lm)
            elif name == "qwen35-off":
                self.kw["plain_verify"] = True
            else:
                self.kw["drafter"] = head
                self.kw["kv_format"] = "int8" if name.endswith("int8") else "bf16"

    def driver(self) -> RoundDriver:
        d = RoundDriver(self.model, layer=self.layer(), **self.kw)
        # steps alternate, whatever they cost on a tiny model
        d._credit_prefill = lambda elapsed, was_decoding: None
        return d

    def request(self, handle: str, sampled: bool) -> Request:
        n, salt = {"moves": (37, 3), "here": (21, 11), "there": (29, 23)}[handle]
        ids = [4 + (salt + 7 * i) % (self.vocab - 8) for i in range(n)]
        kw = {}
        if self.name.startswith("dense") or self.name == "generic":
            features = self.model.get_input_embeddings(mx.array(ids)[None], None, mask=None)  # fmt: skip
            kw = {"prompt_kwargs": features.to_dict(), "draft": False}
            kw["ngram"] = self.name.endswith("ngram")
            # these replies repeat one token: the report of each step says more than the token
            kw["logprobs"] = not kw["ngram"]
        return Request(ids, 24, sampling=SAMPLED if sampled else None, handle=handle, **kw)  # fmt: skip


@pytest.fixture(scope="module")
def kinds():
    made: dict[str, Kind] = {}
    before = mx.default_device()

    def get(name: str) -> Kind:
        mx.set_default_device(mx.cpu if name in CPU else mx.gpu)
        if name not in made:
            made[name] = Kind(name)
        return made[name]

    yield get
    for kind in made.values():
        kind.undo()
    mx.set_default_device(before)


@pytest.fixture(autouse=True)
def device():
    before = mx.default_device()
    textlm.LOG.clear()
    yield
    mx.set_default_device(before)


def play(kind: Kind, sampled: bool, moves: dict[int, str], beside: bool = True) -> tuple[dict[str, list[tuple]], int]:  # fmt: skip
    """Each request's tokens. ``moves``: after how many steps the row goes to the "other" driver or "back"."""
    first, second = kind.driver(), kind.driver()
    out: dict[str, list[tuple]] = {}

    def take(events):
        for e in events:
            assert e.fault is None
            out.setdefault(e.handle, []).append((int(e.token), str(e.logprob)))

    first.add(kind.request("moves", sampled))
    if beside:
        first.add(kind.request("here", False))
        second.add(kind.request("there", sampled))
    steps = moved = 0
    while first.busy() or second.busy():
        if (way := moves.get(steps)) is not None:
            source, target = (first, second) if way == "other" else (second, first)
            take(source.settle())
            take(target.settle())
            if any(r.req.handle == "moves" for r in source.rows):
                assert source.hand_over("moves", target)
                moved += 1
                assert not any(r.req.handle == "moves" for r in source.rows)
        for driver in (first, second):
            if driver.busy():
                take(driver.step())
        steps += 1
        assert steps < 600
    for driver in (first, second):
        assert_no_row_state(driver)
    return out, moved


@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
@pytest.mark.parametrize("name", [*CPU, *GPU])
def test_a_moved_row_goes_on_with_the_same_tokens(kinds, name, sampled):
    kind = kinds(name)
    plain, _ = play(kind, sampled, {})
    assert {k: len(v) for k, v in plain.items()} == {
        "moves": 24,
        "here": 24,
        "there": 24,
    }
    if name != "dense-ngram" or sampled:
        assert len(set(plain["moves"])) > 4, "a reply that proves little"
    moved = 0
    for at in range(0, 40, 3):
        got, n = play(kind, sampled, {at: "other"})
        assert got == plain, f"moved after {at} steps"
        moved += n
    assert moved >= 5
    for at in (1, 7, 12):
        got, n = play(kind, sampled, {at: "other", at + 3: "back", at + 5: "other"})
        assert got == plain, f"there and back after {at} steps"
        assert n >= 2


@pytest.mark.parametrize("name", [*CPU, *GPU])
def test_a_lone_row_moves_into_an_idle_driver(kinds, name):
    kind = kinds(name)
    plain, _ = play(kind, False, {}, beside=False)
    for at in (1, 4, 9, 15):
        got, n = play(kind, False, {at: "other"}, beside=False)
        assert got == plain and n == 1, at


@pytest.mark.parametrize("name", ["flash-head", "flash-dflash", "dense-ngram", "qwen35-mtp", "qwen35-dflash"])  # fmt: skip
def test_a_moved_row_still_drafts(kinds, name):
    kind = kinds(name)
    first, second = kind.driver(), kind.driver()
    first.add(kind.request("moves", False))
    while not first.rows[0].generated >= 3:
        first.step()
    first.settle()
    assert first.hand_over("moves", second)
    drafted = second.drafted
    while second.busy():
        second.step()
    assert second.drafted > drafted


# ── what a driver keeps for a row ───────────────────────────────────────

PLAIN = (mx.array, str, bytes, int, float, bool, type(None), type, types.FunctionType, types.BuiltinFunctionType, types.ModuleType, types.MethodType)  # fmt: skip
# shared by the drivers of a model on purpose, or no state of a row
SHARED = {"model", "lm", "plan", "drafter", "_apc_manager", "apc", "req", "_plan_manager", "draft", "embed", "logits", "stop_tokens"}  # fmt: skip


def places(root, row, depth: int = 7) -> dict[str, str]:
    """Where ``root`` keeps something of ``row``, found by walking it: a key ``id(row)``, the row, its request, its caches."""
    mine = {id(row): "row", id(row.req): "request", id(row.context): "context"}
    for name in ("cache", "mtp_cache"):
        for c in getattr(row, name) or ():
            mine[id(c)] = name
    if row.apc is not None:
        mine[id(row.apc)] = "coordinator"
    found: dict[str, str] = {}
    seen: set[int] = set()

    def is_key(k) -> bool:
        parts = k if isinstance(k, tuple) else (k,)
        return any(isinstance(p, int) and p in mine for p in parts)

    def walk(x, path: str, d: int) -> None:
        if isinstance(x, PLAIN) or d < 0:
            return
        if id(x) in mine and path:
            found.setdefault(path, mine[id(x)])
            return
        if id(x) in seen:
            return
        seen.add(id(x))
        if isinstance(x, dict):
            for k, v in list(x.items()):
                if is_key(k):
                    found.setdefault(path + "[id]", type(v).__name__)
                else:
                    walk(v, path + ("." + k if isinstance(k, str) else "[*]"), d - 1)
        elif isinstance(x, (list, tuple, set, frozenset)):
            for v in list(x):
                if isinstance(v, int) and v > 1 << 20 and v in mine:
                    found.setdefault(path + "{id}", "id")
                walk(v, path + "[]", d - 1)
        elif hasattr(x, "__dict__") and type(x).__module__.startswith(("yunshu_engine", "types")):  # fmt: skip
            for k, v in list(vars(x).items()):
                if k not in SHARED:
                    walk(v, f"{path}.{k}" if path else k, d - 1)

    walk(root, "", depth)
    return found


# what may stay behind or need not come along, with the reason
STAYS = {"_last_alloc_ids{id}"}  # which rows the last draft widths were chosen for: read against the rows of the next choice  # fmt: skip
READ_ANEW = {"copy_rows.rows[id]", "batch.copy_rows.rows[id]", "dflash.copy_rows.rows[id]"}  # the index of the row's own tokens  # fmt: skip


def _at(kind, stage: int):
    """Two drivers with other rows, and the row to move at ``stage``: tokens sent, or minus the prompt chunks read."""
    a, b = kind.driver(), kind.driver()
    a.add(kind.request("moves", False))
    a.add(kind.request("here", False))
    b.add(kind.request("there", False))
    for _ in range(4):
        b.step()
    row = next(r for r in a.rows if r.req.handle == "moves")
    chunk = kind.kw["chunk"]
    for _ in range(200):
        if row.done >= -stage * chunk if stage < 0 else row.generated >= stage:
            break
        a.step()
    a.settle(), b.settle()
    return a, b, row


@pytest.mark.parametrize("stage", [-1, -2, 1, 2, 7])
@pytest.mark.parametrize("name", [*CPU, *GPU])
def test_a_moved_row_leaves_nothing_behind_and_takes_everything_along(
    kinds, name, stage
):
    """A new table keyed by the row turns this red until somebody has decided what a move does with it."""
    a, b, row = _at(kinds(name), stage)
    before = places(a, row)
    assert before and a.hand_over("moves", b)
    assert set(places(a, row)) <= STAYS
    assert set(before) - set(places(b, row)) <= STAYS | READ_ANEW


@pytest.mark.parametrize("name", ["generic", "dense", "flash", "flash-head"])
def test_a_table_nobody_decided_about_is_found(kinds, name):
    a, b, row = _at(kinds(name), 3)
    for d in (a, b):
        d.batch.new_table = {id(r): object() for r in d.rows}
    assert "batch.new_table[id]" in places(a, row)
    a.hand_over("moves", b)
    assert "batch.new_table[id]" in places(a, row)


# ── a move that fails, a row that is paused ─────────────────────────────

TIMEOUT = "[METAL] Command buffer execution failed: Caused GPU Timeout Error"
REFUSED = "[metal::malloc] Attempting to allocate 1 bytes which is greater than the maximum allowed buffer size"


def play_failing(kind: Kind, where: str | None, text: str, monkeypatch):
    """Move the row at its sixth token, all drivers with a queued step where they queue one; ``where`` fails. As
    ``BatchRunner._follow_classes`` does it."""
    a, b = kind.driver(), kind.driver()
    for d in (a, b):
        d.others = lambda: [a, b]
    out: dict[str, list[tuple]] = {}

    def take(events):
        for e in events:
            out.setdefault(e.handle, []).append((int(e.token), str(e.logprob)))

    a.add(kind.request("moves", False))
    a.add(kind.request("here", False))
    b.add(kind.request("there", False))
    moved = False
    for _ in range(600):
        if not (a.busy() or b.busy()):
            break
        row = next((r for r in a.rows if r.req.handle == "moves"), None)
        if not moved and row is not None and row.generated >= 6 and b.batch.rows:

            def boom(*x, **k):
                raise RuntimeError(text)

            with monkeypatch.context() as m:
                if where == "read":
                    m.setattr(b, "_settle_ahead", boom)
                    m.setattr(b, "_finish_join", boom)
                take(a.settle())
                take(b.settle())
            with monkeypatch.context() as m:
                if where == "cut":
                    m.setattr(type(a.batch), "hand_over", boom)
                elif where == "take":
                    m.setattr(type(b.batch), "take", boom)
                elif where == "end":
                    m.setattr(RoundDriver, "live_kv_arrays", boom)
                try:
                    # not now when a failure was noted while the tokens were read: asked again at the next slice
                    moved = a.hand_over("moves", b)
                    assert moved or where == "read"
                except RuntimeError as exc:
                    a.recovery.saw(exc)
                    moved = True
            where = None
        for d in (a, b):
            if d.busy():
                take(d.step())
                assert not d.failed
    assert moved and not a.busy() and not b.busy()
    return out


@pytest.mark.parametrize("text", [TIMEOUT, REFUSED], ids=["timeout", "refused"])
@pytest.mark.parametrize("where", ["cut", "take", "end", "read"])
@pytest.mark.parametrize("name", [*CPU, "qwen35-mtp", "qwen35-dflash"])
def test_a_device_failure_in_a_move_costs_nobody_a_token(
    kinds, name, where, text, monkeypatch
):
    kind = kinds(name)
    plain = play_failing(kind, None, text, monkeypatch)
    assert {k: len(v) for k, v in plain.items()} == dict.fromkeys(plain, 24)
    assert play_failing(kind, where, text, monkeypatch) == plain


@pytest.mark.parametrize("name", ["generic", "dense", "flash-head"])
def test_a_failure_noted_before_the_move_is_raised_before_a_token_is_read(kinds, name):
    kind = kinds(name)
    a, b, row = _at(kind, 5)
    for _ in range(2):
        a.step()
    sent = {r.req.handle: r.generated for r in a.rows}
    a.recovery.saw(RuntimeError(TIMEOUT))
    a.settle()
    assert {r.req.handle: r.generated for r in a.rows} == sent
    assert all(r.restarts == 1 for r in a.rows), [(r.failures, r.restarts, r.paused) for r in a.rows]  # fmt: skip


@pytest.mark.parametrize("name", ["generic", "dense", "flash-head"])
def test_a_paused_row_goes_on_in_the_driver_it_is_given_to(kinds, name):
    """It stood in the paused list of the driver it left, which nobody steps any more: it hung."""
    kind = kinds(name)
    want, _ = play(kind, False, {}, beside=False)
    a, b = kind.driver(), kind.driver()
    a.add(kind.request("moves", False))
    got = []
    while len(got) < 7:
        got += [(int(e.token), str(e.logprob)) for e in a.step()]
    got += [(int(e.token), str(e.logprob)) for e in a.settle()]
    assert a.recovery.give_way("moves") and a.recovery.paused and not a.rows
    assert a.hand_over("moves", b)
    assert not a.busy() and b.busy()
    for _ in range(3000):
        if not b.busy():
            break
        got += [(int(e.token), str(e.logprob)) for e in b.step()]
    assert got == want["moves"] and not b.failed


def test_a_paused_row_of_waiting_work_has_no_time_limit(kinds, monkeypatch):
    """It stood still for a conversation of an hour; its first step must not end it."""
    from yunshu_engine.round_driver import recovery

    kind = kinds("generic")
    d = kind.driver()
    for h in ("moves", "here"):
        d.add(kind.request(h, False))
    d.yields_to, d.room_for = lambda: False, lambda row: False
    while not all(r.generated >= 2 for r in d.rows):
        d.step()
    d.settle()
    assert d.recovery.give_way("moves")
    (row,) = d.recovery.paused
    assert row.pauses == 0, "it gave way: nothing of it failed"
    row.waiting_since = row.paused_at = -1e9
    monkeypatch.setattr(recovery, "RETRY_S", 1e12)
    d.step()
    assert d.recovery.paused and not d.failed
    d.yields_to = None  # a person's driver: told to come back later
    d.step()
    assert [h for h, _ in d.failed] == ["moves"]


def test_a_row_is_not_moved_on_a_failure_its_last_checkpoint_found(kinds, monkeypatch):
    """Its state may be what failed: it stays, the next step brings it back, and it is asked again."""
    a, b, row = _at(kinds("generic"), 5)
    monkeypatch.setattr(row, "apc", object())
    monkeypatch.setattr(a, "flush_checkpoints", lambda apcs: a.recovery.saw(RuntimeError(TIMEOUT)))  # fmt: skip
    assert a.hand_over("moves", b) is False
    assert row in a.rows and row not in b.rows and not b.recovery.paused


def test_a_paused_row_that_changes_sides_waits_from_now_on(kinds):
    a, b, row = _at(kinds("generic"), 5)
    assert a.recovery.give_way("moves")
    row.waiting_since = -1e9  # hours behind other work
    a.hand_over("moves", b)
    assert row.waiting_since > 0


def test_a_row_that_cannot_be_read_again_does_not_give_way(kinds, monkeypatch):
    a, _, row = _at(kinds("generic"), 5)
    monkeypatch.setattr(row, "speech_tap", object())
    assert a.recovery.give_way("moves") is False
    assert row in a.rows and not a.recovery.paused


# ── a write into the shared set that fails half way ─────────────────────

OWN = "an error of our own code"


class _NthEval:
    """The n-th ``mx.eval`` while it is on fails."""

    def __init__(self, monkeypatch, n: int, text: str):
        self.n, self.text, self.on, self.fired = n, text, False, False
        real = mx.eval

        def evaluate(*a, **k):
            if self.on:
                self.n -= 1
                if self.n < 0:
                    self.on, self.fired = False, True
                    raise RuntimeError(self.text)
            return real(*a, **k)

        monkeypatch.setattr(mx, "eval", evaluate)


def _take(out, events, tag=""):
    for e in events:
        out.setdefault(tag + e.handle, []).append((int(e.token), str(e.logprob)))


def _run_out(d, out, tag=""):
    for _ in range(900):
        if not d.busy():
            return
        _take(out, d.step(), tag)
    raise AssertionError("it hangs")


def _joins(kind: Kind, beside: bool, fail: _NthEval) -> dict:
    """User 1, ``_finish_join``: a row joins, alone or beside a decoding one; afterwards a new request comes."""
    d, out = kind.driver(), {}
    if beside:
        d.add(kind.request("there", False))
        while d.rows[0].generated < 4:
            _take(out, d.step())
    d.add(kind.request("moves", False))
    real = d._finish_join

    def join():
        fail.on = any(r.req.handle == "moves" for r in d._pending_join) and not fail.fired  # fmt: skip
        try:
            real()
        finally:
            fail.on = False

    d._finish_join = join
    try:
        _run_out(d, out)
    except RuntimeError as exc:  # an error of our own ends every row, as in ``BatchRunner._drive_slice_body``
        assert str(exc) == OWN
        for r in list(d.rows):
            d.remove(r.req.handle, failed=True)
            out.pop(r.req.handle, None)
    d.add(kind.request("here", False))
    _run_out(d, out, "next:")
    return out


def _moves(kind: Kind, beside: bool, fail: _NthEval) -> dict:
    """User 2, ``hand_over``: as ``BatchRunner._follow_classes`` does it; afterwards a new request comes to each driver."""
    a, b = kind.driver(), kind.driver()
    out: dict = {}
    for d in (a, b):
        d.others = lambda: [a, b]
    a.add(kind.request("moves", False))
    if beside:
        b.add(kind.request("there", False))
    moved = False
    for _ in range(900):
        if not (a.busy() or b.busy()):
            break
        row = next((r for r in a.rows if r.req.handle == "moves"), None)
        if not moved and row is not None and row.generated >= 6:
            _take(out, a.settle())
            _take(out, b.settle())
            fail.on = True
            try:
                moved = a.hand_over("moves", b)
            except RuntimeError as exc:
                moved = True
                a.recovery.saw(exc)
                if str(exc) == OWN:
                    b.remove("moves", failed=True)
                    out.pop("moves")
            fail.on = False
        for d in (a, b):
            if d.busy():
                _take(out, d.step())
    for tag, d in (("next a:", a), ("next b:", b)):
        d.add(kind.request("here", False))
        _run_out(d, out, tag)
    return out


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside"])
@pytest.mark.parametrize("user", [_joins, _moves], ids=["join", "move"])
@pytest.mark.parametrize("name", [*CPU, *GPU])
def test_nothing_of_a_half_written_row_is_read_by_anybody(kinds, name, user, beside):
    """Every evaluation of each code that writes rows into the shared set fails once: the row, those beside it and the next
    request have the tokens of the undisturbed run, or, for an error of our own, the error."""
    kind = kinds(name)
    with pytest.MonkeyPatch.context() as m:
        want = user(kind, beside, _NthEval(m, 1 << 30, ""))
    fired = 0
    for text in (REFUSED, TIMEOUT, OWN):
        for n in range(40):
            with pytest.MonkeyPatch.context() as m:
                fail = _NthEval(m, n, text)
                got = user(kind, beside, fail)
            if not fail.fired:
                break
            fired += 1
            assert got == {k: v for k, v in want.items() if k in got}, (text, n)
            assert text == OWN or got.keys() == want.keys(), (text, n)
    assert fired >= 3


def test_a_row_whose_move_failed_and_cannot_be_read_again_is_gone(kinds, monkeypatch):
    """Its speech model has read the prompt; starting again would read it into the tap a second time."""
    a, b, row = _at(kinds("generic"), 5)
    monkeypatch.setattr(row, "speech_tap", object())

    def boom(*x, **k):
        raise RuntimeError(REFUSED)

    monkeypatch.setattr(type(b.batch), "take", boom)
    with pytest.raises(RuntimeError):
        a.hand_over("moves", b)
    assert not b.recovery.paused and row not in [*a.rows, *b.rows]


@pytest.mark.parametrize("name", ["generic", "flash", "flash-head", "flash-dflash", "qwen35-dflash"])  # fmt: skip
@pytest.mark.parametrize("end", ["cut", "take"])
def test_where_each_row_has_its_own_caches_a_refused_move_touches_nobody_else(
    kinds, name, end, monkeypatch
):
    """Qwen4's set: the rows beside it read no prompt again, and a speech row among them goes on."""
    a, b, _ = _at(kinds(name), 5)
    assert not a.batch.shared_buffers
    for d, h in ((a, "here"), (b, "there")):
        monkeypatch.setattr(next(r for r in d.rows if r.req.handle == h), "speech_tap", object())  # fmt: skip

    def boom(*x, **k):
        raise RuntimeError(REFUSED)

    with monkeypatch.context() as m:
        if end == "cut":
            m.setattr(type(a.batch), "hand_over", boom)
        else:
            m.setattr(type(b.batch), "take", boom)
        with pytest.raises(RuntimeError):
            a.hand_over("moves", b)
    others = {r.req.handle: r for d in (a, b) for r in d.rows}
    before = {h: r.generated for h, r in others.items()}
    assert before.keys() == {"here", "there"}
    for d in (a, b):
        for _ in range(3):
            d.step()
        assert not d.failed
    assert all(r.restarts == 0 and r.generated > before[h] for h, r in others.items())


@pytest.mark.parametrize("name", ["dense", "qwen35-mtp", "qwen35-off"])
def test_sets_with_shared_buffers_say_so(kinds, name):
    d = kinds(name).driver()
    assert d.batch.shared_buffers and (d.head is None or d.head.shared_buffers)
