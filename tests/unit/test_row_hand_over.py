# ruff: noqa: F811  (imported fixtures are used as test arguments)
"""A row goes on in another driver of the same model exactly where it was: the same tokens as the undisturbed run, the rows
beside it untouched, and nothing left behind. At every step of its life, there and back, for each kind of decode batch."""

from __future__ import annotations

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
            alive = any(r.req.handle == "moves" for r in source.rows)
            take(source.hand_over("moves", target))
            if alive and any(r.req.handle == "moves" for r in target.rows):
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
    first.hand_over("moves", second)
    drafted = second.drafted
    while second.busy():
        second.step()
    assert second.drafted > drafted
