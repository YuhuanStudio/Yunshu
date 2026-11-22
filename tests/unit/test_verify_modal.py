"""M13: embedding-vector proxy (pure helpers, executor against a fake server, A/B stage)."""

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import ab, modal  # noqa: E402
from yunshu_verify.abstages import ExtraStages  # noqa: E402
from yunshu_verify.executors import Ctx, Fail  # noqa: E402
from yunshu_verify.executors import modal as ex
from yunshu_verify.spec import Cell  # noqa: E402


def vec(i, dim=8, tilt=0.0):
    v = [math.sin(i * 7 + k) for k in range(dim)]
    v[0] += tilt
    return v


class Client:
    def __init__(self, tilt=0.0, status=200, rows=None, nan=False, zero=False):
        self.tilt, self.status, self.rows, self.nan, self.zero = (
            tilt,
            status,
            rows,
            nan,
            zero,
        )

    def post(self, path, json=None, timeout=None):
        assert path == "/v1/embeddings" and json["input"] == modal.CORPUS
        data = [
            {"index": i, "embedding": vec(i, tilt=self.tilt)}
            for i in reversed(range(len(modal.CORPUS)))
        ]
        if self.rows is not None:
            data = data[: self.rows]
        if self.nan:
            data[0]["embedding"][1] = float("nan")
        if self.zero:
            data[0]["embedding"] = [0.0] * 8
        body = {"data": data}
        return SimpleNamespace(
            status_code=self.status, text=str(body), json=lambda: body
        )


def run(client, sink=None):
    cell = Cell(id="ab_embed", covers=("x",), level="L2", kind="modal_embed", params={})
    notes = {"ab_sink": sink} if sink else {}
    return ex.run(cell, Ctx(client=client, vars={"model": "m"}, notes=notes))


def capture(tilt=0.0):
    got = {}
    run(Client(tilt), lambda cid, d: got.update(d))
    return got


def test_the_vectors_reach_the_sink_in_corpus_order():
    got = capture()
    assert [v for v in got["vectors"]] == [vec(i) for i in range(len(modal.CORPUS))]


@pytest.mark.parametrize(
    "bad", [{"status": 500}, {"rows": 3}, {"nan": True}, {"zero": True}]
)
def test_a_broken_response_fails_the_cell(bad):
    cell = Cell(id="ab_embed", covers=("x",), level="L2", kind="modal_embed", params={})
    with pytest.raises(Fail):
        ex.run(cell, Ctx(client=Client(**bad), vars={"model": "m"}, notes={}))


def test_identical_vectors_pass_and_a_tilt_over_the_tolerance_moves():
    a = capture()
    assert modal.compare(a, copy.deepcopy(a))["ok"]
    assert modal.compare(a, capture(tilt=0.5))["moved"]


def test_a_tilt_under_the_tolerance_passes():
    a = capture()
    tiny = capture(tilt=1e-4)
    assert 0 < modal.compare(a, tiny)["numbers"]["max_cos_gap"] < modal.COS_TOL
    assert modal.compare(a, tiny)["ok"]


def test_missing_or_mismatched_vectors_fail_closed():
    a = capture()
    assert modal.compare(a, {})["missing"]
    assert modal.compare(a, {"vectors": a["vectors"][:2]})["missing"]
    short = {"vectors": [v[:4] for v in a["vectors"]]}
    assert modal.compare(a, short)["missing"]
    assert not modal.compare(a, short)["ok"]


class Stub(ExtraStages):
    def __init__(self, caps, na=None, infra=()):
        self.caps, self.na, self._i = caps, na, list(infra)

    def events(self, kind, *, timing, arm=None, cell=None, rounds=None):
        st, rs = ("N/A", [self.na]) if self.na else ("PASS", [])
        return [{"variant": f"{arm}.r0", "status": st, "reasons": rs}]

    def hard(self, cells, arms, *, timing):
        return [], self._i

    def capture(self, arm, cell):
        return self.caps.get(arm)

    def stage_result(self, name, fail, infra, numbers, inconclusive=None):
        return {"name": name, "fail": fail, "infra": infra, "numbers": numbers}


def test_stage_passes_identical_fails_a_drift_and_is_na_for_a_chat_model():
    a = capture()
    assert Stub({"base": a, "cand": copy.deepcopy(a)}).stage_modal()["fail"] == []
    assert Stub({"base": a, "cand": capture(0.5)}).stage_modal()["fail"]
    assert Stub({"base": a}).stage_modal()["infra"]
    assert Stub({}, na="trait:embedding").stage_modal()["status"] == "N/A"


def test_stage_is_registered_in_ab():
    assert ab.STAGES["modal"]["cells"] == ("ab_embed",) and "modal" in ab.SUITES


def test_the_registry_loads_every_executor_module_and_knows_the_modal_kind():
    """The module list of executors/__init__ imports by module name; a wrong name broke every cell lookup (319 tests)."""
    from yunshu_verify import executors

    assert callable(executors.executor("modal_embed"))
    assert (
        executors.lint(
            Cell(id="x", covers=("x",), level="L2", kind="modal_embed", params={})
        )
        == []
    )
