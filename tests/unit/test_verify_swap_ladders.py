"""VF-SWAP1: memory_ladder, long_ladder and soak are judged by the server's own process.compressed_bytes."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors, runner  # noqa: E402
from yunshu_verify.executors import Ctx, Outcome  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402

MIB = 2**20
SWAP_KINDS = ("memory_ladder", "long_ladder", "soak")


def _cell(kind: str):
    return parse_cell(
        "swap_cell",
        {
            "covers": ["x"],
            "level": "L1",
            "kind": kind,
            "target": ["server"],
            "est_s": 10,
        },
        "t.toml",
    )


def _client(values):
    it = iter(values)

    class R:
        status_code = 200

        def __init__(self, v):
            self._v = v

        def json(self):
            return {"process": {} if self._v is None else {"compressed_bytes": self._v}}

    class C:
        def get(self, path, **kw):
            return R(next(it))

    return C()


def test_growth_over_256_mib_fails_naming_the_mib():
    out = runner.judge_process_swap(Outcome("PASS"), 0, 300 * MIB)
    assert out.status == "FAIL" and "300 MiB" in out.reasons[0]


def test_growth_under_the_limit_passes_and_records_the_number():
    out = runner.judge_process_swap(Outcome("PASS"), 0, 100 * MIB)
    assert out.status == "PASS" and any(
        m["name"] == "process_compressed_growth_mib" and m["value"] == 100.0
        for m in out.metrics
    )


def test_growth_exactly_at_the_limit_passes():
    out = runner.judge_process_swap(Outcome("PASS"), 0, 256 * MIB)
    assert out.status == "PASS"


@pytest.mark.parametrize("before, after", [(None, 100 * MIB), (0, None), (None, None)])
def test_an_unreadable_counter_is_inconclusive_never_a_pass(before, after):
    out = runner.judge_process_swap(Outcome("PASS"), before, after)
    assert out.status == "INCONCLUSIVE" and "process.compressed_bytes" in out.reasons[0]


def test_every_swap_judged_kind_is_in_the_process_swap_list():
    for kind in SWAP_KINDS:
        assert kind in runner.PROCESS_SWAP_KINDS, kind


@pytest.mark.parametrize("kind", SWAP_KINDS)
@pytest.mark.parametrize(
    "values, expected",
    [
        ([0, 300 * MIB], "FAIL"),
        ([0, 10 * MIB], "PASS"),
        ([None, None], "INCONCLUSIVE"),
    ],
)
def test_run_cell_judges_each_swap_kind_by_the_process_counter(
    monkeypatch, kind, values, expected
):
    executors._load()
    monkeypatch.setitem(executors._RUN, kind, lambda cell, ctx: Outcome("PASS"))
    out, _ = runner.run_cell(_cell(kind), Ctx(client=_client(values)))
    assert out.status == expected
    if expected == "FAIL":
        assert "MiB" in out.reasons[0]


def test_recall_number_finds_the_answer_anywhere_in_the_reply():
    from yunshu_verify.executors.long_ladder import recall_number

    assert recall_number("12652", 12652) == 12652
    assert (
        recall_number("I can determine the answer from the pattern: 12652.", 12652)
        == 12652
    )
    assert (
        recall_number("The shelf is 1807 and the volume is 12653", 12652) == 1807
    )  # no match: the first integer
    assert recall_number("I cannot tell", 12652) is None
