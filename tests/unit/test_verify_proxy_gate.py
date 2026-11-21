"""M3/M25 prefill proxy gate: which speed cells a probed prefill trace lets us skip, and that env / nth reach the workers (T0, no GPU)."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import cli, refactorgate  # noqa: E402
from yunshu_verify.refequiv import runner  # noqa: E402


def res(equal=True, nth=2, mode="mtp"):
    return {
        "mode": mode,
        "prefill_nth": nth,
        "dispatch_trace": {"prefill": {"equal": equal}, "decode": {"equal": False}},
    }


def test_identical_prefill_on_a_nonempty_kv_drops_cold_and_prefix_ttft_only():
    kinds, stages, _ = refactorgate.prefill_skips(
        ["identity", "speed", "speed_ttft_long"], [res()]
    )
    assert set(kinds) == {"ttft_cold", "ttft_prefix"} and stages == ["speed_ttft_long"]
    assert "ttft_warm" not in kinds and "decode" not in kinds


def test_proxy_fails_closed():
    s = ["speed"]
    for r in (
        [],
        [res(equal=False)],
        [res(nth=1)],
        [res(), res(equal=False, mode="dflash")],
    ):
        assert refactorgate.prefill_skips(s, r)[:2] == ([], [])


def test_measure_passes_env_and_nth_only_when_given(tmp_path):
    seen = []

    class W:
        def __init__(self, *a, **k):
            seen.append((a[0], k))
            self.ready = {}

        def quit(self):
            pass

    with contextlib.suppress(
        Exception
    ):  # the fake has no timing: only the spawn arguments matter
        runner.measure(
            "B",
            "C",
            "m",
            "mtp",
            reps=1,
            outdir=tmp_path,
            spawn=W,
            base_env={"X": "1"},
            cand_env={"Y": "2"},
            prefill_nth=2,
        )
    assert seen[0] == ("B", {"extra_env": {"X": "1"}, "prefill_nth": 2})
    assert seen[1] == ("C", {"extra_env": {"Y": "2"}, "prefill_nth": 2})


def test_refequiv_tag_and_label_separate_env_arms_of_one_commit():
    assert cli.refequiv_tag({}, {}, 1024, 1) == ""
    a, b = (
        cli.refequiv_tag({}, {"K": "3"}, 8192, 2),
        cli.refequiv_tag({}, {"K": "4"}, 8192, 2),
    )
    assert a and a != b
    assert cli.refequiv_label("m", "aaaaaaa1", "aaaaaaa1", a) != cli.refequiv_label(
        "m", "aaaaaaa1", "aaaaaaa1", b
    )


def test_decode_only_env_change_also_drops_warm_ttft():
    sha = "801b135f5cc4"
    assert refactorgate.decode_only_env_change(
        sha, sha, [], ["YUNSHU_MTP_BLOCK_SIZE=3"]
    )
    kinds, _, _ = refactorgate.prefill_skips(["speed"], [res()], True)
    assert set(kinds) == {"ttft_cold", "ttft_prefix", "ttft_warm"}
    # a failed proxy still runs everything, decode-only or not
    assert refactorgate.prefill_skips(["speed"], [res(equal=False)], True)[:2] == (
        [],
        [],
    )


def test_decode_only_env_change_fails_closed():
    f = refactorgate.decode_only_env_change
    assert not f("a", "b", [], ["YUNSHU_MTP_BLOCK_SIZE=3"])  # different code
    assert not f("a", "a", [], [])  # nothing differs
    assert not f("a", "a", [], ["YUNSHU_MTP_BLOCK_SIZE=3", "YUNSHU_APC_WARM=0"])
    assert not f("a", "a", ["YUNSHU_X=1"], ["YUNSHU_X=1"])


def test_a_kernel_source_or_runtime_difference_never_lets_the_proxy_skip():
    kinds, stages, why = refactorgate.prefill_skips(
        ["speed", "speed_ttft_long"], [res()], runtime_differs=True
    )
    assert (kinds, stages) == ([], []) and "kernel source" in why
    assert refactorgate.prefill_skips(["speed"], [res()])[
        0
    ]  # same trace, same runtime: skipped as before


def test_runtime_may_differ_fails_closed():
    names = lambda b, c: ["python/yunshu_engine/kernels/swiglu_xsum.py"]  # noqa: E731
    assert refactorgate.runtime_may_differ("a", "b", names) is True
    assert (
        refactorgate.runtime_may_differ("a", "b", lambda b, c: ["docs/x.md"]) is False
    )
    assert refactorgate.runtime_may_differ("a", "b", lambda b, c: ["k.metal"]) is True
    assert refactorgate.runtime_may_differ("a", "b", lambda b, c: ["uv.lock"]) is True
    assert (
        refactorgate.runtime_may_differ("a", "a", names) is False
    )  # env-only A/B: same code
    assert (
        refactorgate.runtime_may_differ("a", "/some/checkout", lambda b, c: None)
        is True
    )
    assert refactorgate.runtime_may_differ(None, "b") is True

    def boom(b, c):
        raise OSError

    assert refactorgate.runtime_may_differ("a", "b", boom) is True
