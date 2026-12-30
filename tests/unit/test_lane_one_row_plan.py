"""lane_matmul_one launches exactly what lane_matmul's one-row in-kernel-sum path launches (stand-in kernel, no GPU work)."""

import mlx.core as mx
import pytest

from yunshu_engine.kernels.tensorfold import lane_qmm


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        return [mx.zeros(kw["output_shapes"][0], dtype=mx.bfloat16)]


@pytest.fixture()
def fake(monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(lane_qmm, "_VARIANT", "m5")
    monkeypatch.setattr(lane_qmm, "_resolve_variant", lambda: "m5")
    monkeypatch.setattr(lane_qmm, "_self_sum_ok", lambda tiled: True)
    monkeypatch.setattr(lane_qmm, "_kernel", lambda name: _named(rec, name))
    monkeypatch.setattr(lane_qmm, "SELF_SUM", [True])
    lane_qmm._xs_cache.clear()
    return rec


def _named(rec, name):
    def run(**kw):
        kw["name"] = name
        return rec(**kw)

    return run


@pytest.mark.parametrize(
    "n,k,tiled,sk",
    [
        (4096, 2048, True, None),
        (12288, 4096, True, None),
        (4096, 4096, True, 4),
        (256, 512, False, None),
    ],
)
def test_same_launch_as_lane_matmul(fake, n, k, tiled, sk):
    x = mx.zeros((1, k), dtype=mx.bfloat16)
    w = mx.zeros((n, k // 8), dtype=mx.uint32)
    sbt = mx.zeros((k // 64, n, 2), dtype=mx.bfloat16)
    lane_qmm.lane_matmul(x, w, sbt, tiled=tiled, sk=sk, row_limit=512)
    plan = lane_qmm.one_row_plan(
        n, k, tiled=tiled, nt=lane_qmm.NT, sk=sk, group=64, bits=4
    )
    assert plan is not None
    out = lane_qmm.lane_matmul_one(x, x.reshape(1, k), w, sbt, plan)
    assert out.shape == (1, n)
    full, one = fake.calls
    for key in ("name", "grid", "threadgroup", "output_shapes", "output_dtypes"):
        assert list(full[key]) == list(one[key]) or full[key] == one[key], key
    assert [tuple(t) for t in full["template"]] == [tuple(t) for t in one["template"]]
    assert [a.shape for a in full["inputs"]] == [a.shape for a in one["inputs"]]
    assert full["inputs"][3] is one["inputs"][3]


def test_no_plan_when_not_in_kernel_sums(fake, monkeypatch):
    monkeypatch.setattr(lane_qmm, "SELF_SUM", [False])
    assert (
        lane_qmm.one_row_plan(4096, 2048, tiled=True, nt=32, sk=None, group=64, bits=4)
        is None
    )
    monkeypatch.setattr(lane_qmm, "SELF_SUM", [True])
    assert (
        lane_qmm.one_row_plan(4096, 2048, tiled=True, nt=32, sk=None, group=64, bits=8)
        is None
    )
    assert (
        lane_qmm.one_row_plan(4096, 2048, tiled=True, nt=32, sk=None, group=32, bits=4)
        is None
    )


def test_cached_group_sums_take_the_full_path(fake):
    k, n = 2048, 4096
    x = mx.zeros((1, k), dtype=mx.bfloat16)
    plan = lane_qmm.one_row_plan(n, k, tiled=True, nt=32, sk=None, group=64, bits=4)
    lane_qmm._xs_cache[id(x)] = (x, mx.zeros((k // 64, 16)))
    w = mx.zeros((n, k // 8), dtype=mx.uint32)
    sbt = mx.zeros((k // 64, n, 2), dtype=mx.bfloat16)
    assert lane_qmm.lane_matmul_one(x, x, w, sbt, plan) is None


def test_one_row_call_takes_the_plan_and_counts_the_hit(monkeypatch):
    import mlx.nn as nn

    from yunshu_engine.blocks import linear

    lin = linear.LaneLinear.__new__(linear.LaneLinear)
    nn.Module.__init__(lin)
    lin.input_dims, lin.output_dims = 64, 32
    lin.weight = mx.zeros((1, 1))
    lin.sbt = mx.zeros((1, 32, 2), dtype=mx.bfloat16)
    lin._one = linear._OnePlan(("plan",))
    lin._one.validated = True  # the first full call has run
    seen = []
    monkeypatch.setattr(
        lane_qmm,
        "lane_matmul_one",
        lambda x, x2, w, sbt, plan: (
            seen.append(plan) or mx.zeros((1, 32), dtype=mx.bfloat16)
        ),
    )
    monkeypatch.setattr(linear.gdn_prefill, "split_projection", lambda: False)
    before = linear.ONE_ROW_HITS[0]
    out = lin(mx.zeros((1, 1, 64), dtype=mx.bfloat16))
    assert out.shape == (1, 1, 32) and seen == [("plan",)]
    assert linear.ONE_ROW_HITS[0] == before + 1
