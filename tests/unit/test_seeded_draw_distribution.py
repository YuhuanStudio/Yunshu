"""B-385: equal logits draw the same seed/position and report model logprobs before temperature/truncation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine import keyed_sampling as ks
from yunshu_engine.batch_runner import RowParams
from yunshu_engine.blocks.head import draw_logits, row_logprobs
from yunshu_engine.round_driver import driver as drv
from yunshu_engine.round_driver.contracts import Item


@pytest.mark.parametrize("top_p,top_k", [(1.0, 1), (1.0, 32), (0.02, 0), (0.8, 32)])
def test_a_wide_verify_window_uses_the_plain_draw_on_tied_logits(top_p, top_k):
    params = RowParams(temperature=0.8, top_p=top_p, top_k=top_k, min_p=0.0, seed=13)
    logits = mx.zeros((1, 4096))
    positions = mx.arange(12)
    base = mx.array(np.full(12, ks.seed_base(13), dtype=np.uint64))
    wide = ks.sample_rows(mx.broadcast_to(logits, (12, 4096)), params, base, positions)
    plain = mx.concatenate(
        [
            ks.sample_rows(logits, params, base[j : j + 1], positions[j : j + 1])
            for j in range(12)
        ]
    )
    assert wide.tolist() == plain.tolist()


@pytest.mark.parametrize("window", [1, 3])
@pytest.mark.parametrize(
    "top_p,top_k,temp", [(1.0, 1, 1.0), (0.9, 3, 0.7), (1.0, 0, 1.3)]
)
def test_reports_use_model_logprobs_before_temperature_and_truncation(
    window, top_p, top_k, temp
):
    params = RowParams(temperature=temp, top_p=top_p, top_k=top_k, min_p=0.0, seed=13)
    logits = mx.array([[0.0, 1.0, 1.5, 2.0, -1.0]] * window)
    request = drv.Request([1, 2], 12, sampling=params, logprobs=True, top_logprobs=5)
    row = drv._Row(
        req=request,
        cache=None,
        mtp_cache=None,
        base=ks.seed_base(13),
        generated=2,
        keyed=ks.KeyedSampler(params, 13) if window > 1 else None,
    )
    driver = object.__new__(drv.RoundDriver)
    ((_, tokens, reports),) = driver._draw(
        [Item("d", row, at=0, count=window)], None, target_logits=logits
    )
    lp = row_logprobs(draw_logits(logits))
    distribution = lp
    for j, token in enumerate(tokens.tolist()):
        report = reports[j] if window > 1 else reports
        assert float(report[0].item()) == pytest.approx(
            float(distribution[j, token].item()), abs=1e-6
        )
        ids, values = report[1:]
        import json

        json.dumps(values.tolist(), allow_nan=False)
        for idx, value in zip(ids[0].tolist(), values[0].tolist(), strict=True):
            assert value == pytest.approx(float(distribution[j, idx].item()), abs=1e-6)


def test_tree_reports_the_same_model_distribution_as_the_plain_draw():
    from yunshu_engine.arch.qwen35.tree_verify import TreeShape

    params = RowParams(temperature=0.7, top_p=0.9, top_k=3, min_p=0.0, seed=13)
    logits = mx.array([[[0.0, 1.0, 1.5, 2.0, -1.0]] * 3])
    _, got = ks.tree_target_rows(
        logits,
        TreeShape([-1, 0, 1]),
        2,
        ks.KeyedSampler(params, 13),
        SimpleNamespace(logprobs=True),
    )
    lp = row_logprobs(logits[0])
    want = lp
    assert mx.allclose(got, want).item()


def test_xtc_reports_model_logprobs_and_filters_only_once(monkeypatch):
    params = RowParams(
        temperature=0.8,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        seed=13,
        xtc_probability=1.0,
        xtc_threshold=0.2,
    )
    logits = mx.array([[0.0, 1.0, 1.5, 2.0, -1.0]])
    req = drv.Request([1, 2], 3, sampling=params, logprobs=True, top_logprobs=5)
    row = drv._Row(req=req, cache=None, mtp_cache=None, key=mx.random.key(13))
    calls = []
    real = ks.filter_logprobs

    def once(lp, p):
        result = real(lp, p)
        calls.append(result)
        return result

    monkeypatch.setattr(ks, "filter_logprobs", once)
    driver = object.__new__(drv.RoundDriver)
    ((_, tokens, report),) = driver._draw(
        [Item("d", row, at=0, count=1)], None, target_logits=logits
    )
    assert len(calls) == 1
    expected = row_logprobs(logits)
    assert float(report[0].item()) == pytest.approx(
        float(expected[0, int(tokens[0])].item()), abs=1e-6
    )


def test_mirostat_reports_model_logprobs_without_changing_the_draw():
    from yunshu_engine.sampler_math import MirostatV2

    params = RowParams(
        temperature=0.8, top_p=1.0, top_k=0, min_p=0.0, seed=13, mirostat=2
    )
    logits = mx.array([[0.0, 1.0, 1.5, 2.0, -1.0]])
    lp = row_logprobs(logits)
    expected_state = MirostatV2(tau=1, eta=0.1, seed=13)
    token = expected_state.pick(np.array((lp / 0.8)[0]))
    req = drv.Request([1, 2], 3, sampling=params, logprobs=True, top_logprobs=5)
    row = drv._Row(req=req, cache=None, mtp_cache=None, miro=MirostatV2(1, 0.1, 13))
    driver = object.__new__(drv.RoundDriver)
    ((_, got, report),) = driver._draw(
        [Item("d", row, at=0, count=1)], None, target_logits=logits
    )
    assert got.tolist() == [token]
    assert row.miro.mu == expected_state.mu
    assert float(report[0].item()) == pytest.approx(
        float(lp[0, token].item()), abs=1e-6
    )


@pytest.mark.parametrize("window", [1, 3])
def test_constrained_rows_report_the_untruncated_model_distribution(window):
    from yunshu_engine.constrained_spec import target_rows

    params = RowParams(temperature=0.7, top_p=0.8, top_k=2, min_p=0.0, seed=13)
    logits = mx.array([[[0.0, 1.0, 1.5, 2.0, -1.0]] * window])
    sampler = ks.KeyedSampler(params, 13)
    tokens, reports = target_rows(
        logits, None, 2, sampler, SimpleNamespace(logprobs=True)
    )
    expected = row_logprobs(logits[0])
    assert mx.allclose(reports, expected).item()
    assert (
        tokens.reshape(-1).tolist()
        == sampler.sample_positions(expected, list(range(2, 2 + window))).tolist()
    )
