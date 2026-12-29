"""The row that was admitted, and every named option that kept it plain, reach telemetry."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.driver_layers import layer_for  # noqa: E402
from tests.support.round_driver_flashnext_support import cpu, make_tiny  # noqa: E402,F401,F811
from tests.support.round_driver_generic_support import (  # noqa: E402
    TinyLM,
    _ForcedGuide,
    make,
    prompt,
    prompt_kwargs,
)
from yunshu_engine.batch_runner import (  # noqa: E402
    BatchRunner,
    CustomLogitsProcessor,
    RowParams,
    RunStats,
)
from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402


def _params(**kw):
    return RowParams(temperature=0.8, top_p=1.0, top_k=0, min_p=0, seed=7, **kw)


@pytest.fixture(scope="module")
def tiny():
    return make_tiny()


def _runner(tiny):
    lm, head = tiny
    model = SimpleNamespace(language_model=lm)
    runner = BatchRunner(model, None, drafter=head, draft_kind="mtp")
    runner.driver = RoundDriver(
        model, layer=layer_for(model), drafter=head, stop_tokens=set(), chunk=8
    )
    return runner


def test_greedy_custom_processor_prediction_agrees_with_the_admitted_row(tiny):
    runner = _runner(tiny)
    processors = [CustomLogitsProcessor(lambda context, logits: logits)]
    predicted = runner.driver.will_draft(
        sampling=None, processors=processors, logprobs=False, draft=True
    )
    runner.driver.add(Request(prompt(8), 4, processors=processors, draft=True))
    assert predicted == runner.driver.rows[0].drafting


def test_admission_reports_the_actual_row_instead_of_the_planned_drafter(tiny):
    runner = _runner(tiny)
    job = runner._new_job(
        prompt(8),
        max_tokens=4,
        logits_processors=[CustomLogitsProcessor(lambda context, logits: logits)],
    )
    # A planned eligibility value can be stale: driver.add is the final authority.
    job.allow_draft = True
    runner._admit_driver(job, False)
    assert runner.driver.rows[0].drafting is False
    assert job.stats.used_draft is False
    assert job.stats.spec_mode is None
    assert "CustomLogitsProcessor" in " ".join(getattr(job.stats, "spec_details", []))


@pytest.mark.parametrize(
    "kw,field",
    [
        (
            {"temperature": 0.8, "xtc_probability": 0.5, "xtc_threshold": 0.1},
            "xtc_probability",
        ),
        ({"temperature": 0.8, "mirostat": 2}, "mirostat"),
        (
            {
                "logits_processors": [
                    CustomLogitsProcessor(lambda context, logits: logits)
                ]
            },
            "CustomLogitsProcessor",
        ),
        ({"guide": object()}, "guide"),
    ],
)
def test_job_preparation_preserves_the_named_reason(tiny, kw, field):
    job = _runner(tiny)._new_job(prompt(8), max_tokens=4, **kw)
    assert not job.allow_draft
    assert field in " ".join(getattr(job.stats, "spec_details", []))


@pytest.mark.parametrize(
    "kw,field",
    [
        (
            {"sampling": _params(xtc_probability=0.5, xtc_threshold=0.1)},
            "xtc_probability",
        ),
        ({"sampling": _params(mirostat=2)}, "mirostat"),
        ({"guide": _ForcedGuide([3] * 8)}, "guide"),
        ({"budget": lambda token: None}, "thinking_budget"),
        ({"prompt_logprobs": 0}, "prompt_logprobs"),
        (
            {"processors": [CustomLogitsProcessor(lambda context, logits: logits)]},
            "CustomLogitsProcessor",
        ),
    ],
)
def test_ngram_refusal_is_named_on_the_actual_row(kw, field):
    lm = TinyLM()
    driver = make(lm)
    handle = SimpleNamespace(stats=RunStats())
    ids = prompt(8)
    driver.add(
        Request(
            ids,
            4,
            prompt_kwargs=prompt_kwargs(lm, ids),
            draft=False,
            ngram=True,
            handle=handle,
            **kw,
        )
    )
    assert driver.rows[0].ngram is None
    assert handle.stats.used_draft is False
    assert field in " ".join(getattr(handle.stats, "spec_details", []))


def test_named_refusals_reach_request_stats_without_exposing_mutable_state():
    from yunshu_gateway import x_yunshu

    stats = RunStats(spec_details=["mirostat: advances one token at a time"])
    info = x_yunshu.RequestInfo("r", "POST", "/v1/chat/completions")
    info.gen = SimpleNamespace(stats=stats)
    reasons = x_yunshu.build_stats(info)["reasons"]
    assert reasons["spec_details"] == stats.spec_details
    reasons["spec_details"].clear()
    assert stats.spec_details
