"""A plain greedy row pipelines on every layer kind, and pipelining is decided in one place (ISSUES_1130 A2).

W-INVCOST found packed Qwen3.5 plain rows ran a DFlashBatch that returned from ``_decode_step`` before ``_pipeline_ok()``: they never
pipelined and logged no blocker, and nothing noticed. This pins both halves: (1) a plain greedy row (no drafter, no processors, no
sampling) has queued steps (``ahead_steps`` > 0) on the packed, Flash-Next, dense, generic and text-model layers; (2) ``_decode_step``
asks ``_pipeline_ok()`` before it can return into any layer-specific step, so every step that does not pipeline logs and counts its
blocker (``pipeline_blocked``)."""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.round_driver import driver as dm  # noqa: E402
from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402


@pytest.fixture
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _drive(driver, ids, n=14, adapter=None):
    """Decode one plain greedy row to its end; the most queued steps seen (the idle step resets the counter).
    ``adapter``: a text-model row carries its prompt embeddings (the generic layer requires them)."""
    if adapter is not None:
        from tests.support.round_driver_textlm_support import request

        driver.add(request(adapter, ids, n))
    else:
        driver.add(Request(ids, n, handle=0))
    ahead, steps = 0, 0
    while driver.busy():
        driver.step()
        ahead = max(ahead, driver.ahead_steps)
        steps += 1
        assert steps < 400
    return ahead


@pytest.mark.usefixtures("cpu_device")
def test_a_plain_row_pipelines_on_the_text_model_layer():
    from tests.support.round_driver_textlm_support import make, prompt, tiny_model

    model = tiny_model()
    assert _drive(make(model), prompt(20), adapter=model) > 0


@pytest.mark.usefixtures("cpu_device")
@pytest.mark.parametrize("dense_layer", [True, False], ids=["dense", "generic"])
def test_a_plain_row_pipelines_on_the_dense_and_generic_layers(dense_layer):
    from tests.support.round_driver_dense_support import make, tiny_dense
    from tests.support.round_driver_textlm_support import prompt

    model = tiny_dense()
    assert _drive(make(model, dense_layer), prompt(20), adapter=model) > 0


@pytest.mark.usefixtures("cpu_device")
def test_a_plain_row_pipelines_on_the_flash_next_layer():
    from tests.support.driver_layers import layer_for
    from tests.support.round_driver_flashnext_support import CHUNK, make_tiny

    lm, _ = make_tiny()
    model = SimpleNamespace(language_model=lm)
    driver = RoundDriver(
        model,
        layer=layer_for(model),
        drafter=None,
        plain_verify=True,
        stop_tokens=set(),
        chunk=CHUNK,
        max_draft=1,
    )
    assert _drive(driver, list(range(3, 20))) > 0


@pytest.mark.xfail(
    strict=True, reason="ISSUES_1130 A1: packed plain rows on DFlashBatch"
)
def test_a_plain_row_pipelines_on_the_packed_qwen35_layer():
    from scripts.research.phaseb_verify import tiny

    from tests.support.driver_layers import layer_for
    from yunshu_engine.kernels.ragged_attention import tile_ready

    if not mx.metal.is_available() or not tile_ready():
        pytest.skip("the packed layer needs lane-capable Metal")
    lm = tiny()[0]
    # plain_verify: what the engine passes for a row without a drafter (runner_build): the packed layer then builds a DFlashBatch
    driver = RoundDriver(lm, layer=layer_for(lm), plain_verify=True, chunk=16)
    assert _drive(driver, list(range(3, 24))) > 0


def test_pipelining_is_decided_before_any_layer_specific_step():
    """``_decode_step`` asks ``_pipeline_ok()`` (which logs and counts the blocker) before its first return: a layer's own step (a DFlash
    batch) can no longer take the row away without a decision."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(RoundDriver._decode_step)))
    body = tree.body[0].body
    asked = next(
        i for i, node in enumerate(body) if "_pipeline_ok" in ast.unparse(node)
    )
    returned = next(
        i
        for i, node in enumerate(body)
        if any(isinstance(n, ast.Return) for n in ast.walk(node))
    )
    assert asked < returned


def test_a_step_that_does_not_pipeline_counts_its_blocker():
    from tests.unit.test_round_driver_lone_ahead import _driver, _row

    d = _driver([_row(guide=object())])
    assert not d._pipeline_ok() and not d._pipeline_ok()
    assert d.pipeline_blocked == {"guide": 2}
    assert dm.PIPELINE_BLOCKERS["guide"]
