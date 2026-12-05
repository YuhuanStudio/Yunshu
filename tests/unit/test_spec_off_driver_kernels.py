"""Speculation off must install the same verify/decode kernels as speculation on."""

import inspect

from yunshu_engine import runner_build


def test_kernels_install_for_spec_family_even_without_a_drafter():
    """Regression: with the driver serving spec-off rows, a `not use_driver` clause skipped the
    invariant kernels, so spec off ran different arithmetic from spec on (12/12 digests differ)."""
    from yunshu_engine import serving_kernels

    # the kernel setup moved into serving_kernels.install (M0); the runner build passes spec_family
    # the decision is serving_plan: a spec family gets the verify stack with or without a drafter
    assert (
        serving_kernels.serving_plan(False, False, True)
        is serving_kernels.ServingPlan.VERIFY_STACK
    )
    assert (
        serving_kernels.serving_plan(False, False, False)
        is serving_kernels.ServingPlan.NONE
    )
    src = inspect.getsource(serving_kernels.install)
    assert "serving_plan(" in src and "ROUTES[plan]" in src
    assert (
        serving_kernels.ROUTES[serving_kernels.ServingPlan.VERIFY_STACK].__name__
        == "_route_verify_stack"
    )
    assert "spec_family and not use_driver" not in src
    build = inspect.getsource(runner_build.build_batch_runner)
    assert "serving_kernels.install(" in build and "spec_family=spec_family" in build


def test_spec_off_driver_decodes_on_the_shared_decode_step_without_a_drafter():
    """Speculation off builds no drafting batch: plain rows run the shared decode step (pipelined), whose forward is
    the verify forward's bits (tests/unit/test_round_driver_one_forward.py, test_round_driver_dflash.py)."""
    from types import SimpleNamespace

    from yunshu_engine.arch.qwen35 import adapter

    drafters = adapter._drafters(
        SimpleNamespace(lm=SimpleNamespace(model=SimpleNamespace(layers=[]))),
        object(),
        drafter=None,
        dflash_drafter=None,
        plain_verify=True,
        kv_format="bf16",
    )
    assert drafters.dflash is None and drafters.head is None
