"""The gdn_prefill process-global state does not leak from one test to the next (the -n 8 flake of test_vlm_apc_gate's split-prefill
namespace test). The conftest fixture is run by hand, so the check does not depend on a neighbouring test."""

import inspect

from yunshu_engine.kernels import gdn_prefill


def test_a_flipped_chunked_flag_is_put_back(request):
    conftest = next(
        p
        for p in request.config.pluginmanager.get_plugins()
        if str(getattr(p, "__file__", "")).endswith("tests/unit/conftest.py")
    )
    ran = inspect.unwrap(conftest._restore_gdn_prefill_state)()
    next(ran)
    # what _patch_kernel(chunked=False) does for Flash-Next
    gdn_prefill._STATE["chunked"] = False
    next(ran, None)
    assert gdn_prefill._STATE["chunked"] is True
