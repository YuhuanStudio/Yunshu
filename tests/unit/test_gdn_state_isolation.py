"""The gdn_prefill process-global state does not leak from one test to the next (the -n 8 flake of test_vlm_apc_gate's split-prefill namespace test)."""

from yunshu_engine.kernels import gdn_prefill


def test_a_test_that_flips_the_chunked_flag_leaves_it_changed():
    # what _patch_kernel(chunked=False) does for Flash-Next
    gdn_prefill._STATE["chunked"] = False


def test_the_next_test_sees_the_default_again():
    assert gdn_prefill._STATE["chunked"] is True
