import mlx.core as mx
import pytest
from scripts.research import fn_moe_accuracy as acc

from tests.unit import test_qwen4_omlx_moe_bits as t

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def test_the_fp32_reference_is_closer_to_the_block_than_a_bf16_ulp_budget():
    b = t.block(4)
    # Seed the draw: mx.random.normal reads the process-wide generator, so which test ran
    # earlier on this xdist worker decides the sample — and an unseeded draw is a router
    # near-tie lottery (the bf16 block router and the fp32 reference router swap a top-k
    # expert on near-ties): rel_err 0.105 against the 0.03 budget on tip-gate runs 4-5 of
    # 12-16. The probe (rsi/m3-s50-seed-probe.log) draws seeds 0-11: 0.006-0.009 except
    # seed 9 at 0.153. Seed 0 lands at 0.00608, five times under the budget.
    mx.random.seed(0)
    x = mx.random.normal((2, t.HIDDEN)).astype(mx.bfloat16)
    want = b(x[None])[0]
    assert acc.rel_err(want, acc.reference_moe(b, x)) < 0.03


def test_summarize_groups_by_bits_and_rows():
    got = acc.summarize([(2, 1, 0.1, 0.2), (2, 1, 0.3, 0.4), (3, 2, 0.5, 0.6)])
    assert got[(2, 1)][0] == 2 and abs(got[(2, 1)][1] - 0.2) < 1e-9
    assert got[(3, 2)] == (1, 0.5, 0.6)
