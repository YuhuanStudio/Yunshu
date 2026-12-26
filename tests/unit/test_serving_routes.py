"""The setup decisions of ``serving_kernels.install`` as pure functions, each against its frozen old expression.

No MLX: the shape predicate is injected. Every outcome of every function must be reached by the grids.
"""

from __future__ import annotations

import itertools

from yunshu_engine import serving_kernels as sk

NARROW, WIDE = 256, 100_000


def _old_plan(own, drafter, spec_family):
    if own:
        return "own_forward"
    if not own and (drafter or spec_family):
        return "verify_stack"
    return "none"


def test_the_plan_equals_the_old_if_pair():
    seen = set()
    for own, drafter, spec in itertools.product((True, False), repeat=3):
        got = sk.serving_plan(own, drafter, spec)
        assert got.value == _old_plan(own, drafter, spec)
        seen.add(got)
    assert seen == set(sk.ServingPlan)


def _old_split_ready(nax, attn, gdn, projections, eligible):
    return bool(
        nax
        and attn
        and gdn in ("step", "chunked")
        and all(
            out < NARROW or out >= WIDE or eligible(64, inp, out, bits, group, tiled)
            for out, inp, bits, group, tiled in projections
        )
    )


def _eligible(m, k, n, bits, group, tiled):
    return bits == 4 and group == 64 and tiled and k % 64 == 0 and n % 64 == 0


PROJECTIONS = (
    (),
    ((128, 5120, 4, 64, False),),  # narrow: always accepted
    ((248_320, 5120, 4, 64, False),),  # wide: always accepted
    ((5120, 5120, 4, 64, True),),  # accepted by the predicate
    ((5120, 5120, 8, 64, True),),  # refused (bits)
    ((5120, 5120, 4, 64, False),),  # refused (untiled)
    ((128, 5120, 4, 64, False), (5120, 5120, 4, 64, True), (17408, 5120, 4, 64, True)),
    ((128, 5120, 4, 64, False), (5120, 5120, 8, 64, True)),
    ((NARROW - 1, 5120, 8, 64, False),),  # the last narrow width
    ((NARROW, 5120, 8, 64, False),),  # the first width the predicate decides (refused)
    ((WIDE - 1, 5120, 8, 64, False),),  # the last width the predicate decides (refused)
    ((WIDE, 5120, 8, 64, False),),  # the first wide width
)


def test_split_ready_equals_the_old_expression():
    seen = set()
    for nax, attn, gdn, proj in itertools.product(
        ("nax-id", None),
        ("attn-id", None),
        ("chunked", "step", "off", "stock", ""),
        PROJECTIONS,
    ):
        got = sk.split_prefill_ready(
            nax, attn, gdn, proj, narrow=NARROW, wide=WIDE, split_eligible=_eligible
        )
        assert got is _old_split_ready(nax, attn, gdn, proj, _eligible)
        seen.add(got)
    assert seen == {True, False}


def _old_block(block, has_drafter, kind, size):
    if block is None and has_drafter:
        if kind == "dflash":
            return int(size) or None
        return 6
    return block


def test_default_block_equals_the_old_branch():
    seen = set()
    for block, has, kind, size in itertools.product(
        (None, 3), (True, False), ("dflash", "mtp"), (0, 16)
    ):
        got = sk.default_block(block, has, kind, size)
        assert got == _old_block(block, has, kind, size)
        seen.add(got)
    assert seen == {None, 3, 6, 16}


def test_the_projection_walk_is_lazy_so_a_model_without_nax_never_enumerates_modules():
    def boom():
        raise AssertionError(
            "the projections were enumerated although an earlier condition failed"
        )
        yield

    for nax, attn, gdn in (
        (None, "a", "chunked"),
        ("n", None, "chunked"),
        ("n", "a", "stock"),
    ):
        assert (
            sk.split_prefill_ready(
                nax,
                attn,
                gdn,
                boom(),
                narrow=NARROW,
                wide=WIDE,
                split_eligible=_eligible,
            )
            is False
        )


def test_a_drafter_without_a_block_size_reads_as_zero_and_an_mtp_block_stays_six():
    from types import SimpleNamespace

    assert (
        sk.drafter_block_size(SimpleNamespace(config=SimpleNamespace(block_size=None)))
        == 0
    )  # an MTP-like config
    assert sk.drafter_block_size(SimpleNamespace(config=SimpleNamespace())) == 0
    assert sk.drafter_block_size(SimpleNamespace()) == 0
    assert sk.drafter_block_size(None) == 0
    assert (
        sk.drafter_block_size(SimpleNamespace(config=SimpleNamespace(block_size=16)))
        == 16
    )
    mtp = SimpleNamespace(config=SimpleNamespace(block_size=None))
    assert sk.default_block(None, True, "mtp", sk.drafter_block_size(mtp)) == 6
    assert sk.default_block(None, True, "dflash", sk.drafter_block_size(mtp)) is None


def test_the_gdn_prefill_mode_selects_the_recurrence():
    assert sk.gdn_prefill_chunked("step") is False
    assert sk.gdn_prefill_chunked("chunked") is True
    assert sk.gdn_prefill_chunked("off") is None


def test_split_mode_runs_on_the_step_recurrence_and_off_disables_it():
    for gdn, expected in (("step", True), ("chunked", True), ("off", False)):
        got = sk.split_prefill_ready(
            "nax-id",
            "attn-id",
            gdn,
            (),
            narrow=NARROW,
            wide=WIDE,
            split_eligible=_eligible,
        )
        assert got is expected, gdn


def test_the_default_gdn_prefill_mode_is_the_step_recurrence():
    from yunshu_engine import settings

    assert settings.get("YUNSHU_PREFILL_GDN") == "step"
    assert set(settings.REGISTRY["YUNSHU_PREFILL_GDN"].choices) == {
        "step",
        "chunked",
        "off",
    }


def test_split_refusal_names_first_property_and_matches_admission():
    for nax, attn, gdn, projections in itertools.product(
        ("nax", None), ("tile", None), ("step", "off"), PROJECTIONS
    ):
        reason = sk.split_prefill_refusal_reason(
            nax,
            attn,
            gdn,
            projections,
            narrow=NARROW,
            wide=WIDE,
            split_eligible=_eligible,
        )
        assert (reason is None) == _old_split_ready(
            nax, attn, gdn, projections, _eligible
        )
        if not nax:
            assert "nax_prefill" in reason
        elif not attn:
            assert "attn_prefill" in reason
        elif gdn == "off":
            assert "prefill_gdn='off'" in reason
        elif reason:
            assert all(
                key in reason for key in ("K=", "N=", "bits=", "group_size=", "tiled=")
            )
