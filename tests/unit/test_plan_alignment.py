"""Plan-derived prefill alignment (MODM M-9, M-9b): plan_alignment / plan_for_engine, LayerPlan.atom_grid,
span.grid_checkpoints. Pure python, no mlx."""

from types import SimpleNamespace

from yunshu_engine.arch import plan_build
from yunshu_engine.arch.plan import BlockChoice, LayerPlan, LayerSpec
from yunshu_engine.blocks.span import grid_checkpoints


def _plan(*layers):
    return LayerPlan(layers=tuple(layers))


def _layer(i, inv=True, bad=""):
    c = BlockChoice("x", split_invariant=inv)
    attn = BlockChoice("x", split_invariant=inv, unsupported=bad)
    return LayerSpec(index=i, attention=attn, mlp=c, kv=c)


def _patch(monkeypatch, plan):
    monkeypatch.setattr(plan_build, "build_plan", lambda lm, cfg=None: plan)


def test_all_split_invariant_plan_aligns_to_64(monkeypatch):
    plan = _plan(_layer(0), _layer(1))
    _patch(monkeypatch, plan)
    assert plan_build.plan_alignment(object()) == 64
    assert plan_build.plan_for_engine(object()) == (plan, 64)


def test_one_non_invariant_layer_is_not_aligned(monkeypatch):
    _patch(monkeypatch, _plan(_layer(0), _layer(1, inv=False)))
    assert plan_build.plan_alignment(object()) == 0


def test_unsupported_block_is_never_aligned(monkeypatch):
    _patch(monkeypatch, _plan(_layer(0), _layer(1, bad="no kernel")))
    assert plan_build.plan_alignment(object()) == 0


def test_probe_plan_is_unaligned_today():
    attn = SimpleNamespace(q_proj=1, k_proj=1, v_proj=1, o_proj=1, rope=1)
    mlp = SimpleNamespace(gate_proj=1, up_proj=1, down_proj=1)
    lm = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn, mlp=mlp)])
    )
    plan, align = plan_build.plan_for_engine(lm, {})
    assert align == 0 and plan.split_invariant is False


def test_atom_grid_returns_default():
    plan = _plan(_layer(0))
    assert plan.atom_grid(512) == 512
    assert plan.atom_grid(2048) == 2048


def _atom(pos):
    return 512


def test_grid_checkpoints_non_invariant_keeps_only_grid():
    assert grid_checkpoints([42, 512, 21400, 21504], _atom, False) == [512, 21504]


def test_grid_checkpoints_invariant_keeps_all():
    assert grid_checkpoints([42, 512, 21400], _atom, True) == [42, 512, 21400]


def test_grid_checkpoints_follows_atom_size():
    big = lambda pos: 2048 if pos >= 1024 else 512  # noqa: E731
    assert grid_checkpoints([512, 1024, 2048, 3072], big, False) == [512, 1024, 2048]


def _fake_qwen35_plan(unsupported=""):
    from yunshu_engine.arch.plan import BlockChoice, LayerPlan, LayerSpec

    def spec(i, attention):
        return LayerSpec(
            index=i,
            attention=BlockChoice(attention, unsupported=unsupported),
            mlp=BlockChoice("swiglu_dense"),
            kv=BlockChoice(
                "recurrent_state" if attention == "gated_delta" else "slot_ragged"
            ),
        )

    return LayerPlan(
        layers=(
            spec(0, "gated_delta"),
            spec(1, "gated_delta"),
            spec(2, "gated_qk_norm_gqa"),
        )
    )


def test_split_install_makes_a_covered_plan_aligned_and_nothing_else_does():
    from yunshu_engine.arch.plan_build import apply_split

    plan = _fake_qwen35_plan()
    assert plan.prefill_alignment == 0  # the probes alone claim nothing
    assert apply_split(plan, False).prefill_alignment == 0
    assert apply_split(plan, True).prefill_alignment == 64
    assert apply_split(plan, True).split_invariant


def test_an_unsupported_or_compressed_block_keeps_the_plan_unaligned_even_when_installed():
    from yunshu_engine.arch.plan import BlockChoice, LayerPlan, LayerSpec
    from yunshu_engine.arch.plan_build import apply_split

    assert apply_split(_fake_qwen35_plan("no block"), True).prefill_alignment == 0
    compressed = LayerPlan(
        layers=(
            LayerSpec(
                0,
                BlockChoice("plain_gqa"),
                BlockChoice("swiglu_dense"),
                BlockChoice("compressed"),
            ),
        )
    )
    assert apply_split(compressed, True).prefill_alignment == 0
