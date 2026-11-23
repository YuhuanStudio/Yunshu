"""Plans for tests: a plan that claims no split invariance and one whose every block is split invariant."""

from yunshu_engine.arch.plan import EMPTY_PLAN, BlockChoice, LayerPlan, LayerSpec

NO_SPLIT = EMPTY_PLAN
_OK = BlockChoice("covered", split_invariant=True)
SPLIT = LayerPlan(layers=(LayerSpec(0, _OK, _OK, _OK),))
