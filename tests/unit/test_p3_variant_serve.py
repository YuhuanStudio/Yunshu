import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/research"))
import p3_variant_serve as v  # noqa: E402


def test_nolock_runs_rows_sequentially_and_noswitch_never_shares():
    rl = SimpleNamespace(run_rows=None, intercept_switch=lambda *a: "shared")
    v.apply("nolock", rl)
    assert rl.run_rows([lambda: 1, lambda: 2]) == [1, 2]
    v.apply("noswitch", rl)
    assert rl.intercept_switch(None, None, None, False) is None


def test_unknown_variant_fails_closed():
    with pytest.raises(SystemExit):
        v.apply("x", SimpleNamespace())


def test_nosplit_turns_the_generic_split_prefill_off():
    from yunshu_engine.arch.generic import hooks

    saved = hooks.split_capable
    try:
        v.apply("nosplit", SimpleNamespace())
        assert hooks.split_capable({"n_routed_experts": 8}) is False
    finally:
        hooks.split_capable = saved
