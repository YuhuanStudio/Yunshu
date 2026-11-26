"""The kld stage of `ab` reports the continuous identity measures (python/yunshu_verify/contid.py) of the two captures next to its verdict."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "python"))

from tests.support import verify_ab_support as tv  # noqa: E402,F401
from tests.support.verify_ab_support import repo  # noqa: E402,F401


def test_the_kld_stage_carries_first_divergence_max_dlogprob_and_kld_per_window(
    tmp_path,
    repo,  # noqa: F811
    monkeypatch,  # noqa: F811
):
    _, v, _, _ = tv.run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**tv.BASE_SCRIPT, "metrics": tv.metrics()},
        suite="kld",
    )
    cont = tv.stage(v, "kld")["numbers"]["continuous"]
    assert cont, "the continuous measures are present"
    window = next(k for k in cont if k != "worst")
    assert (
        cont[window]["first_divergence"] is None
        and cont[window]["max_abs_dlogprob"] == 0.0
        and cont[window]["kld_mean"] == 0.0
    )
