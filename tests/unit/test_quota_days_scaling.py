"""The usage file a flush rewrites does not grow with the years of per-day history."""

import json
import time

import pytest

from yunshu_gateway.security import quota
from yunshu_gateway.security.quota import QuotaLedger, _day


@pytest.mark.parametrize("n_days", [10, 40, 160])
def test_flush_rewrites_a_bounded_file(tmp_path, n_days):
    led = QuotaLedger(tmp_path / "keys-usage.json", lambda: {"k"})
    led.ensure(["k"])
    now = time.time()
    st = led._state["k"]
    for i in range(n_days):
        st.days[_day(now - i * 86400)] = {"requests": i + 1, "prompt_tokens": 7}
    led._dirty = True
    led.flush()
    main = json.loads((tmp_path / "keys-usage.json").read_text())
    assert len(main["keys"]["k"]["days"]) <= quota.HOT_DAYS + 1  # old: n_days
    # nothing is lost: the usage view merges the archive, and a reload sees the same rows
    rows = led.usage({"k": "key"})
    assert len(rows) == n_days
    assert sum(r["requests"] for r in rows) == n_days * (n_days + 1) // 2
    led2 = QuotaLedger(tmp_path / "keys-usage.json", lambda: {"k"})
    assert len(led2.usage({"k": "key"})) == n_days
    # a second flush does not re-append the archived days
    led._dirty = True
    led.flush()
    assert len(
        (tmp_path / "keys-usage-days.jsonl").read_text().splitlines()
    ) == n_days - len(main["keys"]["k"]["days"])
