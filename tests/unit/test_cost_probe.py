from yunshu_engine.round_driver.allocate import CostCurve, trusted_samples


def test_probe_width_prefers_least_measured():
    c = CostCurve()
    c.observe(1, 10.0)
    c.observe(2, 11.0)
    c.observe(4, 23.0)
    assert c.probe_width([2, 3, 4]) == 3  # never measured


def test_probe_width_stops_when_trusted():
    c = CostCurve()
    for w in (2, 3, 4):
        for _ in range(trusted_samples):
            c.observe(w, 12.0)
    assert c.probe_width([2, 3, 4]) is None


def test_probe_replaces_inflated_first_sample():
    c = CostCurve()
    c.observe(1, 10.0)
    c.observe(2, 11.0)
    c.observe(4, 23.0)
    for _ in range(6):
        c.observe(4, 14.0)
    assert c.points[4] < 16.0


def test_stale_width_reprobes_a_trusted_but_wrong_price():
    # production 12-09: a two-token window priced at 55.6 ms from samples that carried another request's
    # prefill span, trusted, so never probed again (MTP drafted nothing for 22 minutes)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(2, 55.6)
    for _ in range(trusted_samples):
        c.observe(3, 58.4)
    c.observe(1, 11.5)
    assert c.probe_width([2, 3, 4]) == 4
    c.observe(4, 91.9)
    assert c.probe_width([2, 3, 4]) is None or c.probe_width([2, 3, 4]) == 4
    assert c.stale_width([2, 3, 4], current=1) == 2  # oldest sample
    for _ in range(5):
        c.observe(2, 16.0)
    assert c.points[2] < 20.0
    assert c.stale_width([2, 3, 4], current=1) == 3


def test_stale_width_skips_the_current_width():
    c = CostCurve()
    c.observe(2, 15.0)
    c.observe(3, 17.0)
    assert c.stale_width([2, 3], current=2) == 3
    assert c.stale_width([2], current=2) is None
