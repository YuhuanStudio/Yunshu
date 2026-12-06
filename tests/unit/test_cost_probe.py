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
