"""Per draft-position acceptance (x_yunshu.speculative.per_depth) is carried into the identity / speed verdict line, so a
deeper MTP block (YUNSHU_MTP_BLOCK_SIZE 3 / 4) can be judged by the acceptance of its later positions."""

from yunshu_verify import ab
from yunshu_verify.executors import _wire


def _resp(rows):
    return _wire.spec_counts(
        {
            "speculative": {
                "mode": "mtp",
                "drafted": sum(d for d, _ in rows),
                "accepted": rows[0][1],
                "per_depth": [
                    {"position": i, "drafted": d, "accepted": a}
                    for i, (d, a) in enumerate(rows)
                ],
            }
        }
    )


def test_spec_sum_adds_per_position():
    t = _wire.spec_sum(_resp([(4, 3), (2, 1)]), _resp([(5, 4), (3, 1), (1, 0)]))
    assert t["per_depth"] == [[9, 7], [5, 2], [1, 0]]


def test_cell_gate_and_line_show_depth():
    items = {
        "a": _wire.spec_sum(_resp([(4, 3), (2, 1)])),
        "b": _wire.spec_sum(_resp([(5, 4), (3, 1)])),
    }
    fail, nums = ab.spec_cell_gate(items, spec_on=True)
    assert not fail
    assert nums["per_depth"] == [[0, 9, 7, 0.778], [1, 5, 2, 0.4]]
    line = ab.spec_en({"cand": {"c1": {"p": nums}}})
    assert "by depth d1 7/9 d2 2/5" in line


def test_response_without_depth_keeps_the_old_line():
    items = {
        "a": _wire.spec_sum(
            _wire.spec_counts(
                {"speculative": {"mode": "mtp", "drafted": 4, "accepted": 2}}
            )
        )
    }
    _, nums = ab.spec_cell_gate(items, spec_on=True)
    assert "per_depth" not in nums and "by depth" not in ab.spec_en(
        {"cand": {"c": {"p": nums}}}
    )
