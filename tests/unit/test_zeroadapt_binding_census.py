"""The binding census aggregation: reasons are normalized (layer numbers, sizes) and counted once per architecture."""

from tests.support import zeroadapt_binding_census as census


def test_normalize_drops_numbers():
    assert (
        census.normalize("layer 12 attention lacks rope, 4096")
        == "layer N attention lacks rope, N"
    )


def test_table_counts_architectures_not_layers_and_orders_largest_first():
    rows = {
        "a": {"status": "ok", "unsupported": {"attention: sinks": 30}, "bind": {}},
        "b": {
            "status": "ok",
            "unsupported": {"attention: sinks": 1, "mlp: x": 2},
            "bind": {
                "plan_bind_refused": {"count": 3, "first": "attention:k: differs"}
            },
        },
        "c": {"status": "skip", "why": "no builder"},
    }
    out = census.table(rows)
    assert out[0] == ("plan_unsupported attention: sinks", 2, ["a", "b"])
    assert {r[0] for r in out} == {
        "plan_unsupported attention: sinks",
        "plan_unsupported mlp: x",
        "plan_bind_refused: attention:k: differs",
    }
