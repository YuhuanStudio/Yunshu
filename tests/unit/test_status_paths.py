"""B-362: the status route's per-model fast-path inventory. ``serving_kernels.describe`` turns the
kernel dict a load installed into ``{installed: [{path, what}], block?}`` — each internal kernel name
beside one line of user words — and the status route attaches it to every loaded model row. CPU only."""

from yunshu_engine import serving_kernels
from yunshu_gateway.registry import EngineRegistry
from yunshu_gateway.routers.yunshu.snapshot import _models

# ── describe: the inventory builder ────────────────────────────────────────


def test_describe_lists_installed_paths_with_user_words():
    report = serving_kernels.describe(
        {"nax_prefill": True, "split_prefill": None, "attn_prefill": True}, None
    )
    assert report is not None
    paths = {entry["path"] for entry in report["installed"]}
    # only the truthy kernels are installed; split_prefill is None, so it is not listed
    assert paths == {"nax_prefill", "attn_prefill"}
    for entry in report["installed"]:
        assert isinstance(entry["what"], str) and entry["what"]
    assert "block" not in report  # no speculative block


def test_describe_carries_the_mtp_block():
    report = serving_kernels.describe({"invariant": True, "split_prefill": True}, 4)
    assert report["block"] == 4
    assert {entry["path"] for entry in report["installed"]} == {
        "invariant",
        "split_prefill",
    }


def test_describe_is_none_when_nothing_installed():
    assert serving_kernels.describe(None, None) is None
    assert serving_kernels.describe({}, None) is None


def test_describe_hides_hardware_and_internal_plan_keys():
    # ``device`` (a hardware fingerprint) and ``variants`` (an internal kernel plan) are not user
    # paths: they are absent from the word table, so they never reach the inventory even when set.
    report = serving_kernels.describe(
        {
            "nax_prefill": True,
            "device": "gpu0",
            "prefill_matmul": "x",
            "variants": {"a": 1},
        },
        None,
    )
    assert [entry["path"] for entry in report["installed"]] == ["nax_prefill"]


# ── the status route attaches it to the loaded model row ───────────────────


class _LoadedEngine:
    """A stand-in for a loaded engine: the status route reads ``path_state`` for its inventory."""

    model_name = "Qwen3.8-27B"
    _model_path = "/fake/model"
    is_loaded = True

    def __init__(self, paths):
        self._paths = paths

    def path_state(self):
        return self._paths


def _row_for(engine):
    reg = EngineRegistry()
    reg.set_engine(engine, display_id="Qwen3.8-27B")
    rows = _models(reg, [], {})
    assert len(rows) == 1
    return rows[0]


def test_status_row_carries_the_model_inventory():
    inventory = {
        "installed": [{"path": "nax_prefill", "what": "Prompt matmuls"}],
        "block": 4,
    }
    row = _row_for(_LoadedEngine(inventory))
    assert row["paths"] == inventory


def test_status_row_paths_is_none_without_an_inventory():
    # a family that installed no serving kernels carries no inventory, not an empty one
    assert _row_for(_LoadedEngine(None))["paths"] is None


def test_status_row_paths_is_none_without_a_path_state_method():
    class _NoPathState:
        model_name = "Qwen3.8-27B"
        _model_path = "/fake/model"
        is_loaded = True

    assert _row_for(_NoPathState())["paths"] is None
