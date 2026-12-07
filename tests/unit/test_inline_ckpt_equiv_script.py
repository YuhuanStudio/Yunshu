import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import inline_ckpt_equiv as eq  # noqa: E402


def test_slot_type_names():
    assert eq.slot_type("3:ArraysCache.cache[0]") == "gdn_conv_window"
    assert eq.slot_type("3:ArraysCache.cache[1]") == "gdn_recurrent_state"
    assert eq.slot_type("4:KVCache.keys") == "kv_keys"


def test_group_diffs_max_abs_per_slot_type():
    a = {
        "0:ArraysCache.cache[1]": np.zeros((2, 2), np.float32),
        "1:KVCache.keys": np.ones((1, 4), np.float32),
    }
    b = {
        "0:ArraysCache.cache[1]": np.full((2, 2), 0.5, np.float32),
        "1:KVCache.keys": np.ones((1, 4), np.float32),
        "2:KVCache.keys": np.ones((1, 4), np.float32),
    }
    r = eq.group_diffs(a, b)
    assert r["gdn_recurrent_state"]["max_abs"] == 0.5
    assert r["kv_keys"]["max_abs"] == 0.0
    assert r["kv_keys"]["shape_mismatch"] == ["2:KVCache.keys"]
