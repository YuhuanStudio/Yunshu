"""Console rates are token-weighted and the prefill rate counts only real prefills.

A warm agentic turn prefills a few hundred tokens and its prefill phase is the cache restore, so its tokens / seconds
(~280 tok/s) is not a speed; a mean of per-request rates let such turns pull 27B's shown prefill from ~900 to ~280.
"""

from yunshu_gateway import modality_metrics as mm


def _row(fresh, cached, prefill_ms, decode_tokens=100, decode_ms=2000):
    return {
        "prefill_tokens": fresh,
        "cached_tokens": cached,
        "prefill_ms": prefill_ms,
        "prefill_tps": round(fresh / (prefill_ms / 1000), 1),
        "decode_tokens": decode_tokens,
        "decode_ms": decode_ms,
        "decode_tps": round(decode_tokens / (decode_ms / 1000), 1),
    }


def _mix():
    cold = _row(30000, 384, 33000)  # ~909 tok/s
    warm = [_row(300, 30000, 1070) for _ in range(6)]  # ~280 tok/s, restore dominated
    return [*warm, cold]


def test_cold_prefill_ignores_warm_turns():
    assert mm.cold_prefill_tps(_mix()) == round(30000 / 33.0, 1)


def test_cold_prefill_is_token_weighted_not_a_mean():
    rows = [_row(30000, 0, 30000), _row(1000, 0, 2000)]  # 1000 and 500 tok/s
    assert mm.cold_prefill_tps(rows) == round(31000 / 32.0, 1)  # not 750


def test_big_restore_with_small_prefill_is_excluded():
    assert mm.cold_prefill_tps([_row(600, 20000, 4000)]) is None


def test_rows_without_the_new_fields_report_nothing():
    assert mm.cold_prefill_tps([{"prefill_tps": 300.0}]) is None
    assert mm.decode_tps([{"decode_tps": 40.0}]) is None


def test_decode_is_token_weighted():
    rows = [_row(1, 0, 1, 1000, 10000), _row(1, 0, 1, 10, 1000)]  # 100 and 10 tok/s
    assert mm.decode_tps(rows) == round(1010 / 11.0, 1)  # not 55


def test_model_rates_use_the_weighted_values():
    out = mm.rates("text", _mix(), 60.0)
    assert out["prefill_tps"] == round(30000 / 33.0, 1)
    assert out["decode_tps"] == 50.0
