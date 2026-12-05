from yunshu_engine.serving.work_scheduler import decode_quantum


def test_tail_share_default_and_override(monkeypatch):
    monkeypatch.delenv("YUNSHU_DECODE_TAIL_SHARE", raising=False)
    assert decode_quantum(2.0, early=False) == 1.0
    monkeypatch.setenv("YUNSHU_DECODE_TAIL_SHARE", "1.0")
    assert decode_quantum(2.0, early=False) == 2.0
    assert decode_quantum(2.0, early=True) == 2.0  # early rows keep DECODE_SHARE
    monkeypatch.setenv("YUNSHU_DECODE_TAIL_SHARE", "0.25")
    assert decode_quantum(2.0, early=False) == 0.5


def test_no_absolute_floor_a_short_prefill_atom_owes_a_proportional_quantum(
    monkeypatch,
):
    """A small model's prefill step of 40 ms owes 20 ms of decode (share 0.5), not the old 75 ms floor (dozens of ~1 ms decode steps)."""
    monkeypatch.delenv("YUNSHU_DECODE_TAIL_SHARE", raising=False)
    assert decode_quantum(0.04, early=False) == 0.02
    assert decode_quantum(0.04, early=True) == 0.04
