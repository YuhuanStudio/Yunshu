"""A segmented QSA cache hands out its K / V pair only while the dispatcher that reads it is installed."""


def install_reader(monkeypatch) -> None:
    from yunshu_engine.arch.qwen4.kernels import qsa_decode_strided as strided
    from yunshu_engine.arch.qwen4.kernels import qsa_index_capacity as cap

    monkeypatch.setattr(
        cap._language(), "dispatch_qsa_attention", strided.dispatch_qsa_attention
    )
