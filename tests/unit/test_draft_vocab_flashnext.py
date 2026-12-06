"""The reduced draft vocabulary on every family's MTP head (Flash-Next: 8-bit head, hyper-connection mixed state)."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from yunshu_engine import serving_kernels  # noqa: E402
from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402
from yunshu_engine.draft_vocab import DraftVocab, install  # noqa: E402

K, V, KEEP = 128, 1000, 300


def _head(bits, seed=0):
    mx.random.seed(seed)
    head = nn.QuantizedLinear(K, V, bias=False, group_size=64, bits=bits)
    q, s, b = mx.quantize(mx.random.normal((V, K)), group_size=64, bits=bits)
    head.weight, head.scales, head.biases = q, s, b
    mx.eval(head.parameters())
    return head


def test_an_8_bit_affine_head_installs_a_reduced_readout():
    """Flash-Next's lm_head is 8-bit: before, install() only took 4-bit heads, so its drafts always read the full head."""
    head = _head(8)
    drafter = SimpleNamespace()  # no _greedy_token (Qwen4ExpMTPDraftModel has none)

    def full(h):
        return mx.argmax(
            mx.quantized_matmul(
                h,
                head.weight,
                head.scales,
                head.biases,
                transpose=True,
                group_size=64,
                bits=8,
            ),
            axis=-1,
        )

    vocab = install(drafter, SimpleNamespace(lm_head=head), KEEP, None, full)
    assert isinstance(vocab, DraftVocab) and vocab.bits == 8
    assert drafter._draft_vocab is vocab and vocab.fallback is full
    x = mx.random.normal((3, K))
    sub = vocab.argmax(x)
    assert int(mx.max(sub)) < KEEP  # only the base ids are searched
    logits = mx.quantized_matmul(
        x,
        head.weight[:KEEP],
        head.scales[:KEEP],
        head.biases[:KEEP],
        transpose=True,
        group_size=64,
        bits=8,
    )
    assert sub.tolist() == mx.argmax(logits, axis=-1).tolist()


def test_a_6_bit_head_installs_a_reduced_readout():
    """Qwen4-35B-A3B's lm_head is 6-bit: its drafts read 380 MB per step (1 ms) instead of the base rows."""
    head = _head(6)
    vocab = install(
        SimpleNamespace(), SimpleNamespace(lm_head=head), KEEP, None, lambda h: h
    )
    assert isinstance(vocab, DraftVocab) and vocab.bits == 6


def test_a_3_bit_head_keeps_the_full_readout():
    head = _head(3)
    assert (
        install(
            SimpleNamespace(), SimpleNamespace(lm_head=head), KEEP, None, lambda h: h
        )
        is None
    )


class _Vocab:
    def __init__(self):
        self.calls = 0

    def argmax(self, hidden):
        self.calls += 1
        return mx.zeros((hidden.shape[0],), dtype=mx.int32) + 7


def test_flashnext_head_reads_the_reduced_vocabulary_for_one_row_only(monkeypatch):
    drafter = SimpleNamespace(_draft_vocab=_Vocab())
    head = flashnext.FlashNextHead(
        drafter, SimpleNamespace(model=SimpleNamespace(embed_tokens=None)), lambda x: x
    )
    monkeypatch.setattr(
        head, "_mix_logits", lambda mixed: mx.zeros((mixed.shape[0], 11))
    )
    mixed = mx.zeros((2, 4))
    assert head._greedy(mixed, True).tolist() == [7, 7]
    assert drafter._draft_vocab.calls == 1
    assert head._greedy(mixed, False).tolist() == [0, 0]  # several rows: the full head
    assert drafter._draft_vocab.calls == 1
    drafter._draft_vocab = None
    assert head._greedy(mixed, True).tolist() == [0, 0]


def test_every_route_installs_the_vocabulary_through_one_function():
    """The own-forward route (Flash-Next) installs it like the verify-stack route does."""
    # source-scan: both routes run on the GPU with the real checkpoints; the shared installer's call in each route is what is checked
    import inspect

    assert "_install_draft_vocab" in inspect.getsource(
        serving_kernels._route_own_forward
    )
    assert "_install_draft_vocab" in inspect.getsource(
        serving_kernels._route_verify_stack
    )
