"""Chunked prefill utility tests."""

from yunshu_engine.text_utils import (
    detok_segment,
    estimate_prefill_memory,
)


class _PaddedVocabDetok:
    """Mimics SPMStreamingDetokenizer against a padded vocab: the token table ends before
    the sampler can reach, add_token throws IndexError on an out-of-table id and leaves the
    text untouched, and last_segment is the consume-style read of the base class."""

    def __init__(self, table: int = 100):
        self.table = table
        self.reset()

    def reset(self):
        self._text = ""
        self.offset = 0
        self.tokens = []

    def add_token(self, t):
        self.tokens.append(t)
        if t >= self.table:
            raise IndexError(f"token id {t} is outside the tokenizer table")
        self._text += f"t{t}"

    def finalize(self):
        pass

    @property
    def last_segment(self):
        seg = self._text[self.offset :]
        self.offset = len(self._text)
        return seg


class TestDetokSegment:
    """An out-of-table sampled id must not kill the stream (omlx e0053ae1)."""

    def test_in_table_tokens_decode(self):
        d = _PaddedVocabDetok()
        assert detok_segment(d, 5) == "t5"
        assert detok_segment(d, 6) == "t6"

    def test_out_of_table_id_yields_an_empty_segment_and_recovers(self):
        d = _PaddedVocabDetok()
        assert detok_segment(d, 5) == "t5"
        assert detok_segment(d, 500) == ""  # no crash, and no replay of "t5"
        assert detok_segment(d, 6) == "t6"  # the stream keeps flowing

    def test_segment_read_alone_is_guarded(self):
        """The naive detokenizer defers the throw to the decode behind last_segment."""

        class Boom:
            def add_token(self, t):
                pass

            @property
            def last_segment(self):
                raise IndexError("decode of an out-of-table id failed")

        assert detok_segment(Boom()) == ""

    def test_thinker_text_survives_out_of_table_ids(self):
        """The omni thinker path carries the same guard at both of its detok reads."""
        from yunshu_engine.omni_engine import _ThinkerText

        class Proc:
            def __init__(self):
                self.detokenizer = _PaddedVocabDetok()

        t = _ThinkerText(Proc(), stops={99})
        assert t.feed(5) == ""  # held back one step
        assert t.feed(500) == "t5"  # the held good token streams
        assert t.finish() == ""  # the held bad id contributes nothing, no IndexError


class TestEstimatePrefillMemory:
    def test_basic_estimate(self):
        mem = estimate_prefill_memory(1024)
        assert mem > 0

    def test_scales_with_tokens(self):
        small = estimate_prefill_memory(512)
        large = estimate_prefill_memory(2048)
        assert large > small

    def test_head_dim_256_uses_more(self):
        """head_dim > 128 triggers O(n^2) attention."""
        small_dim = estimate_prefill_memory(1024, head_dim=128)
        large_dim = estimate_prefill_memory(1024, head_dim=256)
        assert large_dim > small_dim
