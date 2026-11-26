"""Shared helpers of test_engine_embed_pool.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from yunshu_engine.text_embedder import TextEmbedder


class _FakeConfig:
    """Minimal model config with hidden_size."""

    hidden_size = 64
    d_model = None
    n_embd = None
    embed_dim = None


class _FakeModel:
    """Mock model that returns predictable hidden states."""

    config = _FakeConfig()

    def __call__(self, input_ids):
        # Return shape [batch=1, seq_len, hidden_size=64]
        import mlx.core as mx

        seq_len = input_ids.shape[1]
        # Return ones so mean pooling gives all-ones
        return mx.ones((1, seq_len, 64))


class _FakeTokenizer:
    """Mock tokenizer."""

    def encode(self, text, **kwargs):
        if not text.strip():
            return []
        return list(range(len(text)))


def _make_loaded_engine():
    """A TextEmbedder over a fake model and tokenizer."""
    return TextEmbedder(_FakeModel(), _FakeTokenizer(), "fake")
