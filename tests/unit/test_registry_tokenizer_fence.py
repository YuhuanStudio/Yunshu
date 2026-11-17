"""The registry collects the tokenizer classes whose prefix-fence reuse is certified from the arch packages."""

from transformers.models.qwen3_5.tokenization_qwen3_5 import Qwen3_5Tokenizer

from yunshu_engine.arch import registry


def test_tokenizer_fence_classes_lists_the_qwen35_tokenizer():
    classes = registry.tokenizer_fence_classes()
    assert isinstance(classes, tuple)
    assert all(isinstance(c, type) for c in classes)
    assert Qwen3_5Tokenizer in classes


def test_tokenizer_fence_classes_is_cached():
    assert registry.tokenizer_fence_classes() is registry.tokenizer_fence_classes()


def test_arch_without_hook_contributes_nothing(monkeypatch):
    import yunshu_engine.arch.dense as dense

    monkeypatch.setattr(dense, "tokenizer_fence_classes", lambda: (int,), raising=False)
    registry.tokenizer_fence_classes.cache_clear()
    try:
        assert int in registry.tokenizer_fence_classes()
        assert Qwen3_5Tokenizer in registry.tokenizer_fence_classes()
    finally:
        monkeypatch.undo()
        registry.tokenizer_fence_classes.cache_clear()
