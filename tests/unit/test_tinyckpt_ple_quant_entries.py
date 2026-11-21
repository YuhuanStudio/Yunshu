from yunshu_verify.tinyckpt import is_ple_shard_entry


def test_ple_shard_entries_are_recognised():
    base = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
    assert is_ple_shard_entry(f"{base}.shards.77")
    assert is_ple_shard_entry(f"{base}.shard_3")
    assert not is_ple_shard_entry("language_model.model.layers.1.mlp.up_proj")
