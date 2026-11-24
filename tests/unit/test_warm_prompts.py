"""YUNSHU_WARM_PROMPTS resolution (inline text, files, mixed)."""

from yunshu_engine.warm_prompts import resolve_warm_prompts


class TestResolveWarmPrompts:
    """Tests for resolve_warm_prompts()."""

    def test_no_env_var(self, monkeypatch):
        monkeypatch.delenv("YUNSHU_WARM_PROMPTS", raising=False)
        result = resolve_warm_prompts()
        assert result == []

    def test_empty_env_var(self, monkeypatch):
        monkeypatch.setenv("YUNSHU_WARM_PROMPTS", "")
        result = resolve_warm_prompts()
        assert result == []

    def test_single_prompt(self, monkeypatch):
        monkeypatch.setenv("YUNSHU_WARM_PROMPTS", "Hello world")
        result = resolve_warm_prompts()
        assert result == ["Hello world"]

    def test_multiple_prompts_separated(self, monkeypatch):
        monkeypatch.setenv("YUNSHU_WARM_PROMPTS", "Hello||World||Test")
        result = resolve_warm_prompts()
        assert result == ["Hello", "World", "Test"]

    def test_whitespace_trimmed(self, monkeypatch):
        monkeypatch.setenv("YUNSHU_WARM_PROMPTS", "  Hello  ||  World  ")
        result = resolve_warm_prompts()
        assert result == ["Hello", "World"]

    def test_empty_parts_skipped(self, monkeypatch):
        monkeypatch.setenv("YUNSHU_WARM_PROMPTS", "Hello||||World")
        result = resolve_warm_prompts()
        assert result == ["Hello", "World"]

    def test_file_path_not_found_skipped(self, monkeypatch, tmp_path):
        nonexistent = str(tmp_path / "nonexistent.txt")
        monkeypatch.setenv("YUNSHU_WARM_PROMPTS", nonexistent)
        result = resolve_warm_prompts()
        assert result == []

    def test_file_path_reads_content(self, monkeypatch, tmp_path):
        prompt_file = tmp_path / "prompts.txt"
        prompt_file.write_text("System prompt content")
        monkeypatch.setenv("YUNSHU_WARM_PROMPTS", str(prompt_file))
        result = resolve_warm_prompts()
        assert result == ["System prompt content"]

    def test_tilde_expansion(self, monkeypatch, tmp_path):
        monkeypatch.setenv("YUNSHU_WARM_PROMPTS", "~/nonexistent_prompt_file_xyz.txt")
        result = resolve_warm_prompts()
        # File doesn't exist, should be skipped gracefully
        assert result == []

    def test_mixed_inline_and_file(self, monkeypatch, tmp_path):
        prompt_file = tmp_path / "system.txt"
        prompt_file.write_text("System instruction")
        monkeypatch.setenv(
            "YUNSHU_WARM_PROMPTS",
            f"inline text||{prompt_file}||more inline",
        )
        result = resolve_warm_prompts()
        assert result == ["inline text", "System instruction", "more inline"]

    def test_empty_file_skipped(self, monkeypatch, tmp_path):
        prompt_file = tmp_path / "empty.txt"
        prompt_file.write_text("")
        monkeypatch.setenv("YUNSHU_WARM_PROMPTS", str(prompt_file))
        result = resolve_warm_prompts()
        assert result == []
