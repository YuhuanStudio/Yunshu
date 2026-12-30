"""The model card's description is the checkpoint README's own first real prose paragraph (never synthesized),
skipping MLX conversion boilerplate and falling back to the base model's README from the local HF cache."""

from __future__ import annotations

from yunshu_engine.model_card import readme_introduction, readme_summary


def _readme(d, text: str):
    d.mkdir(parents=True, exist_ok=True)
    (d / "README.md").write_text(text, encoding="utf-8")
    return d


NOTE = "MLX conversion of [google/gemma-4-E2B-it](https://hf.co/google/gemma-4-E2B-it) for Apple silicon."


def test_conversion_note_only_is_omitted(tmp_path):
    p = _readme(
        tmp_path / "m",
        "---\nbase_model: google/gemma-4-E2B-it\n---\n\n# org/model-4bit\n\n"
        + NOTE
        + "\n\n- Variant: `4bit`\n",
    )
    assert readme_summary(p, hub_cache=tmp_path / "hub") is None
    q = _readme(
        tmp_path / "q",
        "# Qwen3.5-0.8B-MLX-bf16\n\nThis model was converted to MLX format from Qwen/Qwen3.5-0.8B using mlx-vlm.\n",
    )
    assert readme_summary(q, hub_cache=tmp_path / "hub") is None


def test_prefers_real_prose_after_the_conversion_note(tmp_path):
    p = _readme(
        tmp_path / "m",
        "# T\n\n" + NOTE + "\n\nA compact multilingual model for chat and tools.\n",
    )
    assert (
        readme_summary(p, hub_cache=tmp_path / "hub")
        == "A compact multilingual model for chat and tools."
    )


def test_falls_back_to_the_base_models_cached_readme(tmp_path):
    hub = tmp_path / "hub"
    _readme(
        hub / "models--google--gemma-4-E2B-it" / "snapshots" / "abc",
        "---\nlicense: gemma\n---\n\n# Gemma 4\n\n![x](y.png)\n\nGemma is a family of **open** models built from [Gemini](https://g.co) research.\n",
    )
    p = _readme(
        tmp_path / "m",
        "---\nbase_model:\n- google/gemma-4-E2B-it\n---\n\n" + NOTE + "\n",
    )
    assert (
        readme_summary(p, hub_cache=hub)
        == "Gemma is a family of open models built from Gemini research."
    )
    assert readme_introduction(p, hub_cache=hub)[1] == "google/gemma-4-E2B-it"


def test_none_without_readme_and_capped_with_wrapping(tmp_path):
    assert readme_summary(tmp_path, hub_cache=tmp_path / "hub") is None
    p = _readme(
        tmp_path / "w",
        "# T\n\n```bash\npip install x\n```\n\nA **fast** model that\nwraps over two lines.\n",
    )
    assert (
        readme_summary(p, hub_cache=tmp_path / "hub")
        == "A fast model that wraps over two lines."
    )
    p = _readme(tmp_path / "l", "It is a " + "word " * 400)
    out = readme_summary(p, hub_cache=tmp_path / "hub")
    assert out is not None and len(out) <= 601 and out.endswith("…")
