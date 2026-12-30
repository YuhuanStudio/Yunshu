"""The model card's description is the checkpoint README's own first real prose paragraph (never synthesized),
skipping MLX conversion boilerplate and falling back to the base model's README from the local HF cache."""

from __future__ import annotations

import pytest

from yunshu_engine.model_card import (
    introduction,
    readme_introduction,
    readme_summary,
)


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


@pytest.mark.parametrize(
    "name,readme,starts",
    [
        # a name in bold at the head of a line is prose, not a list item
        (
            "drama-3",
            "# D\n\n**Drama 3** is Fish Audio's new-generation text-to-speech model for long scenes.\n",
            "Drama 3 is Fish Audio's",
        ),
        # a request, a caption or another program's sentence is not the model's introduction
        (
            "Qwen3.5-9B",
            "SGLang is a fast serving framework for large language models and vision models.\n\n"
            "Over recent months we worked on this. Qwen3.5 represents a leap forward in multimodal learning.\n",
            "Over recent months",
        ),
        (
            "Qwen3-VL-2B-Instruct",
            "Meet Qwen3-VL — the most powerful vision-language model in the Qwen series to date.\n",
            "Meet Qwen3-VL",
        ),
    ],
)
def test_the_introduction_is_the_paragraph_about_the_model(name, readme, starts):
    assert introduction(readme, name).startswith(starts)


def test_a_readme_of_usage_alone_has_no_introduction():
    usage = "laya.load() builds the model without a random initialisation, so loading is faster.\n"
    assert introduction(usage, "laya") is None


def test_a_long_introduction_may_mention_its_heritage_and_the_name_its_version():
    text = (
        "The Qwen3 Embedding model series is the latest model of the Qwen family, built for text embedding and ranking. "
        + "It offers many sizes and covers many tasks for many people in many places around the world today. "
        * 2
        + "This series inherits the multilingual skills of its foundation.\n"
    )
    assert introduction(text, "Qwen3-Embedding-0.6B").startswith("The Qwen3 Embedding")
    said = "VoxCPM is a novel tokenizer-free speech system for natural voices.\n"
    assert introduction(said, "VoxCPM1.5") == said.strip()
