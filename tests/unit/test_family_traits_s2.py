"""S2: the two family branches (Clef head backbone, embedding instruction) are Traits."""

import json

import pytest

from yunshu_engine.arch import registry
from yunshu_gateway.server_tools.research.rank import embedding_inputs


def test_joint_head_backbone_is_a_trait() -> None:
    assert registry.traits("qwen3_5").joint_head
    assert not registry.traits("llama").joint_head
    assert not registry.traits("gemma4").joint_head


def test_embedding_instruction_by_model_name() -> None:
    out = embedding_inputs("Qwen3-Embedding-0.6B", ["q", "doc"])
    assert out[0].startswith("Instruct: Retrieve web excerpts") and out[0].endswith(
        "Query: q"
    )
    assert out[1] == "doc"
    assert embedding_inputs("bge-small", ["q"]) == ["q"]


@pytest.mark.parametrize(
    "name,query,instructed",
    [
        # the declaration decides, whatever the name says
        ("renamed", "Instruct: Given a web search query...\nQuery:", True),
        ("Qwen3-Embedding-0.6B", "task: search result | query: ", False),
        ("renamed", "", False),
        # no declaration: the name is the last resort
        ("Qwen3-Embedding-0.6B-4bit-DWQ", None, True),
        ("bge-small", None, False),
    ],
)
def test_the_declared_query_prompt_comes_before_the_name(
    tmp_path, name, query, instructed
) -> None:
    if query is not None:
        (tmp_path / "config_sentence_transformers.json").write_text(
            json.dumps({"prompts": {"query": query}})
        )
    out = embedding_inputs(name, ["q"], str(tmp_path))[0]
    assert out.startswith("Instruct: Retrieve web excerpts") is instructed
