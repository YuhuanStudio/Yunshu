"""S2: the three family branches (Clef head backbone, embedding instruction, GLM tool format) are Traits."""

from types import SimpleNamespace

from yunshu_engine import tool_format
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


def test_glm_tool_format_by_name_hint() -> None:
    tpl = "{% for t in tools %}<tool_call>{{ t }}</tool_call>{% endfor %}"
    glm = SimpleNamespace(chat_template=tpl, name_or_path="/m/GLM-4.7-4bit")
    other = SimpleNamespace(chat_template=tpl, name_or_path="/m/other")
    assert tool_format.native_format(glm) is tool_format.GLM
    assert tool_format.native_format(other) is not tool_format.GLM
