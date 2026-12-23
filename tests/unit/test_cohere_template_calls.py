"""Command R7B and Command A tool-call template excerpts (Cohere's Jinja)."""

import importlib.metadata
import importlib.util
import json
import sys
import types
from types import SimpleNamespace

import jinja2
import pytest

from yunshu_engine.tool_call_streamer import ToolCallStreamer
from yunshu_engine.tool_format import formats_for_tokenizer, parse_tool_output

# The assistant tool-call sections of the checkpoint templates, kept as Jinja,
# including their differing ID expressions. Arguments are objects as in the
# assistant message supplied to apply_chat_template.
R7B = """<|START_ACTION|>[
    {% for tc in message.tool_calls %}
    {"tool_call_id": "{{ tool_idx.value }}", "tool_name": "{{ tc['function']['name'] }}", "parameters": {{ tc['function']['arguments']|tojson }}}{% if not loop.last %},{% endif %}
    {% set tool_idx.value = tool_idx.value + 1 %}
    {% endfor %}
]<|END_ACTION|>"""
COMMAND_A = """<|START_ACTION|>[
            {%- for tc in message.tool_calls %}
    {"tool_call_id": "{%- if regen_tool_call_ids -%}{{ tool_idx.value }}{%- else -%}{{ tc.id }}{%- endif -%}", "tool_name": "{{ tc['function']['name'] }}", "parameters": {{ tc['function']['arguments']|tojson }}}{% if not loop.last %},{% endif %}
                {%- set tool_idx.value = tool_idx.value + 1 %}
            {%- endfor %}
]<|END_ACTION|>"""


@pytest.fixture
def pure_upstream(monkeypatch):
    # Import only mlx-vlm's pure-Python tool registry and parser. Importing its
    # package initializer also imports MLX, which is not needed for this test.
    root = importlib.metadata.distribution("mlx-vlm").locate_file("mlx_vlm")
    for name, path in [
        ("mlx_vlm", root),
        ("mlx_vlm.tools", root / "tools"),
        ("mlx_vlm.tools.parsers", root / "tools" / "parsers"),
    ]:
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        "mlx_vlm.tools.registry", root / "tools" / "registry.py"
    )
    registry = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, registry)
    spec.loader.exec_module(registry)
    sys.modules["mlx_vlm.tools"].load_tool_module = registry.load_tool_module
    monkeypatch.delitem(sys.modules, "mlx_vlm.tools.parsers.cohere2_moe", raising=False)


@pytest.mark.parametrize("template", [R7B, COMMAND_A])
def test_rendered_calls_and_forced_stream(pure_upstream, template):
    calls = [
        {"id": str(i), "function": {"name": name, "arguments": {"city": city}}}
        for i, (name, city) in enumerate((("weather", "Taipei"), ("time", "Oslo")))
    ]
    rendered = jinja2.Template(template).render(
        message={"tool_calls": calls},
        tool_idx=jinja2.utils.Namespace(value=0),
        regen_tool_call_ids=False,
    )
    formats = formats_for_tokenizer(SimpleNamespace(chat_template=template))
    assert formats[0].name == "cohere2_moe"
    parsed, rest = parse_tool_output(rendered, formats)
    assert rest == ""
    assert [(c["name"], json.loads(c["arguments"])) for c in parsed] == [
        ("weather", {"city": "Taipei"}),
        ("time", {"city": "Oslo"}),
    ]
    stream = ToolCallStreamer(formats, forced_tool_name="time")
    output = []
    for char in rendered:
        output += stream.process_token(char)
    output += stream.flush()
    assert "".join(o.text for o in output) == ""
    assert [
        (o.tool_call.name, json.loads(o.tool_call.arguments))
        for o in output
        if o.tool_call
    ] == [("time", {"city": "Oslo"})]
