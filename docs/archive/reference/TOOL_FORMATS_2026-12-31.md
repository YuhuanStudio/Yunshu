# Historical guide snapshot

Retained from `dca4e7974` during consolidation. This is a preservation record, not current configuration guidance. Read the [maintained guide](../../../frontend/docs/internals/tool-call-parsing.mdx).

# Native tool formats and structural tags


> Console docs: the maintained, translated version of this page is `/docs/internals/tool-call-parsing` (source `frontend/docs/internals/tool-call-parsing.mdx`). This file stays as the repository-side reference read by tooling.
Yunshu detects the wire format from the model's chat template. Independent readers
cover DeepSeek V3/R1/V3.1 envelopes, DeepSeek V3.2 `function_calls` DSML and V4
`tool_calls` DSML, Harmony tool messages, Hermes JSON, Llama JSON and literal Python
calls, Mistral JSON / `[ARGS]`, GLM newline JSON / key-value tags, and Kimi K2.
Existing MLX readers continue to cover other formats. Python calls are never executed.
Tool names are filtered against the request; each call gets its own ID in streaming.
Arguments are buffered until a complete call is available, then sent after the name.

Forced `tool_choice` uses a native llguidance grammar. Native envelopes can consist
of multiple tokenizer tokens. The XML-like and Python parameter grammars use schema order;
Python optional parameters can be included or omitted. Unsupported grammar/tokenizer combinations
retain the existing unconstrained fallback (a parsed call is not a strict-schema proof).
New families without locally available checkpoints are tested with fixtures, not claimed
as real-model validated.

Without thinking a model sometimes answers a question that needs a tool in plain text. Two ways are dependable:
thinking on, or `tool_choice: "required"` when the client knows that a call is needed (it then always calls).
Qwen4-35B-A3B, one short question with one tool, 64 answers cold and 64 after a restored prefix (2026-12-25):
128 of 128 with either, 64 + 57 with thinking off. A longer system line (63 + 57) or tool description (58 + 38) did not
help. Over 160 prompts that need a tool, thinking off, it made no call in 10.5 % of the answers; exact float32
arithmetic made none in 10.0 %, so this is the model, not the engine's precision.

```json
{
  "response_format": {
    "type": "structural_tag",
    "structures": [
      {
        "begin": "<result>",
        "schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        "end": "</result>"
      }
    ],
    "triggers": ["<result>"]
  }
}
```

This legacy OpenAI/vLLM tags-and-triggers shape is also accepted as
`structured_outputs.structural_tag` (object or JSON string). Reasoning and ordinary
text stay free until a trigger; triggered bodies follow their JSON schema and closing
tag. A trigger is optional, so applications that require a structure must check it
appeared. Every trigger must have a matching structure, with unambiguous prefixes.
Triggers that combine special-token atoms with ordinary text are rejected at
tokenizer binding; use a text-only trigger or a whole special token. Prefixes
of a registered begin marker are supported. Both text and VLM paths use llguidance; tokenizer special reasoning markers are allowed
outside structures. Auto tools may be combined with structural tags. Forced tool choices with
structural tags, and VLM tools with ordinary JSON/CFG constraints, remain
rejected so their independent contracts cannot silently override each other.
Lazy tags preserve model thinking defaults and thinking budgets.

Fixture shapes are inspired by vLLM's `tests/tool_parsers` under Apache-2.0,
Copyright contributors to the vLLM project. Values and all parser/test implementation
are independent; the reviewed upstream revision and files are recorded in `vendor.json`.
Harmony follows OpenAI's published Harmony message format. Structural tags use the
installed MIT-licensed llguidance `StructTag` API. No upstream implementation was copied.

The optional capability probe runs four real HTTP checks (forced, streaming, lazy
output and lazy auto-tools): `yunshu-verify probe toolparse --model /path/to/small-model` submits
`scripts/research/toolparse_smoke.py` as one gpuq job
([Verification](../../guides/VERIFICATION.md#probe-scripts-that-run-directly)); it is not added to existing release/performance ladders.
The lazy-output prompt asks for Tokyo while the hidden schema forces Taipei,
so triggered output must show the constraint engaged rather than natural adherence.
An omitted trigger is valid free output; the auto-tool check separately requires
a parsed call with Taipei while the prompt asks for Tokyo and its visible tool
schema only declares a string.
