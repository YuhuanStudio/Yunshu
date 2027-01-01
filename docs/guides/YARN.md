# Long context with YaRN

YaRN lets a Qwen3.5-family model read more text than its native window allows. It is one setting, read when the model loads, and it is off by default.

```bash
YUNSHU_YARN_FACTOR=4 yunshu serve -m /path/to/Qwen3.8-27B
```

| Factor | Effect |
|---|---|
| `1` (default) | the checkpoint's native position encoding; nothing changes |
| `4` | the window grows by 4 times; on Qwen3.8-27B from 262,144 to 1,048,576 tokens |

Restart the server after a change. `yunshu config` shows the value and where it came from.

## What it costs

YaRN changes the position arithmetic for every request, short ones too. Qwen documents a small quality loss on short text. That is why it is an option and not a default. How well a model recalls at long lengths is measured per model, and this page promises no figure.

Inside the engine, every rotary module of the model takes the scaling, including the target attention and the MTP draft head. The fused MRoPE attention kernel is switched off and attention runs the upstream cos/sin path (counted as `attn_prologue_scaled_rope`). The load fails if a module does not take the scaling.

## Which checkpoints work

- Supported: Qwen3.5-family vision-language checkpoints (model types `qwen3_5` and `qwen3_5_moe`).
- Refused at load: other model families, and text-only Qwen3.5 checkpoints. The error names the model type.
- Refused at load: a checkpoint that already declares a rope scaling. Unset the setting to serve it as declared.
- Refused at load: a checkpoint without `rope_parameters` or `max_position_embeddings`.
- Rejected at startup: a value below 1 or not finite.

See also: [speed and memory options](../../frontend/docs/internals/overview.mdx) and [KV cache options](../../frontend/docs/internals/prefix-cache.mdx).
