# Per-model settings (`model_settings.json`)

A checkpoint can carry a `model_settings.json` file in its own directory. It holds the few settings that belong to one model and not to the whole server.

```json
{
  "enable_thinking": false,
  "moe_top_k": 4
}
```

Server-wide `YUNSHU_*` settings are in the [configuration guide](../../frontend/docs/guides/configuration.mdx). The loader is `python/yunshu_engine/model_settings.py`.

## Keys

| Key | Type | Default | Effect |
|---|---|---|---|
| `kv_precision` | `bf16`, `int8`, `auto`, `q2`, `q3`, `q4` | unset | precision of the KV cache, the model's memory of what it has read |
| `enable_thinking` | boolean | unset | default of the chat template's `enable_thinking` |
| `moe_top_k` | integer | `0` | number of experts each token uses in a mixture-of-experts model |
| `quantize` | integer (bits) | `0` | bits a **picture** checkpoint is quantized to as it loads |

- **`kv_precision`** is used only when `YUNSHU_KV_PRECISION` is not set. An explicit global `bf16` wins over the file. Everything but `bf16` is lossy. `auto`, `q2`, `q3` and `q4` work on text-only checkpoints only; a vision-language checkpoint accepts `bf16` or `int8`.
- **`enable_thinking`**: a value set by the request itself wins.
- **`moe_top_k`** applies only when greater than 0.
- **`quantize`** is lossy: 8 keeps composition and colour, 4 composes differently. A level the checkpoint's files already carry wins, per component, with a warning. `YUNSHU_IMAGE_QUANTIZE` is the global value, used only when this file sets none.

## How the file is read

- It is read once, when the model loads. Reload the model after a change.
- No file means all defaults.
- A file that cannot be parsed is logged as a warning, and the defaults are used.
- An unknown key is logged as a warning and ignored. A `null` value leaves the default.
- `enable_thinking` accepts `true`, `false`, the strings `"true"` and `"false"` in any case, and `0` or `1`. Anything else is logged and ignored, so `"false"` never turns thinking on.
