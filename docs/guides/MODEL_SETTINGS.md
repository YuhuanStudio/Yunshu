# Per-model settings (`model_settings.json`)

A checkpoint can carry a `model_settings.json` in its own directory. It holds the few knobs that belong to one model
rather than to the whole server. The loader is `python/yunshu_engine/model_settings.py`; the fields are the
`ModelSettings` dataclass there. Every field below is read by engine code, and nothing else in the file is.

Global `YUNSHU_*` settings are documented in [CONFIGURATION.md](../../frontend/docs/guides/configuration.mdx).

## Keys

| Key | Type | Default | Read by | Effect |
|---|---|---|---|---|
| `kv_precision` | string: `bf16`, `int8`, `auto`, `q2`, `q3`, `q4` | unset (the global value applies) | `python/yunshu_engine/engine_load.py:466-472` (`_text_kv_format`) | KV cache precision of this checkpoint's decode rows. It is used only when `YUNSHU_KV_PRECISION` is not set explicitly (an explicit global `bf16` wins over the file). Values other than `bf16` are lossy user options; see [KV_CACHE_MATRIX.md](../../frontend/docs/internals/prefix-cache.mdx). |
| `enable_thinking` | boolean | unset (the chat template decides) | `python/yunshu_engine/engine_load.py:529` stores it; `python/yunshu_engine/engine_prompt.py:190-191` uses it as the default | The checkpoint's default for the chat template's `enable_thinking`. A value the request itself sets for `enable_thinking` takes precedence over this default (`engine_prompt.py:188-189` returns it first). |
| `moe_top_k` | integer | `0` (the model's own routed-expert count) | `python/yunshu_engine/engine_load.py:530-533` calls `apply_moe_top_k` in `python/yunshu_engine/moe_optimization.py:57` | Overrides the number of routed experts per token for a MoE checkpoint. Applied only when the value is greater than 0. |
| `quantize` | integer (bits) | `0` (the checkpoint's own, i.e. as it stands on disk) | `python/yunshu_engine/image_pipeline.py:305-313` (`image_quantize_bits`), quantizing as it loads | Bits a **picture** checkpoint is quantized to as it loads, sparing a second tool and a second download. A level the checkpoint's own files already carry wins, per component; the engine warns per part and `image_engine.quantize_stats` reports what runs. **Lossy**: 8 keeps composition and colour, 4 composes differently. `YUNSHU_IMAGE_QUANTIZE` is the global value and is used only when this file does not set one. |

## Loading rules

- The file is read once when the model loads. A missing file means all defaults.
- A file that cannot be parsed is logged as a warning and the defaults are used.
- A key that is not one of the fields above is logged as a warning and ignored (it is never silently applied).
- A value of `null` is ignored and leaves the default in place.
- `moe_top_k` values are converted to `int` before use.
- `enable_thinking` is read as the boolean it is: `true`/`false` (any case, and the strings `"true"`/`"false"`),
  `0`/`1`. Any other value is logged as a warning and leaves the default in place — it is never read as "on", so a
  file that spells the setting `"false"` does not turn thinking on.

## Example

```json
{
  "enable_thinking": false,
  "moe_top_k": 4
}
```

Changing the file requires reloading the model; the values are read at load time.
