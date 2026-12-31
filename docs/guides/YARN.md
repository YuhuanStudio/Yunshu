# Long context with YaRN


YaRN extends the rotary position range of a Qwen3.5-family checkpoint past its native window. Yunshu applies it
with one load-time setting, `YUNSHU_YARN_FACTOR`. It is off by default.

```bash
YUNSHU_YARN_FACTOR=4 yunshu serve -m /path/to/Qwen3.8-27B
```

## What the setting does

| Factor | Effect |
|---|---|
| `1` (default) | The checkpoint's native rope. Nothing changes. |
| `4` | The model is loaded with `rope_parameters` type `yarn`, factor 4, over the checkpoint's native window. On Qwen3.8-27B the context limit grows from 262144 to 1048576 tokens. |

The setting is read when the model loads. Change it, then restart the server before it takes effect. `yunshu config` shows the effective value and where it came from.

With factor 4, every rotary module the model builds takes the scaling: the target attention and the MTP head. The
fused MRoPE attention kernel is turned off for the scaled rope, and attention runs upstream's cos/sin path instead.
The engine counts this fallback as `attn_prologue_scaled_rope`.

## Trade-offs

YaRN changes the position arithmetic at every length, including short prompts. Qwen documents a small quality loss
on short text, and Yunshu runs the same arithmetic for every request. For that reason the default stays `1`, and
YaRN is a quality option rather than a lossless optimization. Recall at long lengths is measured per model; this
guide does not promise a recall figure for any checkpoint.

## Which checkpoints

- Supported: Qwen3.5-family vision-language checkpoints (model types `qwen3_5` and `qwen3_5_moe`).
- Refused at load: other model families (the error names the model type), and text-only Qwen3.5 checkpoints.
- Refused at load: a checkpoint that already declares a rope scaling. Unset the setting to serve it as declared.
- Refused at load: a checkpoint without `rope_parameters` or `max_position_embeddings`.

Any other value below 1, or a non-finite value, is rejected at startup.

## Related

- [INFERENCE.md](../../frontend/docs/internals/overview.mdx) lists the other lossy and lossless options next to this one.
- [KV_CACHE_MATRIX.md](../../frontend/docs/internals/prefix-cache.mdx) covers the KV precision options, which are a separate setting.
