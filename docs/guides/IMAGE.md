# Image generation

Yunshu serves image models on `/v1/images/generations`, `/v1/images/edits` and `/v1/images/variations`. Which routes work
depends on the checkpoint; the engine is chosen from the model directory (`image_pipeline.image_engine_class`).

| Model | Weights | Routes | Steps (default) | Licence |
|---|---|---|---|---|
| Z-Image-Turbo (MLX 4-bit) | `Z-Image-Turbo-MLX-4bit` | generations, stream, edits / variations (img2img), inpaint, ControlNet, LoRA | 4 | Apache-2.0 |
| Qwen-Image-2.1 | `Qwen/Qwen-Image-2.1` (diffusers layout, 31 GB bf16) | generations, edits (up to 10 reference images), RGBA | 40 | Qwen Research License |

`num_inference_steps` defaults to the engine's own (`default_steps`): 4 for Z-Image Turbo, 40 for Qwen-Image-2.1.

## Qwen-Image-2.1

A 7.1B block-causal transformer with a 64-channel causal VAE and a Qwen3-VL text encoder: one model for generation and
instruction editing. The model code is mflux's (`mflux.models.qwen21`, MIT): `uv sync --extra imagegen`. Yunshu adds the
stepping (one engine task per denoise step, so a decode round of the main LLM runs between two steps), cancellation at a
step boundary, the engine lifecycle and the HTTP contract. See "Backend decision" below.

```bash
# text to image
curl localhost:8000/v1/images/generations -H 'content-type: application/json' -d '{
  "model": "Qwen-Image-2.1", "prompt": "a red panda sticker", "size": "1024x1024", "seed": 42}'

# transparent PNG: the model is asked for an alpha channel (RGBA); other values return RGB
curl localhost:8000/v1/images/generations -H 'content-type: application/json' -d '{
  "model": "Qwen-Image-2.1", "prompt": "a red panda sticker", "background": "transparent"}'

# edit with reference images (multipart: repeat `image`; JSON: `image` plus `images: [..]`), at most 10 in all
curl localhost:8000/v1/images/edits -F model=Qwen-Image-2.1 -F image=@subject.png -F image=@scene.png \
  -F prompt="Place the subject from image 1 in the setting of image 2."
```

Sizes are multiples of 32 (the route accepts multiples of 64 up to 2048). `background` is `auto` / `opaque` (RGB PNG) or
`transparent` (RGBA PNG). ControlNet, inpainting masks, LoRA and the progress stream are not available for this model
and answer 501 by name. Reference images are resized by mflux to a 1024-pixel budget.

**Licence.** The Qwen Research License allows personal and research use; commercial use needs a separate licence from
Alibaba. The weights are not redistributed by Yunshu.

## How Qwen-Image-2.1 runs

Yunshu depends on mflux for the model code and forks none of it. The stepped driver
runs mflux's own `QwenImage21Edit.generate_image` inside a greenlet whose in-loop callback hands control back after each
step, so a fixed-seed image is bit-identical to mflux's and no model file is forked.

## Not yet served

- **MiniMax H3-Image** (33B, 4K output, six distilled steps): fits in memory beside the LLM but has no MLX Python port
  and its weights are not on disk; see the SPEC-37 report for what it needs.
- **MiniMax H3 video**: feasibility only; a 15-second 2K clip is hours of compute on one M5 Max. The H3 licence
  excludes the US, EU, UK and South Korea.
