# Image generation

Yunshu serves image models on `/v1/images/generations`, `/v1/images/edits` and `/v1/images/variations`. Which routes work
depends on the checkpoint; the engine is chosen from the model directory (`image_pipeline.image_engine_class`).

| Model | Weights | Routes | Steps (default) | Licence |
|---|---|---|---|---|
| Z-Image-Turbo | `filipstrand/Z-Image-Turbo-mflux-4bit` or `Tongyi-MAI/Z-Image-Turbo` | generations, stream, edits / variations (img2img), inpaint (`mask`), ControlNet, LoRA / LoKr | 4 | Apache-2.0 |
| Qwen-Image-2.1 | `Qwen/Qwen-Image-2.1` (diffusers layout, 31 GB bf16) or an mflux 8-bit copy (18.5 GB) | generations, edits (up to 10 reference images), RGBA, mask, img2img, ControlNet, LoRA / LoKr, negative prompt | 40 | Qwen Research License |
| Qwen-Image-2.1-Turbo | `Qwen/Qwen-Image-2.1-Turbo` or an mflux 8-bit copy | as above without guidance | 8 | Qwen Research License |

`num_inference_steps` defaults to the engine's own (`default_steps`): 4 for Z-Image Turbo, 40 for Qwen-Image-2.1, 8 for its Turbo.

## Z-Image-Turbo

The model code is mflux's (`uv sync --extra imagegen`); Yunshu puts the server around it: one engine task per part of a
picture (text encoding, each denoise step, the VAE) so that a chat model keeps answering, cancellation between parts,
files found in the models directory, and a bounded buffer cache. A checkpoint in the former `Z-Image-Turbo-MLX-4bit`
packing is refused at load with the name to pull instead.

**Which copy.** Compared with the original bf16 weights over six prompts at one seed:

| Copy | Size | Mean pixel difference (of 255) | Use it |
|---|---|---|---|
| 8-bit, made with `mflux-save --model Tongyi-MAI/Z-Image-Turbo --quantize 8 --path DIR` | 10 GB | 6.2: same composition and colours | closest to the original |
| `filipstrand/Z-Image-Turbo-mflux-4bit` | 5.5 GB | 24.2: a good picture, often composed differently | Macs short of memory |

**Sizes.** A side is at most 2048 px (the model card's range is 512 x 512 to 2048 x 2048; far beyond it the picture
is mostly noise); a larger request is a `400`. At 2048 px a denoise step is cut between its blocks and the decode between
its layers, so a chat beside it waits under a second; one such picture takes about 33 s on an M5 Max (8-bit, 4 steps),
6 s at 1024 px.

Turbo runs without guidance: `negative_prompt` and a `guidance_scale` above 1 are refused with `400`.

- **Image to image, not instructions**: Z-Image-Turbo is a text-to-image model. `/v1/images/edits` (and `/variations`)
  redraw the source picture under the prompt: composition and colours stay, so "paint the house blue" leaves a red house
  red. Describe the whole picture you want, send a `mask` to change one area, or use Qwen-Image-2.1 to edit by
  instruction (the model card's `edit_mode` says which a model does). `denoise_strength` sets how far the result moves
  (0 keeps the source, 1 ignores it; edits default 0.6). As ComfyUI's `denoise`: the steps you ask for all run, on the
  tail of a schedule of `steps / strength` steps.
- **Inpainting**: send `mask` to `/v1/images/edits`, a PNG the size of the image whose **transparent** areas are painted
  anew from the prompt (the OpenAI convention); the rest of the picture is kept pixel for pixel. A partly transparent
  pixel blends. A mask without transparency, or of another size, is a `400`.
- **ControlNet**: put a `*controlnet*.safetensors` file (Z-Image-Turbo-Fun-Controlnet-Union) in the models directory (or
  its `controlnet/` subfolder) and send `control_image` to `/v1/images/generations`. The image is used as it is, and the
  model expects a control map, not a picture: an edge or depth map, **white on black** (or pose). Make it yourself;
  Yunshu runs no preprocessor. A dark drawing on a light ground comes back nearly copied. `control_scale` defaults to
  0.9 (the official Turbo example of these weights; the model card names 0.65 to 1.00). 0.5 to 0.7 follows the prompt
  more closely.
- **LoRA and LoKr**: put the `.safetensors` in the models directory or its `loras/` subfolder and name it in the prompt,
  `<lora:NAME:0.8>`, several times to stack. kohya / ComfyUI, PEFT / diffusers and LyCORIS LoKr key names are read.
  A name that matches no file, or a file that does not fit this model (every module has to match; text-encoder weights,
  LoHa and DoRA are not served), is a `400`: no picture is made without it.
- **Prompt weights**: `(word:1.2)`.

Files are looked for in the configured models directory (`YUNSHU_MODELS_DIR`, else `~/.yunshu/models`) and beside the
served model; symlinks are followed. The working directory is not searched.

### A smaller model, without making a copy first

A picture model is normally served as it stands on disk, and a smaller copy means running `mflux-save` first — a second
tool and a second download. Ask for the smaller one instead:

```bash
YUNSHU_IMAGE_QUANTIZE=8 yunshu serve      # or "quantize": 8 in the checkpoint's own model_settings.json
```

`8` keeps composition and colour, `4` composes differently. **It is a lossy choice and nothing turns it on by itself.**
Measured on one prompt at one seed (1024×1024, 8 steps), against the same checkpoint with nothing asked: `8` moves the
pixels by 1.8 of 255 on average (21 % of pixels move by more than 2), `4` by 27.9.

It saves what stays in memory, and the load peaks *below* the file's own size. Measured on Z-Image Turbo's full-precision
snapshot (32.8 GB on disk, a 6.2B fp32 transformer): asking `8` peaks a load at 12.6 GB and settles at 11.0 GB, against
21.8 GB and 20.5 GB when nothing is asked — and the picture comes out the ready-made 8-bit checkpoint's, byte for byte.
mflux converts and quantizes shard by shard, so the whole full-precision model is never in memory at once.

**A level a checkpoint's files already carry wins.** mflux resolves the stored level of a component against the request and
takes the stored one (its `QuantizationResolution` rule `conflict`, with its own line *pre-quantized at N-bit, ignoring*);
and a layer whose file holds no scales is left at the width it was saved at. Nothing is refused and nothing on disk is
rewritten — a load always answers, with the picture the files make. A checkpoint **built from parts at different
precisions** — an 8-bit text encoder and VAE beside a full-precision transformer, as a hand-assembled directory of symlinks
is — is the case where the request reaches nothing: mflux quantizes only the layers whose own file carries scales, so the
full-precision part is left untouched and the picture is the untouched one's. The load line names all three numbers there —
what was asked, what mflux settled on, and what each part runs at — as a warning, so it is impossible to miss in a log.

To read what runs without the log, a loaded picture model's stats say it: `GET /v1/models` under `yunshu.stats.quantize`,
and the same object on the debug routes (`/debug/models`, `/debug/engine`, `YUNSHU_DEBUG_ROUTES=1`). `quantize` is one
number when every part runs at that width and each part by name otherwise (`{"text_encoder": 16, "transformer": 16,
"vae": 8}`); `quantize_asked` comes beside it only when the request differs. It is `null` before a load and when the model
has no leaves to read and mflux reports no level either — nothing is claimed that was not measured.

## Qwen-Image-2.1

A 7.1B block-causal transformer with a 64-channel causal VAE and a Qwen3-VL text encoder: one model for generation and
instruction editing. The model code is mflux's (`mflux.models.qwen21`, MIT): `uv sync --extra imagegen`. Yunshu adds the
stepping (one engine task per denoise step, so a decode round of the main LLM runs between two steps), cancellation at a
step boundary, the engine lifecycle and the HTTP contract. See "Backend decision" below.

Above half a megapixel a step also pauses between transformer blocks and the VAE decodes in parts, with the same pixels as
a whole decode, so a chat beside a 2048 px picture keeps answering.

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
`transparent` (RGBA PNG). The progress stream and `/variations`-style img2img beyond what `edits` does are not available for
this model and answer 501 by name. Reference images are resized by mflux to a 1024-pixel budget.

- **Negative prompt and guidance** (not Turbo): `negative_prompt` and `guidance_scale` above 1. A negative prompt without
  a `guidance_scale` runs at 4.0. Guidance runs the transformer twice a step.
- **Mask**: `mask` on `/v1/images/edits`, the OpenAI convention (transparent areas are painted anew), one source image. The prompt of an
  edit is an instruction ("add a blue ball"): a bare description of the wanted object may leave the masked area empty.
- **Image to image**: `denoise_strength` on an edit starts from the source instead of from noise (without it the source
  is only a reference and the picture is made from noise).
- **ControlNet**: put `Qwen-Image-2.1-Fun-Controlnet-Union.safetensors` (7.6 GB, `alibaba-pai`, its own licence) in the
  models directory or `controlnet/` under it and send `control_image` to `/v1/images/generations`. Its file name has to
  say `qwen`. The branch is read on first use and shares the loaded model.
- **LoRA and LoKr**: `<lora:NAME:0.8>` in the prompt, found as for Z-Image, or `load_lora_adapter(path, scale)` — the
  strength the pictures are drawn at until `unload_lora_adapter()`. The rank is the file's own; a file-based adapter
  carries it in the shapes it stores. Every key of the file has to name a layer of the transformer, otherwise `400`.

**Licence.** The Qwen Research License allows personal and research use; commercial use needs a separate licence from
Alibaba. The weights are not redistributed by Yunshu.

## How Qwen-Image-2.1 runs

Yunshu depends on mflux for the model code and forks none of it. The stepped driver
runs mflux's own `QwenImage21Edit.generate_image` inside a greenlet whose in-loop callback hands control back after each
step, so a fixed-seed image is bit-identical to mflux's and no model file is forked.

## The settings inside the picture

Off unless asked. A picture carries the settings that made it — the prompt, the negative prompt, the seed, the steps, the
guidance, the size, the model and its LoRAs — and that text travels with the file to everybody it is shared with. So you
ask for it, per request or for the whole server:

```bash
curl localhost:8000/v1/images/generations -H 'content-type: application/json' -d '{
  "model": "Z-Image-Turbo", "prompt": "a red panda sticker", "seed": 42, "embed_metadata": true}'

YUNSHU_IMAGE_METADATA=1 yunshu serve      # every picture, unless a request says "embed_metadata": false
```

What lands in the file, and why that shape:

| Where | What | Who reads it |
|---|---|---|
| PNG text chunk `parameters` | the prompt, then `Negative prompt: …`, `Steps: 40, CFG scale: 4.0, Seed: 42, Size: 1024x1024, Model: …, LoRA: name: 0.8` | AUTOMATIC1111's web UI and the tools that copied it — the form most picture tools look for |
| PNG text chunk `yunshu:recipe` | the same settings as exact JSON | anything that needs the seed or a prompt with a comma in it; the `parameters` line splits on commas and loses those |
| EXIF `UserComment` (tag `0x9286`) | the same JSON, for a JPEG or WebP reply | `response_format: jpeg` / `webp` have no text chunks, so the settings move into EXIF; mflux writes this tag the same way |

The LoRA is named by its file, never by a path on this machine. A preview of a halfway step carries no settings — only the
picture that is returned does. mflux's own metadata writer is not used: its XMP packet and IPTC records name MFLUX as the
creator, the credit and the by-line, which is not a claim this server makes.

Reading settings back out is `yunshu_engine.image_metadata.read(bytes)` — the PNG chunk first, then EXIF; a picture with no
settings, or one another tool wrote as a bare `parameters` line, reads as `None`. There is no HTTP route for it yet.

## Not yet served

- **MiniMax H3-Image** (33B, 4K output, six distilled steps): fits in memory beside the LLM but has no MLX Python port
  and its weights are not on disk; see the SPEC-37 report for what it needs.
- **MiniMax H3 video**: feasibility only; a 15-second 2K clip is hours of compute on one M5 Max. The H3 licence
  excludes the US, EU, UK and South Korea.

<!-- BEGIN mflux-surface (written by scripts/dev/mflux_surface.py --doc) -->

## Every picture interface mflux has

What a person can ask of a picture model, and what happens when they ask. Read from the mflux that is installed
(`uv sync --extra imagegen`). The table is written by `python scripts/dev/mflux_surface.py --doc`, and a test
fails when an upgrade of mflux brings an option this table does not answer.

| what you can ask for | mflux calls it | with us |
|---|---|---|
| what to draw | `--prompt` | yes — `prompt` |
| the text read from a file | `--prompt-file` | no — the request carries the prompt; a server does not read a path a caller names |
| what to keep out of the picture | `--negative-prompt` | yes for Qwen-Image-2.1; Z-Image-Turbo runs without guidance and answers `400` |
| how strongly the text is followed | `--guidance`, `--cfg-end`, `--uncond-skip-layers` | yes for Qwen-Image-2.1 as `guidance_scale`; Z-Image-Turbo answers `400` |
| how many passes (quality against time) | `--steps` | yes — `num_inference_steps` (4 for Z-Image-Turbo, 40 for Qwen-Image-2.1, 8 for its Turbo) |
| the same picture again | `--seed` | yes — `seed` |
| several pictures at once | `--auto-seeds` | yes — `n`, up to 10 |
| the picture's width and height | `--height`, `--width`, `--output-resolution`, `--resolution` | yes — `size`; a side is at most 2048 px |
| the noise schedule | `--scheduler` | not yet — the model's own schedule |
| how far the result moves from a picture you send | `--image`, `--image-path`, `--image-strength`, `--input-image-path`, `--strength` | yes — `denoise_strength` on an edit (0 keeps your picture, 1 ignores it) |
| pictures an edit works from | `--image-paths`, `--reference-image` | yes for Qwen-Image-2.1 — up to 10 pictures on an edit |
| several pictures mixed, each with its own weight | `--redux-image-paths`, `--redux-image-strengths` | not yet |
| change only part of the picture | `--mask-path`, `--masked-image-path`, `--mask-image` | yes — `mask` on an edit; its transparent areas are painted anew |
| pick the area from words instead of drawing a mask | `--auto-mask` | not yet — you draw the mask yourself |
| carry the picture past its edges | `--softness` | not yet |
| a sketch, edge or depth map that shapes the composition | `--controlnet-image-path`, `--controlnet-strength`, `--control` | yes — `control_image` and `control_scale`; bring your own edge, depth or pose map |
| which control file to use | `--controlnet-path` | yes — a `*controlnet*.safetensors` in the models directory |
| save the computed edge or depth map | `--controlnet-save-canny` | not yet — Yunshu runs no preprocessor, so make the map yourself |
| a depth map | `--depth-image-path`, `--save-depth-map` | not yet — send your own depth map as `control_image` |
| a style or character add-on | `--lora-style`, `--lora`, `--lora-paths`, `--lora-scales` | yes — `<lora:name:scale>` in the text, or `load_lora_adapter` |
| fuse an add-on into the weights | `--bake-lora` | not yet |
| skip passes for speed (loses detail) | `--step-cache-ratio`, `--use-step-cache`, `--step-cache-threshold` | not yet — it loses detail, and a lossy shortcut is never on by default |
| reuse attention between passes | `--use-kv-cache` | not yet |
| make a big picture in pieces | `--vae-tiling`, `--vae-tile-size` | yes, by itself above a megapixel, so a chat beside a big picture keeps answering |
| the arithmetic precision | `--compute-precision`, `--vae-full-precision`, `--float32` | not yet — the checkpoint's own |
| a smaller decoder or text encoder (loses detail) | `--small-text-encoder`, `--small-decoder`, `--text-encoder-quantize` | not yet — it loses detail |
| a model rewrites your text first | `--expand-prompt`, `--instruction`, `--enhance-prompt`, `--top-p`, `--temperature`, `--max-tokens`, `--instructions` | not yet |
| a model checks the picture and tries again | `--verify`, `--verify-retries` | not yet |
| text drawn inside the picture | `--text-images`, `--strict-caption-validation` | not yet |
| a transparent background | `--matte-output`, `--flatten-alpha` | yes for Qwen-Image-2.1 — `background: transparent` |
| the pixel-space decoder | `--pid-decode`, `--pid-degrade-sigma` | not yet |
| heatmaps of what the model looked at | `--concept`, `--heatmap-layer-indices`, `--heatmap-timesteps` | not yet |
| trying clothes on a photo of you | `--person-image`, `--person-mask`, `--garment-image` | not yet |
| a named set of settings | `--preset` | not yet |
| which model file | `--base-model`, `--model-reference`, `--model`, `--path` | yes — `model` |
| shrink the model's weights as it loads | `--quantize` | yes — `YUNSHU_IMAGE_QUANTIZE` (or `quantize` in the checkpoint's own `model_settings.json`), 4 or 8; off unless asked, and a level the checkpoint's files already carry wins over it — nothing is refused, nothing on disk is rewritten, and the stats say what runs |
| a limit on memory | `--low-ram`, `--mlx-cache-limit-gb` | no — the engine's memory ledger and the picture layer's cache limit do this for every model |
| stop making pictures when the battery runs low | `--battery-percentage-stop-limit` | not yet |
| write the picture to a file you name | `--format`, `--dir`, `--output`, `--save-full-image` | no — the reply carries the picture (b64_json or url); a server does not write to a path a caller names |
| the settings saved inside the picture | `--config-from-metadata`, `--no-metadata` | yes — `embed_metadata` on a picture request, or `YUNSHU_IMAGE_METADATA`; off unless asked, because a prompt inside a file somebody shares is told to everybody |
| pictures of the halfway steps | `--stepwise-image-output-dir` | yes for Z-Image-Turbo — a stream of halfway pictures; Qwen-Image-2.1 answers `501` |
| mflux's own command-line tools | `--command`, `--fix`, `--print`, `--update`, `--check`, `--make-conf`, `--paths`, `--hf-symlink`, `--config`, `--resume`, `--dry-run` | no — options of mflux's own commands (completions, checks, library, conversion, training) |
<!-- END mflux-surface -->
