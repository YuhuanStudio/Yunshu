# Image generation

Yunshu serves image models on `/v1/images/generations`, `/v1/images/edits` and `/v1/images/variations`. Which routes work
depends on the checkpoint; the engine is chosen from the model directory (`image_pipeline.image_engine_class`).

| Model | Weights | Routes | Steps (default) | Licence |
|---|---|---|---|---|
| Z-Image-Turbo | `filipstrand/Z-Image-Turbo-mflux-4bit` or `Tongyi-MAI/Z-Image-Turbo` | generations, stream, edits / variations (img2img), inpaint (`mask`), ControlNet, LoRA / LoKr | 4 | Apache-2.0 |
| Qwen-Image-2.1 | `Qwen/Qwen-Image-2.1` (diffusers layout, 31 GB bf16) or an mflux 8-bit copy (18.5 GB) | generations, edits (up to 10 reference images), RGBA, mask, img2img, ControlNet, LoRA / LoKr, negative prompt | 40 | Qwen Research License |
| Qwen-Image-2.1-Turbo | `Qwen/Qwen-Image-2.1-Turbo` or an mflux 8-bit copy | as above without guidance | 8 | Qwen Research License |
| FLUX.2-klein-4B | `mflux-community/flux2-klein-4b-mflux-q4` (4.620 GB) or q8 (8.570 GB) | generations; instruction edits with up to 4 references (server limit) | 4 | Apache-2.0 |
| SeedVR2-3B | `numz/SeedVR2_comfyUI`, only the 3B FP16 transformer and FP16 VAE (7.284 GB together) | prompt-free upscale through edits; aspect ratio preserved | 1, fixed | Apache-2.0 |
| Qwen-Image-Edit-2511 | `mflux-community/qwen-image-edit-2511-mflux-q4` (28.959 GB), or q8 (37.473 GB) | instruction edits with 1–3 references | 20 | Apache-2.0 |
| Ming-Image-0.1-Design | `inclusionAI/Ming-Image-0.1-Design` (52.883 GB original snapshot) | generations; RGBA; guidance | 12 | MIT |

The four new declarations are checked with real tiny random-weight transformers and upstream denoise loops on CPU.
Klein and SeedVR2 also passed real-weight direct/served PNG parity and fixed-seed checks at 512 px. Edit-2511 and Ming
await the downloads and real-weight measurements. Native families reserve measured transient workspace through
the memory ledger before drawing: an unmeasured family, reference count or larger side is refused with a `size:` answer,
never admitted with a zero-byte estimate. [The complete pinned catalog](MFLUX_MODELS.md) covers all 26 model directories and 58 variants
in mflux main, licences and agreements, exact published download bytes, estimated conversion sizes, steps and downloads.
An unlisted edit/reference/inpaint/control/upscale/transparency capability in that table is not offered by that family.

### The newly declared models

All four use the same native-call engine and `mflux_layer`; no family-specific engine was added. The existing Z-Image
and Qwen-Image-2.1 drivers get their classes, model configs, capabilities, sizes and defaults from the same declarations
in `arch/formats/picture_families.py`. Their default model calls and quantization choices stay the same.

| Model | Offered request fields | Refused by name |
|---|---|---|
| Klein 4B distilled | `prompt`, `size`, `seed`, `num_inference_steps`; `image` + up to 3 more `images` for editing | `negative_prompt`, guidance above 1, `mask`, `denoise_strength`, ControlNet, LoRA, transparent background, halfway previews, prompt enhancement, custom scheduler |
| SeedVR2-3B | edits: `image`, `size`, `seed`, `softness` (0–1, default 0); no prompt; size sets the shortest side and must preserve the source aspect ratio | nonempty `prompt`, steps other than 1, `denoise_strength`, further references, `mask`, guidance, negative prompt, ControlNet, LoRA, transparency, halfway previews, custom scheduler |
| Edit-2511 | edits: `prompt`, `image`, up to 2 further `images`, `size`, `seed`, steps, `guidance_scale` (default 2.5), `negative_prompt` | no-source text generation, `mask`, `denoise_strength`, `softness`, ControlNet, LoRA, transparency, halfway previews, prompt enhancement, custom scheduler |
| Ming | generations: `prompt`, `size`, `seed`, steps, `guidance_scale` (default 1), `background: transparent` | reference edits, `mask`, `negative_prompt`, `softness`, ControlNet, LoRA, halfway previews, prompt enhancement, custom scheduler |

All retain `n`, output format/compression and opt-in `embed_metadata`. `stream: true` on generations/edits can deliver a
final picture for the native families. They have no halfway-picture decoder: `partial_images` above 0 is accepted and
none are sent (OpenAI allows fewer than asked), and the progress stream sends the finished picture alone. Unknown fields are refused even if mflux's command line accepts them.
LoRA is refused for these new declarations until its mapping and cleanup have their own tests; upstream support alone
does not make it offered here. The full catalog distinguishes that from the two existing models' tested adapters.

For example, upscale a square input using JSON (multipart works too):

```json
{"model":"seedvr2-3b","image":"BASE64_IMAGE","size":"1024x1024","softness":0.4,"seed":7}
```

Send this to `/v1/images/edits`; omit `prompt` and `denoise_strength`. A rectangular input needs a matching rectangle.
The API's common dimension bounds remain 64–2048 px, in multiples of 64. Each native family's measured maximum side
can be smaller; its declaration and `/v1/models` descriptor give that limit. Edit-2511 and Ming are declared for
compatibility testing but drawing remains refused until their real-weight workspace is measured.

### Native workspace and chat waits

Klein and SeedVR2 are bounded to 2048 px per side. The memory ledger reserves the next measured
square output/reference envelope, adds 10%, and rounds up to MiB. A smaller rectangle uses the same envelope.
Klein references use the measured four-reference bound, each at upstream's maximum conditioning area of 1024² pixels;
small references receive that conservative reservation too. A larger or unmeasured request receives a `size:` error.

Measured on M5 Max with mflux 0.24, Klein's 4-bit checkpoint and SeedVR2's original 3B FP16 weights:

| Family / output | References | MLX peak, GB | Workspace above loaded weights/baseline, GB | First step, s | Later step, s | Decode and PNG, s |
|---|---|---:|---:|---:|---:|---:|
| Klein 512 | 0 | 5.785 | 1.177 | 0.250 | 0.203–0.205 | 0.244 |
| Klein 512 | 4 × 1024 px | 15.447 | 10.839 | 6.941 | 4.658–4.701 | 0.246 |
| Klein 1024 | 0 | 6.065 | 1.457 | 0.756 | 0.717–0.719 | 0.936 |
| Klein 1024 | 4 × 1024 px | 15.447 | 10.839 | 8.356 | 6.028–6.050 | 0.908 |
| Klein 2048 | 0 | 9.999 | 5.391 | 4.333 | 4.302–4.310 | 4.418 |
| Klein 2048 | 4 × 1024 px | 15.447 | 10.839 | 15.998 | 13.146–13.175 | 4.414 |
| SeedVR2 1024 | 1 × 512 px source | 10.027 | 2.742 | 1.335 | single step | 1.599 |
| SeedVR2 2048 | 1 × 1024 px source | 10.983 | 3.698 | 4.845 | single step | 6.827 |

GB here is decimal; the table gives raw measurements before the reservation's 10% spare. These are single-run
engine-thread holds from quiet GPU jobs. The first edit step includes reference conditioning; the final interval
includes native decode, image conversion and PNG encoding. Chat can run between those tasks and waits for the active
task to finish. These native families run each step and final decode as whole tasks within their measured size limit.
The declarations cite the measurement job for every memory point. SeedVR2 uses the larger transient above resident
active bytes or counted parameters, since its parameter traversal counts shared arrays more than once.

An independent Klein matrix at 1024 px output measured both reference count and reference size:

| Reference side | 1 reference workspace, GB | 2 references workspace, GB | 4 references workspace, GB |
|---|---:|---:|---:|
| 512 px | 2.262 | 2.049 | 3.007 |
| 1024 px | 5.693 | 7.442 | 10.839 |

The peaks are not a linear function of reference count or output area. Admission therefore uses the conservative
four-reference envelope for every edit, instead of extrapolating from this matrix. At 2048 px with four references,
a chat request can wait about 16 seconds for the first step, 13.2 seconds for a later step, or 4.4 seconds for decode;
SeedVR2's 2048 px decode holds the thread about 6.8 seconds. These are observed intervals, not latency guarantees.

mflux-save folders may have no root config. Keep a recognizable family name, or write a local `model_index.json` with
`{"yunshu_image_family":"flux2-klein-4b"}` (likewise `seedvr2-3b`, `qwen-image-edit-2511`, `ming-image-design`) when
renaming one. This selects an existing declaration; it does not change the weights. Klein 9B/base and other undeclared
FLUX/Qwen variants are refused instead of being loaded into Z-Image. Their folders are omitted from model lists with
the named reason `undeclared_picture`; reading their inventory cards does not log a parameter-reading traceback.

### Better sentences and Qwen halfway pictures

Qwen-Image-2.1 and its Turbo already contain mflux's prompt-rewriting text/vision encoder. `enhance_prompt: true` on
generations or edits asks that same loaded encoder to expand the sentence before drawing. No second language model is
loaded. An older saved encoder that lacks its generation head is refused by name and needs re-saving from the original weights. It costs an extra encoder generation, yielded token by token so chat can take turns and cancellation can stop it; mflux may fall back to the original if rewriting fails. It is off by
default, cannot be combined with `control_image`, and other engines refuse it by name. If metadata is requested, it
records both the actual expanded prompt and `original_prompt`.

For Qwen halfway pictures, use `stream: true, partial_images: 2` on `/v1/images/generations`, or `preview_interval: 4`
on `/v1/images/generations/stream`. Preview decoding runs in the engine task under the picture lock, keeps alpha when
requested, and leaves the final picture identical to a non-streaming run at the same seed. An interval of 0 emits
progress without preview decodes. Decode failures reach the stream reader; cancelling detaches the upstream callback.

Both reuse Qwen's loaded encoder and VAE and its step callbacks. Automatic masks still need a separate request contract and grounding tests; outpainting still needs
canvas/mask preparation and seam tests; depth maps need another checkpoint and its agreement. They remain unoffered.

`num_inference_steps` defaults to the engine's own (`default_steps`): 4 for Z-Image Turbo, 40 for Qwen-Image-2.1, 8 for its Turbo.

## Install

```bash
uv tool install --python 3.13 "yunshu[vision,imagegen]"   # or: pip install "yunshu[imagegen]"
yunshu install imagegen
```

The second command adds mflux 0.25.0, the picture models' code, without its requirements: the released mflux asks for an
older MLX than Yunshu runs, so a package extra cannot name it. Running it again changes nothing. From a source
checkout, `uv sync --extra imagegen` is enough.

An upgrade of Yunshu can remove what you added:

- `uv tool`: `uv tool upgrade` removes mflux. `yunshu doctor` says so; run `yunshu install imagegen` again.
- pip: `pip install -U yunshu` leaves mflux in place. `yunshu doctor` says when its version no longer fits.
- Homebrew: the formula's environment has its own pip. Add the extra with it, then run the command. `brew upgrade`
  builds a new environment without either, and `yunshu doctor` cannot know you had them, so run both lines again after
  every `brew upgrade`:

  ```bash
  "$(brew --prefix)"/opt/yunshu/libexec/bin/pip install "yunshu[imagegen]"
  yunshu install imagegen
  ```

## Z-Image-Turbo

The model code is mflux's ([install](#install)); Yunshu puts the server around it: one engine task per part of a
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
instruction editing. The model code is mflux's (`mflux.models.qwen21`, MIT; [install](#install)). Yunshu adds the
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
  and its weights are not on disk.
- **MiniMax H3 video**: feasibility only; a 15-second 2K clip is hours of compute on one M5 Max. The H3 licence
  excludes the US, EU, UK and South Korea.

<!-- BEGIN mflux-surface (written by scripts/dev/mflux_surface.py --doc) -->

## Every picture interface mflux has

What a person can ask of a picture model, and what happens when they ask. Read from the mflux that is installed
([install](#install)). The table is written by `python scripts/dev/mflux_surface.py --doc`, and a test
fails when an upgrade of mflux brings an option this table does not answer.

| what you can ask for | mflux calls it | with us |
|---|---|---|
| what to draw | `--prompt` | yes — `prompt` |
| the text read from a file | `--prompt-file` | no — the request carries the prompt; a server does not read a path a caller names |
| what to keep out of the picture | `--negative-prompt` | yes for Qwen-Image-2.1; Z-Image-Turbo runs without guidance and answers `400` |
| how strongly the text is followed | `--guidance`, `--image-guidance`, `--cfg-end`, `--uncond-skip-layers` | yes for Qwen-Image-2.1 as `guidance_scale`; Z-Image-Turbo answers `400` |
| how many passes (quality against time) | `--steps` | yes — `num_inference_steps`: Z-Image Turbo 4, Qwen-Image-2.1 40/Turbo 8, Klein 4, Edit-2511 20, Ming 12; SeedVR2 is fixed at 1 |
| the same picture again | `--seed` | yes — `seed` |
| several pictures at once | `--auto-seeds` | yes — `n`, up to 10 |
| the picture's width and height | `--height`, `--width`, `--output-resolution`, `--resolution` | yes — `size`; a side is at most 2048 px |
| the noise schedule | `--scheduler` | not yet — the model's own schedule |
| how far the result moves from a picture you send | `--image`, `--image-path`, `--image-strength`, `--input-image-path`, `--strength` | yes — `denoise_strength` on an edit (0 keeps your picture, 1 ignores it) |
| pictures an edit works from | `--image-paths`, `--reference-image` | yes for Qwen-Image-2.1 — up to 10 pictures on an edit |
| several pictures mixed, each with its own weight | `--redux-image-paths`, `--redux-image-strengths` | not yet |
| change only part of the picture | `--mask-path`, `--masked-image-path`, `--mask-image` | yes — `mask` on an edit; its transparent areas are painted anew |
| pick the area from words instead of drawing a mask | `--auto-mask` | not yet — you draw the mask yourself |
| carry the picture past its edges | its Python call | not yet |
| smooth the source before upscaling it | `--softness` | yes — `softness` on SeedVR2 edits, 0 to 1 (default 0); this is pre-downsampling, not outpainting |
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
| a model rewrites your text first | `--expand-prompt`, `--instruction`, `--enhance-prompt`, `--top-p`, `--temperature`, `--max-tokens`, `--instructions` | yes — `enhance_prompt: true` on Qwen-Image-2.1 (plain/Turbo), using its loaded encoder; opt-in, not with `control_image`; other models refuse it by name |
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
| read the model's layers from the SSD as it runs | `--ssd-stream`, `--stream-lora` | not yet |
| stop making pictures when the battery runs low | `--battery-percentage-stop-limit` | not yet |
| write the picture to a file you name | `--format`, `--dir`, `--output`, `--save-full-image` | no — the reply carries the picture (b64_json or url); a server does not write to a path a caller names |
| the settings saved inside the picture | `--config-from-metadata`, `--no-metadata` | yes — `embed_metadata` on a picture request, or `YUNSHU_IMAGE_METADATA`; off unless asked, because a prompt inside a file somebody shares is told to everybody |
| put the source back where an edit changed nothing | `--no-snapback` | not yet |
| pictures of the halfway steps | `--stepwise-image-output-dir` | yes for Z-Image and Qwen-Image-2.1 (plain/Turbo): `preview_interval` on the progress stream, or `stream` with `partial_images` on generations; other declared models send no halfway picture, only the finished one |
| mflux's own command-line tools | `--command`, `--fix`, `--print`, `--update`, `--check`, `--make-conf`, `--paths`, `--json`, `--hf-symlink`, `--config`, `--resume`, `--dry-run` | no — options of mflux's own commands (completions, checks, library, conversion, training) |
<!-- END mflux-surface -->
