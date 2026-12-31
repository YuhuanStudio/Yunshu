# Historical guide snapshot

Retained from `dca4e7974` during consolidation. This is a preservation record, not current configuration guidance. Read the [maintained guide](../../../frontend/docs/guides/multimodal.mdx).

# Multimodal and retrieval endpoints


> Console docs: the maintained, translated version of this page is `/docs/guides/multimodal` (source `frontend/docs/guides/multimodal.mdx`). This file stays as the repository-side reference read by tooling.
Optional extras install the dependencies (`pip install 'yunshu[audio]'`, `[vision]`, `[generation]`,
`[embeddings]`, `[omni]`; `[audio-ja]` adds Japanese speech with Kokoro, about 250 MB of dictionary). Each route needs a model that supports it; `/v1/models` says which. Coverage and
verification status per route: [API surface](../../guides/API_SURFACE.md). Request shapes: [API reference](../../API.md).

| Capability | Route | Extra | Notes |
|---|---|---|---|
| Images, audio and video as chat input | `/v1/chat/completions`, `/v1/responses`, `/v1/messages` | none (mlx-vlm models) | media enters the prefix-cache key |
| Qwen3-Omni speech-to-speech | `POST /v1/omni/speech/stream`, [example](../../../examples/talk.py) | `omni` | text and audio out; optional `image_path`, `audio_path`, `video_path` input |
| Realtime voice | `WS /v1/realtime` (`/realtime`) | `audio` | server VAD, barge-in, native omni speech or an ASR, LLM, TTS cascade; ephemeral keys via `POST /v1/realtime/client_secrets`; optional WebRTC (`yunshu[webrtc]`) |
| Speech to text | `/v1/audio/transcriptions`, `/v1/audio/translations` | `audio` | Whisper, Qwen3-ASR, Cohere Transcribe 2 / Nano; translation needs a Whisper model; long clips run in slices ([Auxiliary engines](../../guides/AUX_ENGINES.md)) |
| Text to speech | `/v1/audio/speech`, `GET /v1/audio/voices`, `POST /v1/audio/voices/preview` | `audio` | each voice listed with its language and description and heard before use; local voice enrollment from audio samples for reference-audio models |
| OCR | `POST /v1/ocr` (GLM-OCR) | `vision` | `yunshu ocr`; also in the console |
| Image generation, editing, variations | `/v1/images/generations`, `/edits`, `/variations` | `generation` | `yunshu image`, `image-edit`, `image-variations` |
| Embeddings | `POST /v1/embeddings` | `embeddings` | text and, for supported models, image, audio and video ([example](../../../examples/multimodal_embeddings.py)) |
| Rerank, score, classify, pooling | `/v1/rerank`, `/v1/score`, `/v1/classify`, `/v1/pooling` | `embeddings` | cross-encoder rerank and trained classification heads, vLLM semantics |
| Typed decisions | `/v1/decisions`, `/v1/systemone` | none | [guide](../../guides/DECISIONS.md) |

## BGE-M3 sparse and multi-vector retrieval

An encoder checkpoint with `sparse_linear.pt` / `colbert_linear.pt` can serve BGE-M3's
token tasks at `POST /pooling` (also `/v1/pooling`). Separate `sparse_linear.safetensors`
and `colbert_linear.safetensors` files are also accepted, with `weight` / `bias` keys
(optionally prefixed by the head name). Safetensors take precedence; `.pt` requires
PyTorch and is read on the CPU with `weights_only=True`. Heads must match the encoder's
hidden width. Missing heads produce a 400 naming `sparse_linear` or `colbert_linear`.

For example, send this JSON to `POST /pooling`:

```json
{"model": "bge-m3", "input": ["A cat on a windowsill."], "task": "token_embed", "encoding_format": "float"}
```

The vLLM response envelope contains `object: "list"`, `model`, `id`, `created`, `usage`
and `data: [{"object": "pooling", "index": 0, "data": [[...], ...]}]`.
`token_embed` returns L2-normalized ColBERT vectors, one per token after removing the
leading BOS; the trailing EOS vector is retained, matching vLLM's BgeM3 pooler.
Set `task` to `token_classify` to get a flat list of nonnegative sparse scores in
`data[0].data`, with leading BOS and trailing EOS removed. Repeated token IDs retain
their separate scores on this API: a lexical dictionary takes the maximum positive
score per token ID, without the tokenizer's special IDs. This is the ordinary vLLM task format, rather than
the separate FlagEmbedding plugin's sparse dictionary envelope.

Token tasks accept at most 32 nonempty texts of 8,192 characters each (`token_embed`: 32,768 in all) and float encoding.
Inputs are truncated to the encoder/tokenizer limit and any shorter sentence-transformers
`max_seq_length`; usage counts the admitted tokens, including BOS/EOS. Token IDs as input,
base64 token outputs and the `plugin` task are not supported. `/v1/embeddings` continues
to return dense sentence vectors. CPU tests use an invented tiny XLM-R checkpoint and
NumPy projection references (`tests/unit/test_bge_m3_pooling.py`); no pretrained BGE-M3
quality or performance claim is made.

## Media input per family

The input a chat request may carry depends on the family's processor, not on the serving layer. Read from the code
(`batch_runner.prepare_media`, `omni_engine`, `arch/generic` single-image declarations) and the path matrix:

| Family | Image | Video | Audio in | Notes |
|---|---|---|---|---|
| Qwen3.5 family and Flash-Next (`qwen3_5`, `qwen3_6`, `qwen3_5_moe`, `qwen4_exp`) | yes | yes | no: refused with 400 (no audio encoder upstream) | media rows ride the same packed layer, drafting and prefix cache as text; the vision tower stays unloaded until the first image request under a memory ceiling |
| Gemma 4 | yes | yes (frames) | yes | generic layer; media enters the prefix-cache key |
| Qwen3-Omni | yes | yes | yes | the Thinker is a generic-layer row; speech out through `/v1/omni/speech/stream` and Realtime; the Talker runs on the MLX thread |
| Other mlx-vlm families | what the model's processor takes (receipts: LFM2-VL, Nemotron-3-Nano-Omni pass the image check) | frames as images unless the processor takes whole videos | only where the model has an audio encoder | single-image processors (`glm_ocr`, `phi3_v`, `florence2`, `moondream`) keep the first image |
| OCR (`GLM-OCR`) | one image per call | no | no | `OCREngine` is a served Engine, so its image prompts take the prefix cache |

Every media-capable path is a driver row, so tools, constrained decoding, cancel and concurrency work as for text. A
per-request LoRA adapter is rejected on VLM rows. The status of each feature per modality (generated from
`python/yunshu_engine/path_matrix.json` by `scripts/gen_model_docs.py`; the Qwen3.5-family columns for image / video / audio,
the Qwen3-Omni Thinker for omni speech, the OCR engine for OCR):

<!-- BEGIN model-table:modality -->
| feature | image | video | audio in | omni speech | OCR |
|---|---|---|---|---|---|
| image / audio / video input (`media_input`) | engaged | engaged | na | engaged | partial |
| prefix cache (APC) (`apc_prefix_cache`) | engaged | engaged | na | partial | engaged |
| KV precision option (int8 / quantized) (`kv_precision`) | engaged | engaged | na | engaged | engaged |
| MoE expert streaming (`expert_stream`) | partial | partial | na | engaged | na |
| per-request LoRA (`lora_adapters`) | missing | missing | na | na | na |
<!-- END model-table:modality -->

## Video input

A `video_url` / video file part of a chat request is decoded on a worker thread (not the MLX thread, so decode rows
are not stalled) and sampled with mlx-vlm's own rule: the request, then the processor's declared fps and frame
limits, then the library defaults. A model whose processor takes whole videos (the Qwen3-VL family) receives
`pixel_values_videos` with per-group timestamps; any other model receives the sampled frames as images. A request
that carries both images and a video keeps the video as frame images. Three settings bound it:

| Setting | Default | Effect |
|---|---|---|
| `YUNSHU_VIDEO_FPS` | `0` | Frames per second sampled. 0 = the processor's own rate (Qwen3-VL: 2). |
| `YUNSHU_VIDEO_MAX_FRAMES` | `0` | Most frames per video. 0 = the processor's own limit (Qwen3-VL: 768). More frames mean more prompt tokens and a longer prefill. |
| `YUNSHU_VIDEO_DECODE_MB` | `512` | Memory bound of one decoded video in MiB of 8-bit RGB frames; the sampled frame count is cut so the clip fits (1080p: about 85 frames). |

`YUNSHU_MEDIA_MAX_VIDEO_BYTES` (100 MiB) and `YUNSHU_MEDIA_MAX_IMAGE_BYTES` (25 MiB) cap what a request may
reference by URL. [Configuration](../../CONFIGURATION.md) lists them all.

## Examples

```bash
yunshu speak "Hello from Yunshu" -o hello.wav     # needs a TTS model served
yunshu transcribe hello.wav                       # needs an ASR model
yunshu ocr page.png
yunshu embed "a sentence"
yunshu rerank "query" "doc one" "doc two" --top-n 1
```

## Limits

- Speech, ASR, TTS, image generation and OCR are supported capabilities, not the tuned path; features
  differ per checkpoint and are verified per model (see [model support](../../guides/MODEL_SUPPORT.md)).
- Prefix reuse with media depends on the cache plan: a family whose caches restore exactly (sliding-window ones included)
  gets the prefix cache, with the image pixels or audio features in the key; `apc_media_hit_equals_cold` passes on Qwen3.5-9B,
  Qwen3.8-27B and Gemma 4 receipts. A family whose cache plan cannot restore runs without it. See [KV cache](../../guides/KV_CACHE_MATRIX.md).
- Qwen3-Omni repeated-image APC has scoped hit/miss parity receipts; combined image+audio cache reuse remains unverified. See [model support](../../guides/MODEL_SUPPORT.md).

## Memory of the media models

These are the sizes of the weights, not measured peaks. Activations and caches come on top, and grow with resolution and length. The fit check (`yunshu pull`, `yunshu doctor -m <model>`, the model page in the console) judges a model against this Mac before it is loaded.

| Model | Weights in memory | Note |
|---|---|---|
| Qwen-Image-2.1 | 31 GB (bf16, on disk) | see [image guide](../../guides/IMAGE.md) |
| MiniMax-H3 video, text-encoder phase | about 30 GB | released before the next phase |
| MiniMax-H3 video, denoising phase | about 20.5 GB plus activations | a 5 s 768x448 clip is about 14k tokens |
| MiniMax-H3 video, decoders | about 5 GB (video), 0.6 GB (audio) | one at a time |

Only one video runs at a time. See the [video guide](../../guides/VIDEO.md).
