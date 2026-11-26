# Multimodal and retrieval endpoints


> Console docs: the maintained, translated version of this page is `/docs/guides/multimodal` (source `frontend/docs/guides/multimodal.mdx`). This file stays as the repository-side reference read by tooling.
Optional extras install the dependencies (`pip install 'yunshu[audio]'`, `[vision]`, `[generation]`,
`[embeddings]`, `[omni]`). Each route needs a model that supports it; `/v1/models` says which. Coverage and
verification status per route: [API surface](API_SURFACE.md). Request shapes: [API reference](../API.md).

| Capability | Route | Extra | Notes |
|---|---|---|---|
| Images, audio and video as chat input | `/v1/chat/completions`, `/v1/responses`, `/v1/messages` | none (mlx-vlm models) | media enters the prefix-cache key |
| Qwen3-Omni speech-to-speech | `POST /v1/omni/speech/stream`, [example](../../examples/talk.py) | `omni` | text and audio out; optional `image_path`, `audio_path`, `video_path` input |
| Realtime voice | `WS /v1/realtime` (`/realtime`) | `audio` | server VAD, barge-in, native omni speech or an ASR, LLM, TTS cascade; ephemeral keys via `POST /v1/realtime/client_secrets`; optional WebRTC (`yunshu[webrtc]`) |
| Speech to text | `/v1/audio/transcriptions`, `/v1/audio/translations` | `audio` | translation needs a Whisper model |
| Text to speech | `/v1/audio/speech`, `GET /v1/audio/voices` | `audio` | local voice enrollment from audio samples for reference-audio models |
| OCR | `POST /v1/ocr` (GLM-OCR) | `vision` | `yunshu ocr`; also in the console |
| Image generation, editing, variations | `/v1/images/generations`, `/edits`, `/variations` | `generation` | `yunshu image`, `image-edit`, `image-variations` |
| Embeddings | `POST /v1/embeddings` | `embeddings` | text and, for supported models, image, audio and video ([example](../../examples/multimodal_embeddings.py)) |
| Rerank, score, classify, pooling | `/v1/rerank`, `/v1/score`, `/v1/classify`, `/v1/pooling` | `embeddings` | cross-encoder rerank and trained classification heads, vLLM semantics |
| Typed decisions | `/v1/decisions`, `/v1/systemone` | none | [guide](DECISIONS.md) |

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
reference by URL. [Configuration](../CONFIGURATION.md) lists them all.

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
  differ per checkpoint and are verified per model (see [model support](MODEL_SUPPORT.md)).
- Realtime transcription-only session configuration is echoed but not executed as a transcription-only session.
- Prefix reuse depends on the cache layout. Gemma 4 has scoped exact-window restore receipts; see [model support](MODEL_SUPPORT.md). Do not infer support for every rotating-cache model.
- Qwen3-Omni repeated-image APC has scoped hit/miss parity receipts; combined image+audio cache reuse remains unverified. See [model support](MODEL_SUPPORT.md).
