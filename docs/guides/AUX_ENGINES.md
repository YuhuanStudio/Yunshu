# Engines beside the main model

Embedding, rerank, OCR, speech and picture engines share the Mac, and one GPU thread, with the main language model. Two settings decide how they share it. They change only these engines, never the main model's output.

## Let the main model keep decoding (`YUNSHU_AUX_SLICE_MS`, default 40)

All GPU work runs on one thread in the order it arrives. Without slicing, one 300 ms embedding batch holds the main model's decoding for 300 ms. With slicing, a call is split into small tasks queued one at a time, so at most one slice runs between two decode rounds. `0` runs every call as one task.

| Call | One slice is | Output |
|---|---|---|
| `/v1/embeddings`, `/v1/rerank`, `/v1/score` | as many items as fit in about 40 ms | identical |
| `/v1/audio/speech`, not streaming | Kokoro: one audio chunk (a sentence). Qwen3-TTS VoiceDesign and CustomVoice: about 40 ms of talker frames, then the vocoder | Qwen3-TTS audio is sample-identical for the same seed |
| `/v1/ocr` with GLM-OCR | preprocessing, vision tower blocks of about 40 ms, then prompt and decode rounds | text identical |
| `/v1/audio/transcriptions` with Whisper, Qwen3-ASR, Cohere Transcribe | features, encoder block by block, about 40 ms of decoded tokens, then the next window; word timestamps are their own step | transcript identical on a deterministic decode |
| image generation, variations, edits, inpaint, ControlNet | text encoder, one denoise step, VAE decode | a 1024 px step is about 2 s, so the gap is a step |

A client that disconnects stops the remaining slices.

Measured beside Qwen4 decode, the worst stall of the main model during one call, unsliced to sliced:

| Engine | Worst stall (ms) |
|---|---|
| Embedding | 283 to 44 (the main model kept 8 % of its decode speed unsliced, 50 % sliced) |
| GLM-OCR | 563 to 82 |
| Qwen3-ASR | 334 to 73 (the call alone takes 0.48 s instead of 0.32 s) |
| Qwen3-TTS | 2,000 to 137 |
| Kokoro | stays about 140 to 150 (one chunk) |

OCR under decode still takes about 4 times as long as alone, because its rounds alternate with the main model's.

Not covered by slicing, and run as one task: reference-audio cloning, streaming speech, batched chunks and `verbose` transcriptions.

For contributors: speech to text shares one path (`python/yunshu_engine/stt_steps.py`). Each model family supplies a generator that reproduces its upstream `generate` and yields at the same places (`asr_steps.py`, `whisper_steps.py`, `cohere_steps.py`). The Whisper generator is the installed upstream source rewritten by nine exact substitutions, and falls back to one task if one stops matching. Qwen3-TTS is sliced in `tts_steps.py`.

## Which speech-to-text model

The engine has no default speech-to-text model: the model id in the request decides.

| Need | Model |
|---|---|
| One of its 14 languages (Arabic, German, Greek, English, Spanish, French, Italian, Japanese, Korean, Dutch, Polish, Portuguese, Vietnamese, Chinese) | **Cohere Transcribe 2**: best or tied-best error rate, three times faster than Whisper large-v3, word timestamps and a language label |
| A small Mac or a voice loop | **Transcribe 2 Nano**: most of that accuracy at 0.9 GB and half the compute |
| Another language, or translation (`/v1/audio/translations` is Whisper only) | **Whisper large-v3** |
| Chinese only | Qwen3-ASR matches it, but is the slowest per second of audio |
| Smallest footprint | Whisper small |

Measured on an M5 Max on 2026-12-13 at the 40 ms slice: WER on LibriSpeech test-clean (first 100 utterances), CER on 100 FLEURS Mandarin utterances, one normaliser for all, language given. Real-time factor is with nothing else running. The stall columns are a 7 s and a 50 s clip posted back to back while one or two streams decode (c1 / c2), unsliced to sliced.

| model | size | WER en | CER zh | real-time factor | 7 s clip: worst stall c1 / c2 (ms) | 50 s clip: worst stall c1 / c2 (ms) | 50 s clip: Qwen4 kept c1 / c2 |
|---|---|---|---|---|---|---|---|
| Cohere Transcribe 2 | 2.15 B, 4.3 GB | 1.38 % | 6.60 % | 0.013 | 156 to 61 / 149 to 65 | 674 to 116 / 655 to 114 | 17 to 42 % / 15 to 39 % |
| Cohere Transcribe 2 Nano | 0.45 B, 0.9 GB | 1.59 % | 8.45 % | 0.006 | 89 to 59 / 151 to 110 | 387 to 116 / 386 to 116 | 26 to 49 % / 26 to 48 % |
| Whisper large-v3 | 1.5 B, 3.1 GB | 1.38 % | 8.11 % | 0.037 | 333 to 67 / 335 to 72 | 1,567 to 115 / 1,590 to 120 | 2 to 33 % / 2 to 31 % |
| Qwen3-ASR 1.7B | 4.1 GB | 1.75 % | 6.74 % | 0.035 | 314 to 83 / 315 to 83 | 1,881 to 116 / 1,870 to 114 | 2 to 30 % / 2 to 29 % |
| Whisper small | 0.24 B, 0.5 GB | 3.54 % | 13.19 % | 0.010 | 120 to 63 / 122 to 131 | 452 to 167 / 441 to 116 | 22 to 40 % / 22 to 42 % |


The 50 s cells of Whisper small come from a run the queue flagged as contended. The transcripts with slicing on equal those with it off for every utterance of both sets and for clips from 7 s to 331 s at `temperature=0`. The real-time factor does not change. With nothing else decoding, a sliced call through the server takes 1.0 to 1.9 times as long as an unsliced one.

### Language detection and fallback

- Cohere detects the language when `language` is not set. It reports a label only at 50 % probability or more, else `und`. A `language` the model does not have is a 400.
- Whisper without `temperature`, the default, uses the fallback schedule 0.0, 0.2, ... 1.0: a window that compresses badly (gzip ratio above 2.4) or has a low log-probability is decoded again by sampling. Each attempt takes its own random key from the request `seed` (form field, default 0), so the same clip and settings give the same transcript, sliced or not. A different `seed` may give a different one.

## Run an engine off the GPU (`YUNSHU_AUX_PLACEMENT`, off by default)

The value is `modality=device` pairs, such as `ocr=ane,rerank=ane`. Modalities are `ocr`, `asr`, `tts`, `embedding`, `rerank` and `image`; devices are `gpu`, `ane` (Neural Engine) and `cpu`. `ane` and `cpu` use their own thread and never queue behind the main model. Only engines with a non-MLX backend accept them. Anything else is logged as `aux_placement ... unavailable=<reason>` and stays on `gpu`.

| Modality | Backend | What it is |
|---|---|---|
| `rerank` | `ane` | bge-reranker and Qwen3-Reranker on native Neural Engine programs; fp16, lossy |
| `embedding` | `ane` | BERT / XLM-R sentence encoders and Qwen3-Embedding on the same; fp16, lossy |
| `ocr` | `ane`, `cpu` | Apple Vision text recognition instead of the GLM-OCR checkpoint, which is not loaded |

The Neural Engine is driven by the native runtime only, never by Core ML. See [native Neural Engine runtime](ANE_NATIVE.md).

**Apple Vision OCR** is a different model: plain text only (formula and table tasks are refused), no layout. `ocr=cpu` sets `usesCPUOnly`; `ocr=ane` lets Vision choose. On an M5 Max a 1080p screenshot takes 106 ms either way (character error rate 0.0006), so Vision's text recognition runs on the CPU there. It causes a 36 ms worst stall, against 543 ms for GLM-OCR on the GPU. It needs `swiftc`; a small helper is compiled once into `~/.yunshu/cache/vision_ocr`.
