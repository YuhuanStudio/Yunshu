# Non-LLM engines beside the main model

Embedding, rerank, OCR, speech and image engines share one machine, and one MLX thread, with the main LLM. Two settings decide how they
share it. Both are options of the aux engines only: the main LLM's own output is never touched.

## Slicing: `YUNSHU_AUX_SLICE_MS` (default 40)

One MLX thread serves the main LLM's decode rounds and every aux call in submission order, so a single 300 ms embedding batch holds
decode for 300 ms. With slicing on, an aux call is split into separate tasks queued one at a time, so at most one slice runs between
two decode rounds:

| call | one slice is | notes |
|---|---|---|
| `/v1/embeddings`, `/v1/rerank`, `/v1/score` | as many items as fit about 40 ms (measured per item) | outputs identical |
| speech synthesis (`/v1/audio/speech`, not streaming) | Kokoro: one audio chunk (a sentence). Qwen3-TTS VoiceDesign / CustomVoice: about 40 ms of talker frames, then the vocoder decode | streaming already worked per chunk; Qwen3-TTS audio is sample-identical (seeded) |
| `/v1/ocr` with GLM-OCR | the image preprocessing, the vision tower in slices of about 40 ms of blocks, then the prompt and decode rounds | text identical (CER 0); the vision tower was one 456 ms task |
| `/v1/audio/transcriptions` with Qwen3-ASR | the audio encoder, the input embeddings, about 40 ms of decoded tokens at a time | transcript identical |
| `/v1/images/generations`, variations, edits, inpaint, ControlNet | the text encoder, one denoise step, the VAE decode | a 1024 px step is about 2 s: the gap is a step, not 40 ms |

A client that disconnects stops the remaining slices (the embedding, rerank and Gemini embedding routes guard the request; the image and
speech paths stop before the next step). `0` runs every call as one task (the pre-SPEC-28 behaviour). Whisper is not sliced: its seek
loop (mlx-audio's Whisper `generate`) carries decoder conditioning between its 30 s windows and has no yield point, so a call stays one task (about 90 ms for a 10 s clip; a long clip holds the thread for its whole decode). Qwen3-ASR and Qwen3-TTS are sliced by generators that reproduce the upstream call path (`asr_steps.py`, `tts_steps.py`); a call they do not cover (batched chunks, streaming, reference-audio cloning) stays one task.
Measured beside Qwen4 decode (worst stall of the main model during the call, unsliced to sliced): GLM-OCR 563 to 82 ms, Qwen3-ASR 334 to 73 ms, Qwen3-TTS 2,000 to 137 ms (Kokoro and Whisper stay at about 140-150 ms: one chunk or one window). Aux latency is unchanged for OCR and TTS; Qwen3-ASR alone goes from 0.32 to 0.48 s. OCR under decode still takes about 4x its alone time because its decode rounds alternate with the main model's. Measured (embedding beside Qwen4 decode): the main model kept 8% of its decode speed during a call and stalled up to 283 ms; sliced, it
kept 50% with a 44 ms worst stall, the same vectors.

## Placement: `YUNSHU_AUX_PLACEMENT` (off)

`modality=device` pairs (modalities `ocr`, `asr`, `tts`, `embedding`, `rerank`, `image`; devices `gpu`, `ane`, `cpu`). `ane` and `cpu`
run on a dedicated worker thread that never queues on the MLX thread, and only an engine with a backend that is not MLX honours them;
any other request is logged as `aux_placement ... unavailable=<reason>` and the engine stays on `gpu`. What honours what:

| modality | `ane` / `cpu` backend | what it is |
|---|---|---|
| `rerank` | `ane` | bge-reranker (XLM-R) and Qwen3-Reranker on the native ANE programs ([native ANE](ANE_NATIVE.md)); fp16, lossy |
| `embedding` | `ane` | BERT / XLM-R sentence encoders and Qwen3-Embedding on the native ANE programs; fp16, lossy |
| `ocr` | `ane`, `cpu` | Apple Vision text recognition instead of the GLM-OCR checkpoint (the checkpoint is not loaded) |

Never Core ML: the Neural Engine is driven by the native runtime only (user decision 2026-10-25).

### Apple Vision OCR

A different model from the GLM-OCR checkpoint: plain text only (formula and table tasks are refused, not silently downgraded), no layout.
`ocr=ane` lets Vision pick its compute unit, `ocr=cpu` sets `usesCPUOnly`. Vision lists the Neural Engine, the GPU and the CPU for text
recognition on an M5 Max, yet a 1080p screenshot takes the same 106 ms either way (character error rate 0.0006 on the 1,595-character
screenshot of the coexistence study): in this configuration Vision's text recognition runs on the CPU, so `ane` means "Vision's choice".
Its call costs the main model a 36 ms worst stall (against 543 ms for GLM-OCR on the GPU). Needs macOS with `swiftc` (the small helper
is compiled once into `~/.yunshu/cache/vision_ocr`).
