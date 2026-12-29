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
| `/v1/audio/transcriptions` with Whisper, Qwen3-ASR, Cohere Transcribe 2 / Nano | the audio and its features, the audio encoder block by block, about 40 ms of decoded tokens at a time, then the next window (Whisper 30 s, Cohere 35 s); word timestamps are their own step | transcript identical on a deterministic decode |
| `/v1/images/generations`, variations, edits, inpaint, ControlNet | the text encoder, one denoise step, the VAE decode | a 1024 px step is about 2 s: the gap is a step, not 40 ms |

A client that disconnects stops the remaining slices (the embedding, rerank and Gemini embedding routes guard the request; the image and
speech paths stop before the next step). `0` runs every call as one task (the behaviour before steps were split). Speech to text is one shared path (`stt_steps.py`): a model family ships one generator that reproduces its upstream `generate` and yields at the same places (features, one yield per encoder slice, one every `YUNSHU_AUX_SLICE_MS` of decoded tokens, between windows), and `ASREngine` drives whichever family matches the loaded model one engine task per step, without naming it. Implemented: Qwen3-ASR (`asr_steps.py`), Whisper (`whisper_steps.py`: the installed `generate` / `DecodingTask` source rewritten into generators by nine exact substitutions, so it follows upstream and falls back to one `generate` task if a substitution stops matching) and Cohere Transcribe 2 / Nano (`cohere_steps.py`). Families with an encoder pass and a token loop fit the same shape (GLM-ASR, Voxtral, Granite Speech, Qwen2-Audio, Moonshine); CTC / transducer families (Parakeet, Canary, SenseVoice) need only a per-chunk yield and are not served yet. A call a generator does not cover (batched chunks, streaming, `verbose`) stays one task. A Whisper call with no `temperature` runs the library's fallback schedule `(0.0, 0.2, ... 1.0)`: a window whose text compresses badly (repeated sentences, gzip ratio above 2.4) or scores a low log-probability is decoded again at the next temperature by sampling. Each decode attempt samples from its own key, derived from the request `seed` (form field, default 0) and the attempt's number, never from the process-wide random state that other engines on the MLX thread use between two slices: the same clip with the same settings gives the same transcript, sliced or not, with or without other work running. A different `seed` may give a different one. Qwen3-TTS is sliced by its own generator (`tts_steps.py`); reference-audio cloning and streaming stay one task.
Measured beside Qwen4 decode (worst stall of the main model during the call, unsliced to sliced): GLM-OCR 563 to 82 ms, Qwen3-ASR 334 to 73 ms, Qwen3-TTS 2,000 to 137 ms (Kokoro stays at about 140-150 ms: one chunk; Whisper and Cohere Transcribe are in the table below, measured later). Aux latency is unchanged for OCR and TTS; Qwen3-ASR alone goes from 0.32 to 0.48 s. OCR under decode still takes about 4x its alone time because its decode rounds alternate with the main model's. Measured (embedding beside Qwen4 decode): the main model kept 8% of its decode speed during a call and stalled up to 283 ms; sliced, it
kept 50% with a 44 ms worst stall, the same vectors.

## Which speech-to-text model

Measured on an M5 Max, 2026-12-13, with the slice at its default of 40 ms (each slice is 40 ms of the call's own work; the clock restarts when the call resumes, the same rule for every model). Accuracy: LibriSpeech test-clean (the first 100 utterances) as WER and FLEURS Mandarin test (100 utterances) as CER, one normaliser for every model (Whisper's English normaliser; simplified characters, no punctuation), the language given. Speed: real-time factor with nothing else running (the model's own call, 100 utterances). Beside Qwen4 decode: a 7 s and a 50 s clip posted back to back while one or two streams decode, the worst stall of the main model and the share of its decode speed it kept (unsliced to sliced).

| model | size | WER en | CER zh | real-time factor | 7 s clip: worst stall c1 / c2 (ms) | 50 s clip: worst stall c1 / c2 (ms) | 50 s clip: Qwen4 kept c1 / c2 |
|---|---|---|---|---|---|---|---|
| Cohere Transcribe 2 | 2.15 B, 4.3 GB | 1.38 % | 6.60 % | 0.013 | 156 to 61 / 149 to 65 | 674 to 116 / 655 to 114 | 17 to 42 % / 15 to 39 % |
| Cohere Transcribe 2 Nano | 0.45 B, 0.9 GB | 1.59 % | 8.45 % | 0.006 | 89 to 59 / 151 to 110 | 387 to 116 / 386 to 116 | 26 to 49 % / 26 to 48 % |
| Whisper large-v3 | 1.5 B, 3.1 GB | 1.38 % | 8.11 % | 0.037 | 333 to 67 / 335 to 72 | 1,567 to 115 / 1,590 to 120 | 2 to 33 % / 2 to 31 % |
| Qwen3-ASR 1.7B | 4.1 GB | 1.75 % | 6.74 % | 0.035 | 314 to 83 / 315 to 83 | 1,881 to 116 / 1,870 to 114 | 2 to 30 % / 2 to 29 % |
| Whisper small | 0.24 B, 0.5 GB | 3.54 % | 13.19 % | 0.010 | 120 to 63 / 122 to 131 | 452 to 167 / 441 to 116 | 22 to 40 % / 22 to 42 % |

(Whisper small's 50 s cells come from a run the queue flagged as contended by another job's swap; the other cells are from quiet runs.) The transcript with the slice on equals the one with it off for every utterance of both sets (1,000 of 1,000 transcripts) and for 7 s to 331 s clips (a 5.5 minute LibriSpeech concatenation included), on a deterministic decode (`temperature=0`). The real-time factor is the same sliced or not (a 331 s clip: Whisper large-v3 11.8 s unsliced, 12.0 s sliced). The longest single task of a 331 s clip fell from 11.8 s (Whisper large-v3), 11.3 s (Qwen3-ASR) and 3.0 s (Transcribe 2) to 68, 303 and 42 ms. What is left of the Qwen3-ASR figure is its prompt prefill, which runs inside the upstream `generate_step` before it yields; the 50 s clips' stall of 95-120 ms is the first task of every model there (the clip is a 24 kHz WAV that is decoded and resampled to 16 kHz; the 16 kHz 331 s clip's first task is 41 ms). Called through the server with nothing else decoding, a sliced call takes 1.0-1.9x as long as an unsliced one (each step is its own engine task; in-process the wall time is the same); beside decode it takes about as long as it does alone.

By these numbers: **Cohere Transcribe 2** is the default to reach for in its 14 languages (Arabic, German, Greek, English, Spanish, French, Italian, Japanese, Korean, Dutch, Polish, Portuguese, Vietnamese, Chinese): the best or tied-best error rate on both sets, three times faster than Whisper large-v3, word timestamps and a language label. **Transcribe 2 Nano** keeps most of that accuracy at 0.9 GB and half the compute (the one for a small Mac or a voice loop). **Whisper large-v3** stays the choice for a language outside those 14 and for translation (`/v1/audio/translations` is Whisper-only). Qwen3-ASR matches it on Chinese and is the slowest per second of audio; Whisper small is for the smallest footprint only. The engine has no built-in default ASR model: the model id in the request decides.

Cohere language detection (`language` unset): on the 28 sample clips of the two model repositories (2 per language) the label is right 28 of 28 for both checkpoints, the transcript with and without the language given is the same in 26 of 28 (2B) and 27 of 28 (Nano), and equals the reference implementation's in 26 and 27 of 28 (the differences are a comma or a digit). Word times differ from the reference by 0.09 s (Nano) and 0.4 s (2B) at most. The model prints no label itself: the label is the best of the 14 language tokens at the language slot of the prompt, reported only at 50 % probability or more, else the field stays `und`. A `language` the model does not have is a 400.

Whisper without `temperature` (the served default) keeps the fallback schedule, because it rescues repetition and hallucination: the 7-times-repeated sentence clip compresses at 3.6-4.5 (limit 2.4), so its windows fall back to sampling at up to temperature 1.0, and whisper-large-v3 on the 331 s LibriSpeech clip falls back too (average log-probability down to -3.6). Upstream draws that sampling from the global random stream, so repeats of the same call gave different transcripts; with the per-call seeded key above they are identical (the 331 s clip, unsliced, sliced, sliced after the global state was disturbed, and sliced with a Qwen4 stream decoding). The table above is `temperature=0`.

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
