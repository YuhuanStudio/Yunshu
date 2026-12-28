# Video generation (MiniMax H3)

Yunshu serves **MiniMax-H3**, a joint text-to-video **and stereo audio** model (33B DiT, 24 fps, 32 kHz), on the OpenAI
Videos API shape: create a video, poll it, download the MP4 (H.264 + AAC). Text-to-video is served; first/last-frame,
reference-to-video and the 2K regeneration stage are not (see "Not served").

**The upstream shape has an end date.** OpenAI's Videos API is scheduled to shut down on **2026-09-24**, with no
one-to-one replacement named (its deprecations page). Yunshu serves this shape anyway: it is local, it is the shape
clients already speak, and nothing here depends on OpenAI hosting it.

## Licence: read this before you serve it

The weights are under the **MiniMax H3 Community License Agreement** (release 2026-08-02), not an open-source licence:

- **Territory.** Worldwide **excluding the European Union, the United Kingdom, the Republic of Korea and the United
  States**. Using the model or its outputs outside the territory is not authorised (V.4). Taiwan is inside it.
- **Revenue.** A commercial product above **US$20 million yearly revenue** needs MiniMax's written authorisation (IV.1).
- **Display.** A commercial product or service must prominently show "MiniMax H3" in its UI (IV.2).
- **Operators.** If you give anyone access (an API, a hosted service) you must bind every user to terms at least as
  protective as the Acceptable Use Policy (V.2), keep **reasonable technical and organisational safeguards** against
  prohibited outputs and a way to report violations (V.5), and ship the licence and the NOTICE line "MiniMax H3 is licensed
  under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved." with any redistribution
  (III). Yunshu ships **no content filter**: V.5 is yours to meet.
- **No training on outputs.** You may not use the model or its outputs to improve another AI model (V.3).
- The text encoder is Qwen3-VL-32B (Apache-2.0). The community Turbo LoRA is Apache-2.0.

The code that runs the model in `python/yunshu_engine/h3/` is derived from huggingface/diffusers and PipeNetwork/minimax-h3-mlx
(both Apache-2.0; see `THIRD_PARTY_NOTICES.md`). `appautomaton/mlx-h3` has no licence file, so none of its code is used.

## Weights

One directory (the layout of `appautomaton/minimax-h3-base-8bit-mlx`, which is the official checkpoint quantized to 8 bit,
group size 32, with the VAEs and tokenizer unmodified):

```
H3/
├── mlx-8bit/dit_fl2va_a8g32.safetensors      37.3 GB   DiT (text-to-video uses this one)
├── mlx-8bit/te_qwen3vl_a8g32.safetensors     29.8 GB   Qwen3-VL-32B, 50 layers (+ vision tower, unused here)
├── bf16/vae/minimax_h3_video_vae_fp16.safetensors   5.2 GB
├── bf16/vae/minimax_h3_audio_vae_fp32.safetensors   0.6 GB
├── tokenizer/tokenizer.json
└── adapters/minimax-h3-turbo/minimax_h3_turbo_v4_step600_ema.safetensors   0.78 GB   (optional, `turbo`)
```

```bash
hf download appautomaton/minimax-h3-base-8bit-mlx --local-dir H3 \
  mlx-8bit/dit_fl2va_a8g32.safetensors mlx-8bit/te_qwen3vl_a8g32.safetensors \
  bf16/vae/minimax_h3_video_vae_fp16.safetensors bf16/vae/minimax_h3_audio_vae_fp32.safetensors tokenizer/tokenizer.json
hf download larryvrh/MiniMax-H3-Turbo-Lora minimax_h3_turbo_v4_step600_ema.safetensors --local-dir H3/adapters/minimax-h3-turbo
yunshu serve -m H3          # the directory is recognised as a video model
```

## API

```bash
curl localhost:8000/v1/videos -H 'content-type: application/json' -d '{
  "model": "MiniMax-H3", "prompt": "A red fox walks through fresh snow in a pine forest, footsteps crunching.",
  "seconds": "5", "size": "768x448", "seed": 42}'
# -> {"id": "video_…", "object": "video", "status": "queued", "progress": 0, "seconds": "5", "size": "768x448", …}
curl localhost:8000/v1/videos/video_…            # status: queued -> in_progress (progress 0-100) -> completed | failed
curl localhost:8000/v1/videos/video_…/content -o fox.mp4
curl -X DELETE localhost:8000/v1/videos/video_…  # cancels a running job at the next step boundary, then deletes it
```

| Field | |
|---|---|
| `prompt` | required. H3 was trained on long structured prompts (shots, timestamps, sound); a one-line prompt works but is plainer. |
| `seconds` | 5 to 15 (the trained range); rounded up to the next legal clip (`17 n + 5` frames at 24 fps: 10 s -> 243 frames = 10.125 s). |
| `size` | `WxH`, multiples of 32, at most 768 x 1344 pixels (default `768x448`). |
| `seed` | int; random when omitted. |
| `num_inference_steps` | denoise evaluations, 1-100 (default 50, the reference's; one DiT evaluation per step, the guidance is distilled into the weights). |
| `turbo` | `true` = the Turbo LoRA: 4-8 steps (default 6), roughly 8x fewer evaluations, a community early preview with lower fidelity. Not yet matched to the reference: our Turbo clip differs from mlx-h3's on the same seed (about 13 dB PSNR), so treat it as an approximation until the LoRA attach / audio slope difference is found. |

One video runs at a time (a clip holds up to 30 GB of weights in one phase); later ones wait `queued`. `input_reference`
(image-to-video) and `POST /v1/videos/{id}/remix` answer **501** with the reason. Finished videos are kept (20 at most) under
the media directory and are lost on restart. `POST /v1/cancel {"request_id": "video_…"}` also stops a running job.

## How it runs

**Phase-scoped residency.** Only one large model is resident at a time:
text encoder (30 GB) -> released -> DiT (the 13.8 GB of per-block AdaLN weights are not kept: they only read the timestep
embedding, so every step's modulation is computed once in a single batch and the weights are dropped; 20.5 GB remain) ->
released -> video VAE (5 GB) -> released -> audio VAE (0.6 GB) -> MP4 mux. Between requests the engine holds nothing but the
tokenizer. A request's peak is the larger of the text-encoder phase and the DiT phase plus the packed-sequence activations
(`peak_bytes_estimate`; a 5 s 768x448 clip is ~14k tokens).

**The main LLM keeps decoding.** The request is one generator; every `yield` is a place where a decode round of the main
model may run (`YUNSHU_AUX_SLICE_MS`, the same mechanism as image generation): after each group of weight reads, after the
text encoder, after every DiT block, after each denoise step. Cancelling closes the generator, which stops it at the next
of those points. A single DiT block at 768x448 x 5 s is a few hundred milliseconds, so decode rounds of a beside-running LLM
are delayed by about that, not by the 10-90 s a whole step takes.

## Not served

First/last-frame (FL2VA) and reference-to-video (Ref2VA: up to 9 images, 3 videos, 3 audio clips), Context-IR prompt
expansion and the 2K regeneration stage (the last two are API-only at MiniMax). Image-to-video and remix are the 501s above.
