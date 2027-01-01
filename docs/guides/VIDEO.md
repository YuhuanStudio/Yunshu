# Generate video with MiniMax H3

Yunshu serves **MiniMax-H3**, a model that makes a video with stereo sound from a text prompt. The API has the shape of the OpenAI Videos API: create a video, poll it, download the MP4 (H.264 and AAC, 24 fps, 32 kHz audio). OpenAI scheduled its own Videos API to shut down on 2026-09-24. Yunshu keeps the shape because it is local and clients already speak it.

Only text-to-video is served. Read the licence before you serve the model.

## Licence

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

The code in `python/yunshu_engine/h3/` derives from huggingface/diffusers and PipeNetwork/minimax-h3-mlx, both Apache-2.0 (see `THIRD_PARTY_NOTICES.md`). No code of `appautomaton/mlx-h3`, which has no licence file, is used.

## Get the weights and start

The directory has the layout of `appautomaton/minimax-h3-base-8bit-mlx`: the official checkpoint quantized to 8 bit (group size 32), with the VAEs and tokenizer unmodified.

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

## Make a video

```bash
curl localhost:8000/v1/videos -H 'content-type: application/json' -d '{
  "model": "MiniMax-H3", "prompt": "A red fox walks through fresh snow in a pine forest, footsteps crunching.",
  "seconds": "5", "size": "768x448", "seed": 42}'
# -> {"id": "video_...", "object": "video", "status": "queued", "progress": 0, "seconds": "5", "size": "768x448", ...}
curl localhost:8000/v1/videos/video_...            # queued -> in_progress (progress 0-100) -> completed | failed
curl localhost:8000/v1/videos/video_.../content -o fox.mp4
curl -X DELETE localhost:8000/v1/videos/video_...  # cancels a running job at the next step, then deletes it
```

| Field | Value |
|---|---|
| `prompt` | required. The model was trained on long structured prompts (shots, timestamps, sound); a one-line prompt works and gives a plainer result |
| `seconds` | 5 to 15 (default 5), rounded up to a legal clip length (10 s gives 243 frames, 10.125 s) |
| `size` | `WxH`, multiples of 32, at most 768 x 1344 pixels (default `768x448`) |
| `seed` | integer; random when omitted |
| `num_inference_steps` | 1 to 100 (default 50) |
| `turbo` | `true` uses the Turbo LoRA: 4 to 8 steps (default 6), about 8 times fewer evaluations, lower quality. It is a community preview and does not yet match the reference implementation |

One video runs at a time and later ones wait as `queued`. `input_reference` (image-to-video) and `POST /v1/videos/{id}/remix` answer **501**. At most 20 finished videos are kept, and they are lost on restart. `POST /v1/cancel {"request_id": "video_..."}` also stops a running job.

## Memory and other work

Only one large model is resident at a time: the text encoder (30 GB), then the DiT (20.5 GB; the per-block AdaLN weights are used once and dropped), then the video VAE (5 GB), then the audio VAE (0.6 GB), then the MP4 is written. Between requests only the tokenizer stays.

The main language model keeps decoding while a video is made. The job can be interrupted after each group of weight reads, after the text encoder, after each DiT block and after each denoise step (`YUNSHU_AUX_SLICE_MS`, see [engines beside the main model](AUX_ENGINES.md)). A DiT block at 768x448 and 5 s takes a few hundred milliseconds, so the other model's decode is delayed by about that.

## Not served

First/last-frame and reference-to-video (up to 9 images, 3 videos, 3 audio clips), Context-IR prompt expansion and the 2K regeneration stage. The last two exist only as MiniMax's API.
