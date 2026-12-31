# Examples

Small, self-contained client scripts. Start a Yunshu server first (see the
[main README](../README.md)), then run one.

## 🗣️ `talk.py` — actually talk to it

A real spoken conversation: **speak into your mic, hear the model speak back**,
live, in a loop. This demonstrates the native speech-to-speech capability (Qwen3-Omni),
your voice in as raw audio, the model's voice out, no text step in between.

```bash
# serve a Qwen3-Omni model — native voice is automatic (same model, no extra memory):
uv run yunshu serve -m /path/to/Qwen3-Omni-30B-A3B-Instruct-4bit --port 8000

# sounddevice bundles PortAudio on macOS:
uv run --with sounddevice --with numpy --with websockets python examples/talk.py
```

Each turn: **press Enter, speak, press Enter again** to send. The model replies
out loud and the conversation remembers what was said. Ctrl-C to quit.

## `live_talk.py` — full duplex, with OpenAI's client library

The model listens while it speaks and decides itself when to answer (MiniCPM-o 5.5): microphone or a WAV file, a tool,
and optionally a picture every second.

```bash
uv run --with sounddevice --with numpy python examples/live_talk.py          # microphone, use headphones
uv run --with numpy python examples/live_talk.py --wav question.wav --out reply.wav
```

See [Native duplex over `/v1/realtime`](../docs/guides/REALTIME_DUPLEX.md).

## ⚡ `quickstart.py` — does my server work?

No microphone. A 30-second HTTP tour: streams a spoken reply to `omni_out.wav`,
then a text chat and a streaming chat. Run this first to confirm the server is up.

```bash
uv run --with openai --with requests python examples/quickstart.py
```

The speech-to-speech section needs an omni model served (it reuses the served
model — no extra config); the text sections work against any `mlx-lm` model.

## 🔎 `multimodal_embeddings.py` — search across text and images

Embeds text, images, and cross-modal (text↔image) into one shared vector space,
and reranks documents (including image documents) with a true cross-encoder.

```bash
# server in multi-model mode with both retrieval models available:
#   $MODELS/Qwen3-VL-Embedding-2B-8bit
#   $MODELS/Qwen3-VL-Reranker-2B-8bit
YUNSHU_MULTI_MODEL=1 YUNSHU_MODELS_DIR=$MODELS uv run yunshu serve --port 8000

uv run --with requests python examples/multimodal_embeddings.py path/to/an_image.png
```

Pass an image path to run the cross-modal and image-reranking sections; without
one, it runs the text-only embedding part.

## Text WebSocket

[`ws_stream.py`](ws_stream.py) streams concurrent chats and cancels one on the
multiplexed `/v1/stream` transport; see the [transport guide](../docs/guides/TRANSPORTS.md).

The retired video-generation backend, HTTP route and `video` extra have been removed. Video input is available
on VLM models that support it; it is distinct from generation.
