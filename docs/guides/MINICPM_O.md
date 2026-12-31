# MiniCPM-o 5.5

[繁體中文](MINICPM_O.zh-TW.md)

A 35B mixture-of-experts model that reads text, pictures, video and speech, and answers in text or in speech
(Chinese and English). Yunshu serves it on `/v1/chat/completions` like any other model. Licence: Apache-2.0.

Memory on a Mac: about 22 GB loaded, about 24 GB while it speaks.

## Get it

Convert the release (73 GB of bf16 shards; one shard at a time is needed on disk) to the 4-bit checkpoint, then add
the voice:

```bash
python scripts/convert_minicpm_o.py openbmb-MiniCPM-o-5_5/ MiniCPM-o-5_5-4bit/
python scripts/convert_minicpm_voice.py RELEASE_VOICE_DIR MiniCPM-o-5_5-4bit/
```

`RELEASE_VOICE_DIR` holds the release's `token2wav_causal_vocoder` folder and its two reference recordings. The voice
conversion needs `onnx` and `onnxruntime`; serving does not.

```bash
yunshu serve -m MiniCPM-o-5_5-4bit
```

## Pictures

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "MiniCPM-o-5_5-4bit",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
    {"type": "text", "text": "What is written here?"}]}]}'
```

Several pictures in one message and pictures from earlier turns work.

## Video

A `video_url` part is turned into pictures, each with its time, so you can ask what happens and when. At most eight
frames are taken, spread over the whole clip, so something shorter than the gap between two frames can be missed. The
sound of a video is not heard.

## Spoken answers

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "MiniCPM-o-5_5-4bit",
  "modalities": ["text", "audio"],
  "audio": {"voice": "en", "format": "wav"},
  "messages": [{"role": "user", "content": "Say hello and count to five."}]}'
```

`voice` is `zh` or `en`. With `stream: true` the sound arrives as PCM16 at 24 kHz while the answer is being written;
on an M5 Max the first sound comes about 0.75 s after the request. `/v1/omni/speech/stream` and the Realtime API
answer in the same voices. A voice of your own cannot be given yet.

## Tools and the prefix cache

`tools` work as for other models. The next turn of a conversation with pictures, video or audio reuses what was
already computed.

## Limits

- Listening while it talks (full duplex) is not served yet.
- Only the two voices of the release.
- One video gives at most eight frames; its sound is ignored.
- Several independent conversations in one request are not offered: send the requests together, the server runs them
  side by side.
