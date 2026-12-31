# Native duplex over `/v1/realtime`

This is the console wire contract for a checkpoint with a qualified native duplex
implementation. The lead enables `served_full_duplex` in `arch/formats/senses.py`
after the real-model checks below. That gate is **off in this change**. Do not show
the duplex UI based only on a model's architectural `full_duplex` trait. A socket
whose `session.created.session` contains `x_yunshu_duplex` uses this contract;
otherwise it uses the existing Realtime cascade contract.

The model receives one second of microphone audio and optionally one camera or
screen picture at a time. Its own listen/speak decisions make responses. Keep
sending microphone samples while receiving audio; no VAD, transcription model or
separate voice model is needed. Duplex continuations are persistent rows advanced
by the existing round driver, between chat decode rounds, on the single MLX thread.

## Connection and configuration

Connect to `/v1/realtime?model=MODEL_ID` with the existing API-key or client-secret
authentication. GA names are shown here. The existing beta dialect also works:
`response.output_audio.*` becomes `response.audio.*`, and
`response.output_audio_transcript.*` becomes `response.audio_transcript.*`.

The session includes this extension (voice names and context size come from the
loaded checkpoint and the engine context limit):

```json
{"x_yunshu_duplex":{"input_sample_rate":24000,"output_sample_rate":24000,"step_ms":1000,"context_tokens":32768,"voices":["alloy","en","zh"]}}
```

Before starting, send for example:

```json
{"type":"session.update","session":{"instructions":"請用繁體中文簡短回答。","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null,"transcription":null},"output":{"format":{"type":"audio/pcm","rate":24000},"voice":"zh"}},"output_modalities":["audio"],"tool_choice":"auto","tools":[{"type":"function","name":"clock","description":"取得目前時間","parameters":{"type":"object","properties":{}}}]}}
```

Wait for `session.updated`, send `{"type":"response.create"}`, then wait for
`{"type":"x_yunshu.duplex.ready", ...}` before starting the microphone clock.
Ready means the session prompt, reference voice and caches are prepared. Opening
can take longer than a second; it is excluded from steady-state step timing.
`response.create` opens the live row; it does not force a spoken response. A first
audio append can also open the row, but explicit initialization avoids startup
input backpressure.

Session settings that shape the talk are `instructions`, `voice`, `temperature`, `tools`,
`tool_choice` (`auto` or `none`), the audio formats and `x_yunshu_speak_threshold`. A standard
Realtime client can connect unchanged: `turn_detection`, `input_audio_transcription`, noise
reduction, `speed`, the output length, `truncation`, `include`, `tracing` and `prompt` are taken,
and `session.updated` states what holds (`turn_detection: null`, no transcription, speed 1): the
model decides the turns itself, and no user transcript is sent. `modalities` containing `audio`
means `["audio"]` (the words always come with the sound). An OpenAI voice name (`alloy`,
`marin`, ...) is the checkpoint's default voice, the first of the advertised local voices in
sorted order (the English one here: name `zh` for a Chinese talk). Other voice names must occur
in the advertised `voices` list. Tools use the standard Realtime function schema. A forced tool
choice, text-only output and per-response overrides return an error.
After initialization the prompt, tools, sampling and voice are fixed; reconnect
to change them. Rejected updates leave configuration intact.

### When the model starts to speak

After every second the model weighs listening against speaking. It starts a reply of its own when the probability of
speaking is above a threshold, 0.3 by default. Each `x_yunshu.duplex.step` carries that second's `speak_probability`.
Set `x_yunshu_speak_threshold` (0 to 1) in a `session.update`, before or during the talk: a lower value makes the
model speak up more readily (reminders, remarks on what it sees), a higher one makes it wait, and `1` keeps it
listening. A reply that is already being spoken goes on; use `response.cancel` to stop it. What to watch for, and when
to act without speaking (by calling a tool), is said in `instructions`.

## Microphone, frames and backpressure

Input audio is, as in OpenAI's Realtime API, **24000 Hz, mono, signed little-endian
PCM16**, base64 encoded in `input_audio_buffer.append.audio`. There is no WAV header.
A client of the GA dialect may declare another rate in
`session.audio.input.format.rate` (8000, 16000, 24000, 44100 or 48000), or G.711 as
`audio/pcmu` / `audio/pcma`; the beta dialect has `g711_ulaw` and `g711_alaw`. The server
resamples the stream to the model's 16000 Hz, so declare the rate you really send: sound at
another rate than declared is heard too slow or too fast. Each model step consumes one
second; short appends accumulate until a complete second is available.
Send microphone silence too: silence lets the model answer and finish turns. A second of digital silence (every
sample zero, as a muted microphone gives) is heard with the noise of a quiet room added at -60 dB: the model was
trained on recordings and talked unasked at exact zeros.
`input_audio_buffer.commit` is optional; it acknowledges complete input and rejects
an unfinished second. It does not trigger VAD or create an ASR transcript.

While the session opens, up to 30 seconds of sound wait for it, so a client may send from the start.
After that at most two complete seconds may await the model, plus a partial socket buffer;
an individual append plus the current partial buffer may contain at most 64000
bytes. A rejected append consumes none of that append. Track sent and completed
seconds, and keep no more than two outstanding. The completion event is:

```json
{"type":"x_yunshu.duplex.step","index":1,"input_audio_ms":1000,"elapsed_ms":760.2,"speaking":true,"owned_tensor_bytes":12345678}
```

`index` counts completed seconds from one. `elapsed_ms` is wall time from the start
to the end of processing that second, including time when chat or another live
row ran between its continuations. `elapsed_ms / 1000` is its step real-time
factor; this excludes time waiting in the input mailbox. `owned_tensor_bytes`
counts retained session tensors, not model weights or allocator cache. It is a
diagnostic accounting value, not a process memory measurement. Extension events
also have the usual `event_id`. They do not change GA audio event names.

If the model falls behind, show the lag; do not grow a hidden microphone queue.
An input backlog error is `duplex_invalid_event` and the rejected append can be
retried once a step completes. Outbound events have a bounded 16-event mailbox.
A full mailbox or a socket write blocked for two seconds ends the live row and
releases its state. Reconnect after such a terminal error.

Before the audio append that completes a second, optionally send:

```json
{"type":"conversation.item.create","item":{"id":"frame_1","type":"message","role":"user","content":[{"type":"input_image","image_url":"data:image/jpeg;base64,..."}]}}
```

There is at most **one picture per second**, from either camera or screen. The
server accepts base64 image data URLs only: at most 4096 by 4096 pixels (larger than 1024 is shrunk to fit) and a
1400000-character data URL (approximately 1 MiB encoded image). JPEG or PNG is
recommended. No external image URL is fetched. A second pending picture is
rejected. The frame belongs to the next complete input second and is then
released. The model uses one image slice. `input_audio_buffer.clear` removes the
partial socket audio and pending picture, acknowledging `input_audio_buffer.cleared`;
complete seconds already accepted into the live row continue processing.

Item ids must be unique, 1–64 characters. Input items append in arrival order;
`previous_item_id`, text-message injection, past-item deletion and replay into a
live cache are unavailable. Reconnect to reset history. `conversation.item.retrieve`
returns retained wire items. Wire history is bounded independently of the model's
finite cache, and microphone audio is not retained as a recording on the server.

## Output and tools

Output audio is **24000 Hz, mono, signed little-endian PCM16**, base64 without a WAV
header. Play it in arrival order on a 24 kHz playback timeline. A response uses:

1. `response.created`, `response.output_item.added`, `response.content_part.added`.
2. `response.output_audio.delta`, followed by
   `response.output_audio_transcript.delta` for the same sound piece. Piece size
   is approximately one second; final pieces can differ. Transcript deltas are
   committed only after the corresponding audio send succeeds.
3. `response.output_audio_transcript.done`, `response.output_audio.done`,
   `response.content_part.done`, `response.output_item.done`,
   `conversation.item.created`, then `response.done`.

Use the event's `response_id`, `item_id`, `output_index` and `content_index` rather
than assuming the audio message is always output index zero. Tool calls can be
interleaved with speech in the same response. Each emits
`response.output_item.added`, `response.function_call_arguments.delta`,
`response.function_call_arguments.done`, and `response.output_item.done`. Execute
once by `call_id`, then return:

```json
{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"fc_call_000001","output":"現在是下午三點。"}}
```

The result enters the next input second the row begins processing; a second
already in progress finishes first. Keep sending audio while a tool runs. The
model can speak its acknowledgement before the tool call finishes generating.
Tool-only responses can complete immediately. Interruption cancels speech, while
already generated tool calls remain deliverable and accept their results.
An unknown or already answered `call_id` is rejected. At most 32 outstanding calls
and 32 queued results are accepted; each result is a string up to 65536 characters.

## Typed words and app events

While the talk goes on, the person can type, and the app can tell the model something no tool call asked for. Both reach
the model with the next second of sound, so keep sending the microphone (or silence).

Typed words are OpenAI's own event:

```json
{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"改成星期四"}]}}
```

An app event (a timer, a sensor, a finished background task) is Yunshu's:

```json
{"type":"x_yunshu.duplex.app_event","kind":"timer","text":"The ten minute timer is up."}
```

`kind` is 1 to 32 letters, digits, `_`, `.` or `-`; `text`, like typed words, 1 to 2000 characters. The server answers
`x_yunshu.duplex.app_event.added`. Special marks written inside either have no effect. At most 32 tool results, typed
words and events may wait for the next second. Whether and when the model says something about an event is its own
decision; say in `instructions` what it should do on which event.

## Stop, truncate and close

To interrupt, stop and clear the client's playback queue immediately, then send
`response.cancel` (or `output_audio_buffer.clear`). The receive loop discards
queued sound and the next driver advance mutes the in-flight second. A cancelled
spoken response has exactly one `response.done` with status `cancelled`; the
session keeps hearing new input. `output_audio_buffer.clear` also acknowledges
`output_audio_buffer.cleared`. The model's next second receives turn-end markers.

Report the actual playback cursor relative to the assistant audio item:

```json
{"type":"conversation.item.truncate","item_id":"item_assistant_id","content_index":0,"audio_end_ms":1450}
```

The server stops speech, updates that item's transcript to complete sound pieces
ending at or before 1450 ms, and acknowledges `conversation.item.truncated` with
`x_yunshu_transcript_alignment: "complete_audio_chunks"`. There are no word
timestamps: words in a partially heard piece are conservatively omitted. A
cancel alone retains the transcript of all sound successfully sent; the truncate
event supplies what actually played. Cache history is not rewound; the model
receives a turn end instead. Truncation does not claim sample-level text alignment.

A talk has no short length limit: when the cache is full (32768 positions, roughly twenty minutes of sound), the
oldest seconds leave it, while the instructions, the tools, the voice and the newest minutes stay, so what was said
long ago is no longer known. Positions keep counting, and the model has 262144 of them: after roughly three to four
hours of talking the session ends with `duplex_ended` and a message saying so; open a new one.

Close the WebSocket to return all owned caches. Model unload, context exhaustion,
device loss and memory-pressure reclamation also end the row explicitly. A
connected client receives `error` with `code: "duplex_ended"` and the reason;
an active response finishes as `failed`. The engine never silently resets the
live cache. Reconnect to start again. Opening/admission and invalid client events
return `duplex_invalid_event`. The existing API-key admission, usage accounting
and release apply to the live session.

## Exact lead qualification

The source and tiny CPU tests do not establish real-model latency or speech
quality. Run the committed harness via gpuq with `--priority -3 --quiet`, declaring
the measured peak plus 5 GB. Supply an existing local MiniCPM-o 5.5 conversion
including speech assets, and a **human-recorded Traditional Chinese question** as
mono PCM16 16 kHz WAV (a question, not the checkpoint's voice sample). Mark the question's actual end inside the
recording:

```bash
scripts/dev/gpuq submit --priority -3 --quiet --label duplex-check --mem-gb PEAK_PLUS_5 -- \
  uv run python scripts/realmodel/check_duplex.py \
  --model LOCAL_CHECKPOINT --input-wav RECORDED_ZH.wav --question-end-ms 4200 \
  --voice zh --measure-seconds 60 --seconds 600 --out LOCAL_RESULT_DIR
```

The harness starts its own hermetic loopback server on an ephemeral port, enables
the duplex gate only in that disposable child, and loads one model. It uses no
paid API, external service or production endpoint. It first measures two ordinary
chat requests, then one live session plus continuous chat, two live sessions plus
continuous chat, and a 600-second session plus chat. It replays the recorded
question every 30 seconds (longer recordings get at least five seconds of silence).
Input is paced by the wall clock; inability to keep up fails visibly rather than
slowing the simulated microphone. Startup preparation is excluded from timing.

`generation.json` contains each session's estimated question-end-to-first-sound
latency, step RTF p50/p95/max, completion lag, ordinary-chat TTFT and duration,
plus active-MLX/RSS memory min/max/change and slope after 30 seconds of live input.
Compare one and two sessions, and inspect the ten-minute memory samples for a
plateau. The onset estimate simulates FIFO playback and finds the first PCM sample
above four integer units; it is **not an acoustic round-trip measurement**.
No ASR runs alongside the duplex checkpoint. WAV replies, JSONL wire traces,
five-second memory samples, chat results and the child server log are retained.

Read those recordings back in a separate one-model queue job:

```bash
scripts/dev/gpuq submit --priority -3 --quiet --label duplex-readback --mem-gb ASR_PEAK_PLUS_5 -- \
  uv run python scripts/realmodel/check_duplex.py \
  --model LOCAL_ASR_CHECKPOINT --readback-from LOCAL_RESULT_DIR --out LOCAL_READBACK_DIR
```

`readback.json` records ASR text and Chinese character error rate against the
committed spoken transcript. Listen to the Traditional Chinese WAV and compare it
to the readback. The harness reports evidence and never promotes the production
capability. The lead decides the latency, two-session throughput, memory and
speech-quality checks before enabling `served_full_duplex`.
