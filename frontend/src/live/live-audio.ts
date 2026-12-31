/** The browser's side of a live conversation: socket, microphone, speaker and camera. */
import { nextStart } from "../studio/studio-lib.ts";
import { microphoneAvailable } from "../secure-context.ts";
import {
  meterLevel,
  rmsOf,
  type LiveIO,
  type Mic,
  type Picture,
  type PictureKind,
  type SocketLike,
  type Speaker,
} from "./live-session.ts";

const RATE = 24000;
/** Samples per message: 40 ms, short enough for the voice detection to answer quickly. */
const CHUNK = 960;
/** Longest side of a picture sent with a turn. */
const PICTURE_PX = 768;

const WORKLET = `
class Capture extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(${CHUNK}); this.n = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) for (let i = 0; i < ch.length; i++) {
      this.buf[this.n++] = ch[i];
      if (this.n === this.buf.length) { this.port.postMessage(this.buf.slice()); this.n = 0; }
    }
    return true;
  }
}
registerProcessor("yunshu-capture", Capture);
`;

/** Linear resampling, for a browser whose microphone cannot run at 24 kHz. */
function resample(input: Float32Array, from: number): Float32Array {
  if (from === RATE) return input;
  const out = new Float32Array(Math.round((input.length * RATE) / from));
  for (let i = 0; i < out.length; i++) {
    const x = (i * from) / RATE;
    const a = Math.floor(x);
    const b = Math.min(input.length - 1, a + 1);
    out[i] = input[a] + (input[b] - input[a]) * (x - a);
  }
  return out;
}

async function capture(
  ctx: AudioContext,
  source: AudioNode,
  onChunk: (samples: Float32Array) => void,
): Promise<AudioNode> {
  const send = (s: Float32Array) => onChunk(resample(s, ctx.sampleRate));
  if (ctx.audioWorklet) {
    const url = URL.createObjectURL(
      new Blob([WORKLET], { type: "text/javascript" }),
    );
    try {
      await ctx.audioWorklet.addModule(url);
      const node = new AudioWorkletNode(ctx, "yunshu-capture");
      node.port.onmessage = (m) => send(m.data as Float32Array);
      source.connect(node);
      node.connect(ctx.destination);
      return node;
    } catch {
      /* a browser or policy that refuses a worklet from a blob: the older node below */
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  const node = ctx.createScriptProcessor(2048, 1, 1);
  node.onaudioprocess = (e) => send(e.inputBuffer.getChannelData(0).slice());
  source.connect(node);
  node.connect(ctx.destination);
  return node;
}

async function openMic(onChunk: (samples: Float32Array) => void): Promise<Mic> {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });
  let ctx: AudioContext | null = null;
  try {
    let source: MediaStreamAudioSourceNode;
    try {
      ctx = new AudioContext({ sampleRate: RATE });
      source = ctx.createMediaStreamSource(stream);
    } catch {
      void ctx?.close();
      ctx = new AudioContext();
      source = ctx.createMediaStreamSource(stream);
    }
    void ctx.resume();
    const node = await capture(ctx, source, onChunk);
    const made = ctx;
    return {
      stop: () => {
        node.disconnect();
        source.disconnect();
        stream.getTracks().forEach((t) => t.stop());
        void made.close();
      },
    };
  } catch (e) {
    stream.getTracks().forEach((t) => t.stop());
    void ctx?.close();
    throw e;
  }
}

function openSpeaker(): Speaker {
  const ctx = new AudioContext({ sampleRate: RATE });
  const gain = ctx.createGain();
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 1024;
  gain.connect(analyser);
  analyser.connect(ctx.destination);
  void ctx.resume();
  const samples = new Float32Array(analyser.fftSize);
  const sources = new Set<AudioBufferSourceNode>();
  let cursor = 0;
  return {
    play(pcm) {
      const buffer = ctx.createBuffer(1, Math.max(1, pcm.length), RATE);
      buffer.copyToChannel(new Float32Array(pcm), 0);
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(gain);
      source.onended = () => sources.delete(source);
      const start = nextStart(ctx.currentTime, cursor);
      source.start(start);
      sources.add(source);
      cursor = start + buffer.duration;
      return { start, end: cursor };
    },
    now: () => ctx.currentTime,
    duck(value) {
      gain.gain.setTargetAtTime(value, ctx.currentTime, 0.02);
    },
    // the context has its own clock: it stands still while held, so the queue and what was heard stay true
    hold: () => void ctx.suspend(),
    release: () => void ctx.resume(),
    flush() {
      for (const source of sources) {
        try {
          source.stop();
        } catch {
          /* already ended */
        }
      }
      sources.clear();
      cursor = 0;
    },
    level() {
      analyser.getFloatTimeDomainData(samples);
      return meterLevel(rmsOf(samples));
    },
    resume: () => void ctx.resume(),
    close: () => void ctx.close(),
  };
}

async function openPicture(
  kind: PictureKind,
  onEnd: () => void,
): Promise<Picture> {
  const stream =
    kind === "camera"
      ? await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, facingMode: "user" },
        })
      : await navigator.mediaDevices.getDisplayMedia({ video: true });
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  await video.play().catch(() => {});
  // what the last frame looked like, small: the same frame is kept while nothing has changed
  const small = document.createElement("canvas");
  small.width = 32;
  small.height = 18;
  let before: Uint8ClampedArray | null = null;
  let kept: string | null = null;
  const changed = () => {
    const ctx = small.getContext("2d", { willReadFrequently: true });
    if (!ctx) return true;
    ctx.drawImage(video, 0, 0, small.width, small.height);
    const now = ctx.getImageData(0, 0, small.width, small.height).data;
    let sum = 0;
    if (before)
      for (let i = 0; i < now.length; i += 4)
        sum += Math.abs(now[i + 1] - before[i + 1]);
    const moved = !before || sum / (now.length / 4) > 3;
    if (moved) before = now;
    return moved;
  };
  // the browser's own "stop sharing" button
  stream.getVideoTracks()[0]?.addEventListener("ended", onEnd);
  return {
    stream,
    grab() {
      const { videoWidth: w, videoHeight: h } = video;
      if (!w || !h) return null;
      if (!changed() && kept) return kept;
      const scale = Math.min(1, PICTURE_PX / Math.max(w, h));
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(w * scale);
      canvas.height = Math.round(h * scale);
      canvas
        .getContext("2d")
        ?.drawImage(video, 0, 0, canvas.width, canvas.height);
      return (kept = canvas.toDataURL("image/jpeg", 0.7));
    },
    stop() {
      stream.getTracks().forEach((t) => t.stop());
      video.srcObject = null;
    },
  };
}

export const browserIO: LiveIO = {
  socket: (url, protocols) =>
    new WebSocket(url, protocols) as unknown as SocketLike,
  microphoneAvailable,
  openMic,
  openSpeaker,
  openPicture,
};

export const screenShareAvailable = () =>
  typeof navigator.mediaDevices?.getDisplayMedia === "function";
