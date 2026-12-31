/** Sound and video files made ready for a model, in the browser. Loaded when the first one is added. */
import { readDataUrl } from "../playground-files.ts";

/** The engine's transcription route takes 25 MB; a longer recording or video is refused before it is read. */
export const MEDIA_MAX_BYTES = 25 * 1024 * 1024;
export const MAX_FRAMES = 8;

export const mediaKind = (file: {
  name: string;
  type: string;
}): "audio" | "video" | undefined => {
  if (file.type.startsWith("audio/")) return "audio";
  if (file.type.startsWith("video/")) return "video";
  if (file.type) return undefined;
  if (/\.(wav|mp3|m4a|flac|ogg|opus)$/i.test(file.name)) return "audio";
  if (/\.(mp4|mov|m4v|mkv)$/i.test(file.name)) return "video";
  return undefined;
};

export const dataBlob = (url: string) => {
  const at = url.indexOf(",");
  return new Blob(
    [Uint8Array.from(atob(url.slice(at + 1)), (c) => c.charCodeAt(0))],
    { type: url.slice(5, url.indexOf(";")) },
  );
};

export const readMedia = (file: File, kind: "audio" | "video") =>
  readDataUrl(
    file,
    file.type || (kind === "audio" ? "audio/wav" : "video/mp4"),
  );

/** Sound as 16 kHz mono WAV, which every model that hears takes. */
export async function toWav(blob: Blob): Promise<string> {
  const context = new AudioContext();
  try {
    const source = await context.decodeAudioData(await blob.arrayBuffer());
    const rate = 16000;
    const offline = new OfflineAudioContext(
      1,
      Math.max(1, Math.ceil(source.duration * rate)),
      rate,
    );
    const node = offline.createBufferSource();
    node.buffer = source;
    node.connect(offline.destination);
    node.start();
    const samples = (await offline.startRendering()).getChannelData(0);
    const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
    const tag = (at: number, s: string) =>
      [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
    tag(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    tag(8, "WAVEfmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, rate, true);
    view.setUint32(28, rate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    tag(36, "data");
    view.setUint32(40, samples.length * 2, true);
    samples.forEach((v, i) =>
      view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, v)) * 0x7fff, true),
    );
    return readDataUrl(new Blob([view.buffer]), "audio/wav");
  } finally {
    void context.close();
  }
}

const once = (el: HTMLMediaElement, event: string) =>
  new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => reject(Error("timeout")), 15000);
    el.addEventListener(
      event,
      () => {
        clearTimeout(timer);
        resolve();
      },
      { once: true },
    );
    el.addEventListener(
      "error",
      () => {
        clearTimeout(timer);
        reject(Error("decode"));
      },
      { once: true },
    );
  });

/** Up to eight still pictures spread evenly over the video. Rejects when this browser cannot open it. */
export async function videoFrames(blob: Blob) {
  const url = URL.createObjectURL(blob);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  try {
    const loaded = once(video, "loadeddata");
    video.src = url;
    await loaded;
    // a recording of this browser says its length only after a jump to the end
    if (!Number.isFinite(video.duration)) {
      const known = once(video, "seeked");
      video.currentTime = 1e7;
      await known;
    }
    const seconds = video.duration;
    if (!video.videoWidth || !(seconds > 0)) throw Error("decode");
    const count = Math.max(1, Math.min(MAX_FRAMES, Math.ceil(seconds)));
    const scale = Math.min(
      1,
      960 / Math.max(video.videoWidth, video.videoHeight),
    );
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const frames: string[] = [];
    const times: number[] = [];
    for (let i = 0; i < count; i++) {
      const at = ((i + 0.5) * seconds) / count;
      const there = once(video, "seeked");
      video.currentTime = at;
      await there;
      canvas
        .getContext("2d")!
        .drawImage(video, 0, 0, canvas.width, canvas.height);
      frames.push(canvas.toDataURL("image/jpeg", 0.85));
      times.push(at);
    }
    return { frames, times, seconds };
  } finally {
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(url);
  }
}

/** A chosen file as a sound or a video on the prompt, or null when it is over the limit. */
export async function mediaAttachment(file: File) {
  if (file.size > MEDIA_MAX_BYTES) return null;
  const kind = mediaKind(file) ?? "audio";
  return {
    kind,
    name: file.name,
    url: await readMedia(file, kind),
    state: "working" as const,
  };
}
