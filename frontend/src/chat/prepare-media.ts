/** What has to happen to a sound or a video before it can be sent: pictures from it, and its words. */
import type { Connection } from "../api.ts";
import {
  NoTranscript,
  transcribeAny,
  type SpeechModel,
} from "../transcribe-any.ts";
import { toTaiwan } from "../zh-tw.ts";
import type { Attached } from "./attached.ts";
import { dataBlob, toWav, videoFrames } from "./media.ts";

export async function prepareMedia(
  file: Attached,
  {
    connection,
    speech,
    hears,
    taiwan,
    signal,
    watches,
  }: {
    connection: Connection;
    speech: readonly SpeechModel[];
    /** The chat model takes sound as it is. */
    hears: boolean;
    taiwan: boolean;
    signal?: AbortSignal;
    /** The chat model takes a video with its sound: nothing of it has to be written down. */
    watches?: boolean;
  },
): Promise<Attached> {
  const out: Attached = { ...file, state: "ready" };
  delete out.noWords;
  const blob = dataBlob(file.url);
  if (file.kind === "video" && !file.frames) {
    try {
      Object.assign(out, await videoFrames(blob));
    } catch {
      out.frames = [];
      out.times = [];
    }
  }
  if (file.kind === "video" && watches) return out;
  if (file.kind === "audio" && hears) {
    try {
      out.url = await toWav(blob);
      return out;
    } catch {
      /* this browser cannot decode it: it is written down instead */
    }
  }
  if (!speech.length) {
    out.noWords = "noModel";
    return out;
  }
  try {
    const done = await transcribeAny(connection, speech, blob, file.name, {
      signal,
    });
    const text = done.result.text.trim();
    const shown = taiwan ? await toTaiwan(text).catch(() => text) : text;
    out.transcript = shown;
    if (shown !== text) out.spoken = text;
    out.transcriber = done.model;
    if (done.skipped.length) out.skipped = done.skipped;
    if (!text) out.noWords = "empty";
  } catch (e) {
    if (signal?.aborted) throw e;
    // one sentence on the card: what the last one said (all of them are in `skipped`)
    out.noWords =
      (e instanceof NoTranscript && e.skipped.at(-1)?.reason) || String(e);
    if (e instanceof NoTranscript) out.skipped = e.skipped;
  }
  return out;
}

/** Every sound and video on the prompt that still needs its pictures or words gets them, once each. */
export function prepareAll(
  files: readonly Attached[],
  busy: Set<string>,
  setFiles: (change: (now: Attached[]) => Attached[]) => void,
  env: Parameters<typeof prepareMedia>[1] & { done: () => void },
) {
  for (const f of files) {
    const wanted =
      f.state === "working" ||
      (f.kind === "audio" &&
        !env.hears &&
        f.transcript === undefined &&
        !f.noWords);
    const url = f.url;
    if (!wanted || busy.has(url)) continue;
    busy.add(url);
    const put = (next: Partial<Attached>) =>
      setFiles((now) =>
        now.map((x) => (x.url === url ? { ...x, ...next } : x)),
      );
    put({ state: "working" });
    void prepareMedia(f, env)
      .then(put, (e: unknown) => put({ state: "ready", noWords: String(e) }))
      .finally(() => {
        busy.delete(url);
        env.done();
      });
  }
}
