/**
 * A recording to words with whichever speech model can: one that is listed and fails (its files are incomplete, it
 * refuses the format) is passed over, and the caller is told which failed and which one was used.
 */
import { loadModel, type Connection } from "./api.ts";
import { postJson } from "./studio/studio-net.ts";
import { parseTranscript } from "./studio/studio-lib.ts";

export interface Skipped {
  model: string;
  reason: string;
}
export class NoTranscript extends Error {
  readonly skipped: Skipped[];
  constructor(skipped: Skipped[]) {
    super(skipped.map((s) => `${s.model}: ${s.reason}`).join("\n"));
    this.name = "NoTranscript";
    this.skipped = skipped;
  }
}

/** Models that failed in this tab: tried again only when the person chooses one. */
const failed = new Map<string, string>();

const why = (e: unknown) => {
  const x = e as { detail?: unknown; message?: string };
  return String(
    typeof x.detail === "string" && x.detail ? x.detail : (x.message ?? e),
  ).slice(0, 300);
};

export interface SpeechModel {
  id: string;
  loaded: boolean;
  size_gb?: number;
}

/** The chosen one, then the loaded ones, then the smallest. */
export function order<T extends SpeechModel>(
  models: readonly T[],
  preferred?: string,
): T[] {
  const rank = (m: T) =>
    m.id === preferred ? 0 : failed.has(m.id) ? 3 : m.loaded ? 1 : 2;
  return [...models].sort(
    (a, b) => rank(a) - rank(b) || (a.size_gb ?? 0) - (b.size_gb ?? 0),
  );
}

export async function transcribeAny(
  connection: Connection,
  models: readonly SpeechModel[],
  file: Blob,
  name: string,
  options: {
    preferred?: string;
    signal?: AbortSignal;
    path?: "/audio/transcriptions" | "/audio/translations";
    fields?: [string, string][];
  } = {},
) {
  const skipped: Skipped[] = [];
  for (const m of order(models, options.preferred)) {
    // a model already seen to fail is not loaded again unless it was asked for
    if (failed.has(m.id) && m.id !== options.preferred) {
      skipped.push({ model: m.id, reason: failed.get(m.id)! });
      continue;
    }
    try {
      if (!m.loaded)
        await loadModel(connection, m.id, { signal: options.signal });
      const form = new FormData();
      form.append("file", file, name);
      form.append("model", m.id);
      for (const [k, v] of options.fields ?? [["response_format", "json"]])
        form.append(k, v);
      const result = parseTranscript(
        await postJson<unknown>(
          connection,
          options.path ?? "/audio/transcriptions",
          { form },
          options.signal,
        ),
      );
      failed.delete(m.id);
      return { result, model: m.id, skipped };
    } catch (e) {
      if (options.signal?.aborted) throw e;
      failed.set(m.id, why(e));
      skipped.push({ model: m.id, reason: why(e) });
    }
  }
  throw new NoTranscript(skipped);
}
