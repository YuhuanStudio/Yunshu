/**
 * One picture from the engine's own image routes: a change to a picture, or a retry of one the chat tool did not
 * draw. No tool call and no chat model: the words go to the picture model, and its refusal comes back in its words.
 */
import { ApiError, type Connection } from "../api.ts";
import { postJson } from "../studio/studio-net.ts";
import { dataBlob } from "./media.ts";

/** The source's shape, at the picture models' sizes (multiples of 64, the long side at most 1024). */
export async function sizeFor(url: string): Promise<string> {
  const picture = new Image();
  picture.src = url;
  await picture.decode();
  const scale = 1024 / Math.max(picture.naturalWidth, picture.naturalHeight);
  const side = (n: number) =>
    Math.max(256, Math.min(1024, Math.round((n * scale) / 64) * 64));
  return `${side(picture.naturalWidth)}x${side(picture.naturalHeight)}`;
}

/** The engine's own sentence about a failure, when it gave one. */
export const reasonOf = (e: unknown) =>
  e instanceof ApiError && typeof e.detail === "string" && e.detail
    ? e.detail
    : e instanceof Error
      ? e.message
      : String(e);

export async function drawDirect({
  connection,
  model,
  prompt,
  source,
  signal,
}: {
  connection: Connection;
  model: string;
  prompt: string;
  /** The picture to change (a data URL). */
  source?: string;
  signal?: AbortSignal;
}) {
  const size = source ? await sizeFor(source) : "1024x1024";
  let body: Parameters<typeof postJson>[2];
  if (source) {
    const form = new FormData();
    form.append("image", dataBlob(source), "source.png");
    for (const [k, v] of Object.entries({
      prompt,
      model,
      size,
      n: "1",
      response_format: "b64_json",
    }))
      form.append(k, v);
    body = { form };
  } else
    body = {
      json: { prompt, model, size, n: 1, response_format: "b64_json" },
    };
  const made = await postJson<{ data?: { b64_json?: string }[] }>(
    connection,
    source ? "/images/edits" : "/images/generations",
    body,
    signal,
  );
  const data = made.data?.[0]?.b64_json;
  if (!data) throw new Error("");
  return { url: `data:image/png;base64,${data}`, size };
}
