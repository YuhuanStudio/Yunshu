import { readTurn } from "../next-turn.ts";
import { ApiError, buildUrl, type Connection } from "../api";
import { statusMessage } from "../errors.ts";
import { parseSse, type SseEvent } from "./studio-lib";

const headers = (
  c: Connection,
  json: boolean,
  more?: Record<string, string>,
): Headers => {
  const h = new Headers(more);
  if (c.token.trim()) h.set("Authorization", `Bearer ${c.token.trim()}`);
  if (json) h.set("Content-Type", "application/json");
  return h;
};

/** A failed response as an ApiError: a plain sentence for the status, the backend's own text as the detail. */
async function failure(r: Response): Promise<ApiError> {
  let detail: string | undefined;
  try {
    const body = (await r.json()) as {
      detail?: unknown;
      error?: { message?: string };
    };
    detail =
      typeof body.detail === "string"
        ? body.detail
        : (body.error?.message ?? JSON.stringify(body.detail ?? body));
  } catch {
    /* not JSON */
  }
  return new ApiError(statusMessage(r.status), r.status, detail);
}

export interface Body {
  json?: unknown;
  form?: FormData;
  headers?: Record<string, string>;
}

function init(
  c: Connection,
  method: string,
  body: Body,
  signal?: AbortSignal,
): RequestInit {
  return {
    method,
    headers: headers(c, body.json !== undefined, body.headers),
    body:
      body.form ??
      (body.json !== undefined ? JSON.stringify(body.json) : undefined),
    signal,
  };
}

/** POST and read the answer as JSON. */
export async function postJson<T>(
  c: Connection,
  path: string,
  body: Body,
  signal?: AbortSignal,
): Promise<T> {
  const r = await fetch(buildUrl(c, path), init(c, "POST", body, signal));
  if (!r.ok) throw await failure(r);
  return (await r.json()) as T;
}

/** POST and keep the answer as bytes (speech audio). */
export async function postBlob(
  c: Connection,
  path: string,
  body: Body,
  signal?: AbortSignal,
): Promise<Blob> {
  const r = await fetch(buildUrl(c, path), init(c, "POST", body, signal));
  if (!r.ok) throw await failure(r);
  return r.blob();
}

/** GET bytes; a `<video>` cannot send the bearer token, so media is fetched and played from a blob. */
export async function getBlob(
  c: Connection,
  path: string,
  signal?: AbortSignal,
): Promise<Blob> {
  const r = await fetch(buildUrl(c, path), init(c, "GET", {}, signal));
  if (!r.ok) throw await failure(r);
  return r.blob();
}

export async function getJson<T>(
  c: Connection,
  path: string,
  signal?: AbortSignal,
  query: Record<string, string> = {},
): Promise<T> {
  const url = buildUrl(c, path);
  for (const [k, v] of Object.entries(query)) url.searchParams.set(k, v);
  const r = await fetch(url, init(c, "GET", {}, signal));
  if (!r.ok) throw await failure(r);
  return (await r.json()) as T;
}

export async function deleteJson(
  c: Connection,
  path: string,
  signal?: AbortSignal,
): Promise<void> {
  const r = await fetch(buildUrl(c, path), init(c, "DELETE", {}, signal));
  if (!r.ok && r.status !== 404) throw await failure(r);
}

/** POST a JSON body and hand each server-sent event to `onEvent` as it arrives; ends at `[DONE]` or the end of the stream. */
export async function postStream(
  c: Connection,
  path: string,
  json: unknown,
  onEvent: (e: SseEvent) => void,
  signal?: AbortSignal,
  more?: Record<string, string>,
): Promise<void> {
  const r = await fetch(
    buildUrl(c, path),
    init(c, "POST", { json, headers: more }, signal),
  );
  if (!r.ok) throw await failure(r);
  if (!r.body) throw new ApiError(statusMessage(502), 502);
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await readTurn(reader);
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const { events, rest } = parseSse(buf);
    buf = rest;
    for (const e of events) {
      onEvent(e);
      if (e.done) return;
    }
  }
}
