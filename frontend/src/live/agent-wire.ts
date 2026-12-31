/**
 * The console's agent routes, as far as a task needs them. Not the agent page's own client: sharing that module would
 * split it out of that page's first load, which has no room.
 */
import { readTurn } from "../next-turn.ts";
import type { AgentEvent, Harness, Project } from "../agent/api";
import { keptFrom, secretHeaders } from "../agent/secret.ts";
import { ApiError, buildUrl, requestJson, type Connection } from "../api";
import { parseSse } from "../studio/studio-lib";

const BASE = "/yunshu/agent";
const post = <T>(c: Connection, path: string, body?: unknown, id = "") =>
  requestJson<T>(c, `${BASE}${path}`, {
    method: "POST",
    headers: secretHeaders(id),
    ...(body === undefined ? {} : { body }),
    timeoutMs: 120_000,
  });

export const listHarnesses = (c: Connection) =>
  requestJson<{ data: Harness[] }>(c, `${BASE}/harnesses`);
export const listProjects = (c: Connection) =>
  requestJson<{ projects: Project[] }>(c, `${BASE}/projects`);
export const createSession = (
  c: Connection,
  body: {
    harness: string;
    project: string;
    model?: string;
    auto_approve_edits: boolean;
  },
) =>
  post<{ id: string; approval_secret?: string }>(c, "/sessions", body).then(
    keptFrom,
  );
export const sendMessage = (c: Connection, id: string, text: string) =>
  post(c, `/sessions/${id}/messages`, { text }, id);
export const answerApproval = (
  c: Connection,
  id: string,
  approval: string,
  decision: "once" | "reject",
) =>
  post(
    c,
    `/sessions/${id}/approvals/${encodeURIComponent(approval)}`,
    { decision },
    id,
  );
export const cancelSession = (c: Connection, id: string) =>
  post(c, `/sessions/${id}/cancel`);

/** A session's events after `after`, in order; resolves when the stream ends. */
export async function followSession(
  c: Connection,
  id: string,
  after: number,
  onEvent: (e: AgentEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const url = buildUrl(c, `${BASE}/sessions/${id}/events`);
  url.searchParams.set("after", String(after));
  const headers = new Headers({ Accept: "text/event-stream" });
  if (c.token.trim()) headers.set("Authorization", `Bearer ${c.token.trim()}`);
  const response = await fetch(url, { headers, signal });
  if (!response.ok || !response.body)
    throw new ApiError(`HTTP ${response.status}`, response.status);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await readTurn(reader);
    if (done) return;
    const { events, rest } = parseSse(buffer + value);
    buffer = rest;
    for (const event of events)
      if (!event.done) onEvent(event.data as AgentEvent);
  }
}
