import { ApiError, buildUrl, requestJson, type Connection } from "../api";

/** One harness the console can run: found on PATH, or only startable through npx (offered, never installed silently). */
export interface Harness {
  harness: string;
  label: string;
  installed: boolean;
  version: string | null;
  command: string | null;
  via: "path" | "npx" | null;
  install: string | null;
  note: string | null;
  searched_path: string;
}

export interface Project {
  path: string;
  name: string;
  root: string;
}

export interface Pending {
  id: string;
  kind: "edit" | "shell" | "other";
  title: string;
  detail?: string;
  diff?: string;
}

export interface SessionSummary {
  id: string;
  harness: string;
  project: string;
  model: string;
  state: string;
  events: number;
  pending: Pending[];
  auto_approve_edits: boolean;
  error: string | null;
}

/** The normalized events (python/yunshu_console/agent/events.py). */
export interface AgentEvent {
  seq: number;
  ts: number;
  type: string;
  [key: string]: unknown;
}

const BASE = "/yunshu/agent";

export const listHarnesses = (c: Connection, signal?: AbortSignal) =>
  requestJson<{ data: Harness[] }>(c, `${BASE}/harnesses`, { signal });

export const listProjects = (c: Connection, signal?: AbortSignal) =>
  requestJson<{ roots: string[]; configured: string[]; projects: Project[] }>(
    c,
    `${BASE}/projects`,
    { signal },
  );

export const createSession = (
  c: Connection,
  body: {
    harness: string;
    project: string;
    model?: string;
    auto_approve_edits: boolean;
  },
) =>
  requestJson<SessionSummary>(c, `${BASE}/sessions`, {
    method: "POST",
    body,
    timeoutMs: 120_000,
  });

export const sendMessage = (c: Connection, id: string, text: string) =>
  requestJson<{ accepted: boolean }>(c, `${BASE}/sessions/${id}/messages`, {
    method: "POST",
    body: { text },
  });

export const answerApproval = (
  c: Connection,
  id: string,
  approval: string,
  decision: "once" | "always" | "reject",
) =>
  requestJson<{ answered: boolean }>(
    c,
    `${BASE}/sessions/${id}/approvals/${encodeURIComponent(approval)}`,
    { method: "POST", body: { decision } },
  );

export const cancelSession = (c: Connection, id: string) =>
  requestJson<{ cancelled: boolean }>(c, `${BASE}/sessions/${id}/cancel`, {
    method: "POST",
  });

export const closeSession = (c: Connection, id: string) =>
  requestJson<{ closed: boolean }>(c, `${BASE}/sessions/${id}`, {
    method: "DELETE",
  });

/** Follow a session's event stream from `after`; calls `onEvent` for every event, in order. Resolves when the stream ends. */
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
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    let at: number;
    while ((at = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, at);
      buffer = buffer.slice(at + 2);
      const data = block
        .split("\n")
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trim())
        .join("");
      if (!data) continue;
      try {
        onEvent(JSON.parse(data) as AgentEvent);
      } catch {
        /* a malformed record is skipped, never fatal */
      }
    }
  }
}

export const listSessions = (c: Connection, signal?: AbortSignal) =>
  requestJson<{ data: SessionSummary[] }>(c, `${BASE}/sessions`, { signal });
