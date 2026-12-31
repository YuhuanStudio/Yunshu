import { readTurn } from "../next-turn.ts";
import { ApiError, buildUrl, requestJson, type Connection } from "../api";
import { keptFrom, secretHeaders } from "./secret.ts";

/** One agent the console can run, found on this Mac; the console installs and downloads none. */
export interface Harness {
  harness: string;
  label: string;
  installed: boolean;
  version: string | null;
  command: string | null;
  install: string | null;
  /** The agent is here and only this adapter is missing; `install` then installs the adapter alone. */
  needs?: string | null;
  note: string | null;
  searched_path: string;
  /** Which of build and plan the harness can be held to; a console without the field only builds. */
  modes?: ("build" | "plan")[];
  /** The settings it acts on: steps, subagents, sandbox, map. */
  honours?: string[];
  /** Newer by a major version than the one its approvals were checked with. */
  unchecked?: boolean;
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
  mode?: "build" | "plan";
  error: string | null;
  /** This caller approves only with the session's secret (a caller on the Mac that runs the console). */
  approval_needs_secret?: boolean;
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

/** An empty folder directly under the first allowed directory. */
export const createProject = (c: Connection, name: string) =>
  requestJson<Project>(c, `${BASE}/projects`, {
    method: "POST",
    body: { name },
  });

export const createSession = (
  c: Connection,
  body: {
    harness: string;
    project: string;
    model?: string;
    auto_approve_edits: boolean;
    mode?: "build" | "plan";
    max_steps?: number;
    subagents?: boolean;
    sandbox?: boolean;
    project_map?: boolean;
    engine_tools?: boolean;
  },
) =>
  requestJson<SessionSummary & { approval_secret?: string }>(
    c,
    `${BASE}/sessions`,
    { method: "POST", body, timeoutMs: 120_000 },
  ).then(keptFrom);

export const sendMessage = (
  c: Connection,
  id: string,
  text: string,
  mode?: "build" | "plan",
  attachments?: readonly { name: string; mime: string; data: string }[],
) =>
  requestJson<{ accepted: boolean }>(c, `${BASE}/sessions/${id}/messages`, {
    method: "POST",
    body: {
      text,
      ...(mode ? { mode } : {}),
      ...(attachments?.length ? { attachments } : {}),
    },
    headers: secretHeaders(id),
    timeoutMs: 120_000,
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
    { method: "POST", body: { decision }, headers: secretHeaders(id) },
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
    const { value, done } = await readTurn(reader);
    // another session was opened before this piece had its turn: it is not that one's
    if (signal.aborted) return;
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
