import type { Connection } from "./api.ts";
import { AdminError, adminRequest, isRecord } from "./admin-settings-api.ts";

/** The engine's `/v1/yunshu/mcp/servers` routes (docs/guides/MCP.md). No header value, token or key is ever read. */

export type McpState =
  | "connected"
  | "connecting"
  | "auth_required"
  | "failed"
  | "invalid"
  | "disabled";
/** `fixed`: a header with a credential is written in the configuration. */
export type McpSignIn =
  "none" | "signed_in" | "renewable" | "expired" | "fixed";

export interface McpTool {
  name: string;
  /** The server says it only reads. */
  readOnly: boolean;
}

export interface McpServer {
  name: string;
  transport: string;
  enabled: boolean;
  state: McpState;
  tools: number;
  signIn: McpSignIn;
  /** Without user, query and fragment; empty for a program on the engine's machine. */
  url: string;
  /** `null`: every tool is offered. */
  allowedTools: string[] | null;
  autoApprove: string[];
  toolNames: McpTool[];
  /** False for a program on the engine's machine unless the engine lets the console change those. */
  editable: boolean;
}

export interface McpSignInAttempt {
  id: string;
  url: string;
}

const STATES: McpState[] = [
  "connected",
  "connecting",
  "auth_required",
  "failed",
  "invalid",
  "disabled",
];
const SIGN_INS: McpSignIn[] = [
  "none",
  "signed_in",
  "renewable",
  "expired",
  "fixed",
];

const strings = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];

export function parseServer(raw: unknown): McpServer | null {
  if (!isRecord(raw) || typeof raw.name !== "string") return null;
  const transport = typeof raw.transport === "string" ? raw.transport : "stdio";
  return {
    name: raw.name,
    transport,
    enabled: raw.enabled !== false,
    state: STATES.find((s) => s === raw.state) ?? "failed",
    tools: typeof raw.tools === "number" ? raw.tools : 0,
    signIn: SIGN_INS.find((s) => s === raw.sign_in) ?? "none",
    url: typeof raw.url === "string" ? raw.url : "",
    allowedTools: Array.isArray(raw.allowed_tools)
      ? strings(raw.allowed_tools)
      : null,
    autoApprove: strings(raw.auto_approve),
    toolNames: Array.isArray(raw.tool_names)
      ? raw.tool_names.flatMap((t) =>
          isRecord(t) && typeof t.name === "string"
            ? [{ name: t.name, readOnly: t.read_only === true }]
            : [],
        )
      : [],
    editable:
      raw.editable !== false &&
      (raw.editable === true || transport !== "stdio"),
  };
}

const base = "/yunshu/mcp/servers";
const one = (name: string) => `${base}/${encodeURIComponent(name)}`;

export async function listServers(
  connection: Connection,
  signal?: AbortSignal,
): Promise<McpServer[]> {
  const payload = await adminRequest<unknown>(
    connection,
    "GET",
    base,
    undefined,
    signal,
  );
  if (!isRecord(payload) || !Array.isArray(payload.servers))
    throw new AdminError(404, "", "unsupported");
  return payload.servers.flatMap((s) => {
    const parsed = parseServer(s);
    return parsed ? [parsed] : [];
  });
}

export async function addServer(
  connection: Connection,
  name: string,
  url: string,
  scopes: string[],
): Promise<void> {
  await adminRequest(connection, "POST", base, {
    name,
    config: {
      url,
      ...(scopes.length ? { auth: { type: "oauth", scopes } } : {}),
    },
  });
}

export async function patchServer(
  connection: Connection,
  name: string,
  change: {
    url?: string;
    enabled?: boolean;
    allowed_tools?: string[] | null;
    auto_approve?: string[];
  },
): Promise<void> {
  await adminRequest(connection, "PATCH", one(name), change);
}

export async function removeServer(connection: Connection, name: string) {
  await adminRequest(connection, "DELETE", one(name));
}

export async function reconnectServer(connection: Connection, name: string) {
  await adminRequest(connection, "POST", `${one(name)}/reconnect`);
}

export async function beginSignIn(
  connection: Connection,
  name: string,
): Promise<McpSignInAttempt> {
  const r = await adminRequest<unknown>(
    connection,
    "POST",
    `${one(name)}/login`,
    {},
  );
  if (!isRecord(r) || typeof r.id !== "string" || typeof r.url !== "string")
    throw new AdminError(0, "", "invalid");
  return { id: r.id, url: r.url };
}

export async function signInState(
  connection: Connection,
  name: string,
  id: string,
  signal?: AbortSignal,
): Promise<"waiting" | "completed" | "expired" | "not_waiting"> {
  const r = await adminRequest<unknown>(
    connection,
    "GET",
    `${one(name)}/login/${encodeURIComponent(id)}`,
    undefined,
    signal,
  );
  const state = isRecord(r) ? r.state : undefined;
  return state === "completed" || state === "expired" || state === "not_waiting"
    ? state
    : "waiting";
}

export async function finishSignIn(
  connection: Connection,
  name: string,
  id: string,
  callbackUrl: string,
) {
  await adminRequest(
    connection,
    "POST",
    `${one(name)}/login/${encodeURIComponent(id)}/finish`,
    { callback_url: callbackUrl },
  );
}

export async function cancelSignIn(
  connection: Connection,
  name: string,
  id: string,
) {
  await adminRequest(
    connection,
    "DELETE",
    `${one(name)}/login/${encodeURIComponent(id)}`,
  );
}

export async function signOutServer(connection: Connection, name: string) {
  await adminRequest(connection, "POST", `${one(name)}/logout`);
}

/** Only a web address is ever opened or shown as a link. */
export const isWebAddress = (url: string) => /^https?:\/\//i.test(url);
