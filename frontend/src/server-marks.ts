import type { Mark } from "./ChosenMark.tsx";
import { localStore } from "./local-store.ts";
import { CONNECTORS } from "./settings/connector-list.ts";

/** The icons a person gave to MCP servers, by the server's name; kept in this browser as a group's are. */
export const serverMarks = localStore<Record<string, Mark>>(
  "yunshu.console.mcp.icons",
  {},
  (v): v is Record<string, Mark> =>
    !!v &&
    typeof v === "object" &&
    !Array.isArray(v) &&
    Object.values(v).every((m) => !!m && typeof m === "object"),
);
export const markServer = (name: string, change: Partial<Mark>) =>
  serverMarks.set((all) => {
    const { [name]: now, ...rest } = all;
    const next = { ...now, ...change };
    return next.icon || next.picture ? { ...rest, [name]: next } : rest;
  });

/** The service a server's address belongs to, of those YunUI carries a mark for. */
const NO_MARK = new Set(["atlassian", "canva", "supabase"]);
export const serviceOf = (url: string) =>
  CONNECTORS.find(
    ([id, , , part]) => !NO_MARK.has(id) && url.toLowerCase().includes(part),
  )?.[0];

/** The public site behind a server's address (its icon is the server's); null for this machine and for bare addresses. */
export function siteOf(url: string): string | null {
  try {
    const host = new URL(url).hostname.toLowerCase();
    if (!host.includes(".") || /^[\d.]+$/.test(host) || host.includes(":"))
      return null;
    if (/\.(local|lan|internal|localhost|home\.arpa)$/.test(host)) return null;
    return host.replace(/^(mcp|api|www)\./, "").includes(".")
      ? host.replace(/^(mcp|api|www)\./, "")
      : host;
  } catch {
    return null;
  }
}
