import { createElement, useEffect, useState } from "react";
import type { ChatComposerProps } from "@yuhuanowo/yunui/chat";
import type { Connection } from "./api";
import { t } from "./i18n/index.ts";
import type { McpServer } from "./mcp-api";
import ServerIcon from "./ServerIcon";

const KEY = "yunshu.console.playground.mcp";
const read = (): string[] => {
  try {
    const list: unknown = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(list)
      ? list.filter((x): x is string => typeof x === "string")
      : [];
  } catch {
    return [];
  }
};
const write = (list: string[]) => {
  try {
    localStorage.setItem(KEY, JSON.stringify(list));
  } catch {
    /* a per-viewer convenience */
  }
};

/**
 * The MCP servers the composer offers, and the ones switched on. Listing them needs an admin key or this Mac;
 * without one, or with none configured, the composer has no connector button.
 */
export function useMcpConnectors(connection: Connection, active: boolean) {
  const [servers, setServers] = useState<McpServer[]>([]);
  const [on, setOn] = useState<string[]>(read);
  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    // awaited on its own: a `.then` on the import would report a refused list as a chunk that failed to load
    void (async () => {
      const api = await import("./mcp-api");
      let list: McpServer[] = [];
      try {
        list = await api.listServers(connection, controller.signal);
      } catch {
        // no right to list them, or an engine without the route: no connector button
      }
      if (!controller.signal.aborted) setServers(list);
    })();
    return () => controller.abort();
  }, [connection.baseUrl, connection.token, active]);
  const offered = servers.filter((s) => s.enabled);
  const chosen = offered
    .filter((s) => s.state === "connected" && on.includes(s.name))
    .map((s) => s.name);
  const manage = () => {
    location.hash = "#/settings/mcp";
  };
  const connectors: ChatComposerProps["connectors"] = offered.length
    ? {
        items: offered.map((s) => ({
          id: s.name,
          label: s.name,
          icon: createElement(ServerIcon, { server: s, size: 20 }),
          description: t("playground.mcp.tools", { count: s.tools }),
          status:
            s.state === "connected"
              ? "connected"
              : s.state === "connecting"
                ? "connecting"
                : s.state === "failed" || s.state === "invalid"
                  ? "failed"
                  : "disconnected",
          enabled: chosen.includes(s.name),
        })),
        onToggle: (id, enabled) => {
          const next = enabled
            ? [...new Set([...on, id])]
            : on.filter((x) => x !== id);
          setOn(next);
          write(next);
        },
        // signing in and everything else is on the Settings page
        onConnect: manage,
        onManage: manage,
      }
    : undefined;
  return { connectors, chosen };
}
