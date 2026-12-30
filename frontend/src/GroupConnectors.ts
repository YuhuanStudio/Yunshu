import type { ChatComposerProps } from "@yuhuanowo/yunui/chat";
import type { Connection } from "./api.ts";
import { updateGroup, type Group } from "./group-store.ts";
import { t } from "./i18n/index.ts";
import { useMcpConnectors } from "./use-mcp-connectors.ts";

/**
 * The composer's connector button for a room: the engine's MCP servers, switched on per group.
 * `chosen` is what the members' answers may use.
 */
export function useGroupConnectors(group: Group, connection: Connection) {
  const { connectors } = useMcpConnectors(connection, true);
  const on = group.connectors ?? [];
  const manage = () => {
    location.hash = "#/settings/mcp";
  };
  const items = (connectors?.items ?? []).map((item) => ({
    ...item,
    enabled: item.status === "connected" && on.includes(item.id),
  }));
  const offered: NonNullable<ChatComposerProps["connectors"]> = {
    items,
    onToggle: (id, enabled) =>
      updateGroup(group.id, (g) => ({
        ...g,
        connectors: enabled
          ? [...new Set([...(g.connectors ?? []), id])]
          : (g.connectors ?? []).filter((x) => x !== id),
      })),
    onConnect: manage,
    onManage: manage,
  };
  return {
    connectors: offered,
    chosen: items.filter((i) => i.enabled).map((i) => i.id),
  };
}

export const connectorLabels = () => ({
  connectors: t("groups.connectors.label"),
  connectorsOn: (count: number) => t("groups.connectors.on", { count }),
  connect: t("groups.connectors.connect"),
  reconnect: t("groups.connectors.reconnect"),
  connecting: t("groups.connectors.connecting"),
  manageConnectors: t("groups.connectors.manage"),
});
