import type { AgentTimelineEntry } from "@yuhuanowo/yunui/ai";
import type { McpCall } from "./mcp-entries";

// The timeline rows of MCP calls are fetched once a server is switched on, not with the chat page.
let draw: ((call: McpCall) => AgentTimelineEntry) | undefined;
export const loadMcpEntries = () =>
  import("./mcp-entries").then((m) => {
    draw = m.mcpEntry;
  });
export const mcpEntries = (calls: readonly McpCall[] | undefined) =>
  draw
    ? (calls ?? []).map((call) => ({ entry: draw!(call), offset: call.offset }))
    : [];
