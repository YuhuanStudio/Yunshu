/** The MCP tool calls of a reply, as each API reports them (docs/guides/MCP.md, "Use MCP tools in a conversation"). */

export interface McpEvent {
  /** A tool call, or (Responses) a call that waits for the person's answer. */
  type: "call" | "approval";
  id: string;
  server?: string;
  name?: string;
  /** The call's input, as JSON text. */
  args?: string;
  status?: "running" | "done" | "failed";
  /** What the tool answered, as text. */
  output?: string;
}

const obj = (v: unknown): Record<string, unknown> | undefined =>
  v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : undefined;
const str = (v: unknown) => (typeof v === "string" ? v : undefined);
const text = (v: unknown): string | undefined =>
  v == null
    ? undefined
    : typeof v === "string"
      ? v
      : JSON.stringify(v, null, 2);

/** The text blocks of a tool result, and the address of every block that has one. */
export function contentText(content: unknown): string {
  if (!Array.isArray(content)) return text(content) ?? "";
  return content
    .map((block) => {
      const b = obj(block);
      return str(b?.text) ?? str(b?.uri) ?? str(b?.url) ?? "";
    })
    .filter(Boolean)
    .join("\n");
}

/** A Responses (and Chat `x_yunshu.mcp`) item: `mcp_call` or `mcp_approval_request`. */
export function mcpItemEvent(item: unknown): McpEvent | undefined {
  const it = obj(item);
  const id = str(it?.id);
  if (!it || !id) return;
  const common = {
    id,
    server: str(it.server_label),
    name: str(it.name),
    args: text(it.arguments),
  };
  if (it.type === "mcp_approval_request")
    return { type: "approval", ...common };
  if (it.type !== "mcp_call") return;
  const failed = it.error != null || it.status === "failed";
  const output =
    text(it.error) ??
    (it.output != null ? text(it.output) : undefined) ??
    (it.content != null ? contentText(it.content) : undefined);
  return {
    type: "call",
    ...common,
    status: failed
      ? "failed"
      : it.status === "in_progress" || (output === undefined && !it.status)
        ? "running"
        : "done",
    output,
  };
}

/** One event replaces or completes the earlier one with the same id. */
export function mergeMcp(
  list: readonly McpEvent[] | undefined,
  next: McpEvent,
): McpEvent[] {
  const all = [...(list ?? [])];
  const at = all.findIndex((e) => e.id === next.id);
  if (at < 0) all.push(next);
  else {
    const defined = Object.fromEntries(
      Object.entries(next).filter(([, v]) => v !== undefined),
    );
    all[at] = { ...all[at], ...defined } as McpEvent;
  }
  return all;
}

const MEDIA = /\.(png|jpe?g|gif|webp|avif|mp4|webm|mov|m4v)(\?|$)/i;
const VIDEO = /\.(mp4|webm|mov|m4v)(\?|$)/i;

/** Web addresses of pictures and videos named in a result, each once, in order. */
export function mediaLinks(
  output: string,
): { url: string; kind: "picture" | "video" }[] {
  const found = output.match(/https?:\/\/[^\s"'<>\\]+/g) ?? [];
  return [...new Set(found.map((u) => u.replace(/[),.\]}]+$/, "")))]
    .filter((u) => MEDIA.test(u))
    .map((url) => ({ url, kind: VIDEO.test(url) ? "video" : "picture" }));
}
