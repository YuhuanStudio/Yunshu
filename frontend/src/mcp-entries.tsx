import type { AgentTimelineEntry } from "@yuhuanowo/yunui/ai";
import { Film, Image } from "lucide-react";
import { t } from "./i18n/index.ts";
import { mediaLinks, type McpEvent } from "./mcp-events.ts";

/** A call as the reply keeps it: where in the answer it happened, and (Responses) the answer given to it. */
export interface McpCall extends McpEvent {
  offset: { reasoning: number; content: number };
  decision?: boolean;
}

const pretty = (json: string | undefined) => {
  if (!json || json === "{}") return undefined;
  try {
    return JSON.stringify(JSON.parse(json), null, 2);
  } catch {
    return json;
  }
};

/** A result's text, and a link for every picture or video address in it (the console loads none of them itself). */
function Result({ output }: { output: string }) {
  const media = mediaLinks(output);
  return (
    <div className="min-w-0 space-y-2">
      <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-words font-mono text-xs">
        {output}
      </pre>
      {media.length > 0 && (
        <ul className="space-y-1" data-testid="mcp-media">
          {media.map((m) => (
            <li key={m.url} className="flex min-w-0 items-center gap-1.5">
              {m.kind === "video" ? (
                <Film size={14} aria-hidden="true" />
              ) : (
                <Image size={14} aria-hidden="true" />
              )}
              <a
                href={m.url}
                target="_blank"
                rel="noopener noreferrer"
                className="truncate text-xs underline"
              >
                {m.kind === "video"
                  ? t("playground.mcp.video")
                  : t("playground.mcp.picture")}{" "}
                {m.url}
              </a>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** One row of the reply's timeline: the tool, what it was asked, what it answered, or the question whether it may. */
export function mcpEntry(call: McpCall): AgentTimelineEntry {
  const args = pretty(call.args);
  const approval = call.type === "approval";
  const denied = call.decision === false;
  return {
    kind: "tool",
    id: call.id,
    verb: call.server ?? "MCP",
    summary: call.name ?? "",
    icon: "terminal",
    status: approval
      ? call.decision === undefined
        ? "waiting"
        : denied
          ? "cancelled"
          : "done"
      : call.status === "failed"
        ? "error"
        : call.status === "running"
          ? "running"
          : "done",
    ...(approval
      ? {
          approval: {
            id: call.id,
            message: t("playground.mcp.approveHint"),
            argsText: args,
            allowLabel: t("playground.mcp.allow"),
            denyLabel: t("playground.mcp.deny"),
            ...(call.decision === undefined
              ? {}
              : {
                  decision: call.decision
                    ? ("approved" as const)
                    : ("rejected" as const),
                }),
          },
          defaultOpen: call.decision === undefined,
        }
      : {
          ...(args ? { command: args } : {}),
          ...(call.output
            ? { outputContent: <Result output={call.output} /> }
            : {}),
        }),
  } as AgentTimelineEntry;
}
