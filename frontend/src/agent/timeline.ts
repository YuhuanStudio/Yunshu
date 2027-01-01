import type {
  AgentTimelineEntry,
  AgentTimelineFileChange,
  AgentTimelineToolApproval,
} from "@yuhuanowo/yunui/ai";
import type { ReactNode } from "react";
import { t, tr } from "../i18n/index.ts";
import {
  parseDiffs,
  type ApprovalView,
  type ToolView,
  type Turn,
} from "./view.ts";

const ICONS: Record<string, "terminal" | "read" | "write" | "search" | "tool"> =
  {
    bash: "terminal",
    read: "read",
    write: "write",
    edit: "write",
    grep: "search",
    glob: "search",
    find: "search",
    ls: "read",
  };

/** The verb of a tool row, in the console's words (the harness's own tool names differ). */
export function verb(name: string): string {
  const key = [
    "edit",
    "write",
    "bash",
    "read",
    "grep",
    "glob",
    "find",
    "ls",
  ].includes(name)
    ? name
    : "other";
  const id = `agent.verb.${key}`;
  // i18n-keys: agent.verb.
  return tr(id);
}

function files(
  tool: ToolView,
  project?: string,
): AgentTimelineFileChange[] | undefined {
  if (!tool.diff) return undefined;
  return parseDiffs(tool.diff, tool.file ?? "").map((d) => ({
    id: `${tool.id}-${d.id}`,
    file: relPath(d.file, project),
    additions: d.additions,
    deletions: d.deletions,
    lines: d.lines,
  }));
}

/** The changed lines of a unified diff, without the harness's headers and absolute paths. */
function diffText(diff: string, project?: string): string {
  const files = parseDiffs(diff);
  return files
    .map((file) =>
      [
        ...(files.length > 1 ? [relPath(file.file, project)] : []),
        ...file.lines.map(
          (l) =>
            `${l.tone === "add" ? "+" : l.tone === "del" ? "-" : " "} ${l.text}`,
        ),
      ].join("\n"),
    )
    .join("\n\n");
}

/** A path relative to the project; one outside it keeps its last two parts. */
export function relPath(path: string, project?: string): string {
  const root = project?.replace(/\/+$/, "");
  if (root && path.startsWith(`${root}/`)) return path.slice(root.length + 1);
  return path.includes("/") ? path.split("/").slice(-2).join("/") : path;
}

function toolEntry(
  tool: ToolView,
  approval: ApprovalView | undefined,
  project?: string,
  content?: ReactNode,
  locked?: boolean,
): AgentTimelineEntry {
  const command =
    tool.name === "bash" ? String(tool.input?.command ?? "") : undefined;
  return {
    kind: "tool",
    id: `tool-${tool.id}`,
    verb: verb(tool.name),
    summary: command || (tool.file ? relPath(tool.file, project) : tool.title),
    status: tool.status,
    icon: ICONS[tool.name] ?? "tool",
    command: command || undefined,
    output: tool.output,
    files: files(tool, project),
    approval: approval
      ? approvalOf(approval, content, locked, project)
      : undefined,
  };
}

/** What the row's approval needs: the changed lines or the command, and the labels. "Always" covers file edits only. */
function approvalOf(
  a: ApprovalView,
  content?: ReactNode,
  locked?: boolean,
  project?: string,
): AgentTimelineToolApproval {
  const decided = a.decision;
  return {
    content,
    id: a.id,
    disabled: locked,
    argsText: a.diff
      ? diffText(a.diff, project)
      : a.kind === "shell"
        ? undefined
        : a.detail,
    allowLabel: t("agent.approval.allow"),
    denyLabel: t("agent.approval.deny"),
    alwaysLabel: a.kind === "edit" ? t("agent.approval.allowEdits") : undefined,
    decision: decided
      ? decided === "reject"
        ? "rejected"
        : "approved"
      : undefined,
    decidedLabel: decided
      ? t(
          decided === "reject"
            ? "agent.approval.denied"
            : decided === "always"
              ? "agent.approval.allowedEdits"
              : "agent.approval.allowed",
        )
      : undefined,
  };
}

function approvalEntry(
  a: ApprovalView,
  project?: string,
  content?: ReactNode,
  locked?: boolean,
): AgentTimelineEntry {
  const decided = a.decision;
  const title =
    a.kind === "edit" && a.file
      ? `${t("agent.verb.edit")} ${relPath(a.file, project)}`
      : a.title;
  return {
    kind: "approval",
    content,
    id: a.id,
    disabled: locked,
    title,
    verb:
      a.kind === "shell"
        ? t("agent.approval.shell")
        : a.kind === "edit"
          ? t("agent.approval.edit")
          : t("agent.approval.other"),
    argsText: a.diff ? diffText(a.diff, project) : a.detail,
    allowLabel: t("agent.approval.allow"),
    denyLabel: t("agent.approval.deny"),
    alwaysLabel: a.kind === "edit" ? t("agent.approval.allowEdits") : undefined,
    decision: decided
      ? decided === "reject"
        ? "rejected"
        : "approved"
      : undefined,
    decidedLabel: decided
      ? t(
          decided === "reject"
            ? "agent.approval.denied"
            : decided === "always"
              ? "agent.approval.allowedEdits"
              : "agent.approval.allowed",
        )
      : undefined,
  };
}

/** The timeline rows of one turn in the order they appeared. An approval for a known tool call folds into that call's row;
 *  one the harness did not tie to a call stays a block of its own. */
export function timelineEntries(
  turn: Turn,
  project?: string,
  /** What an approval shows besides text, by approval id. */
  content: ReadonlyMap<string, ReactNode> = new Map(),
  /** The request is shown and cannot be answered here. */
  locked = false,
): AgentTimelineEntry[] {
  const toolIds = new Set(turn.tools.map((x) => x.id));
  const byTool = new Map(
    turn.approvals
      .filter((a) => a.tool && toolIds.has(a.tool))
      .map((a) => [a.tool as string, a]),
  );
  return turn.order.flatMap((o) => {
    if (o.kind === "tool") {
      const tool = turn.tools.find((x) => x.id === o.id);
      const asked = tool && byTool.get(tool.id);
      return tool
        ? [
            toolEntry(
              tool,
              asked,
              project,
              content.get(asked?.id ?? ""),
              locked,
            ),
          ]
        : [];
    }
    const a = turn.approvals.find((x) => x.id === o.id);
    return a && !(a.tool && toolIds.has(a.tool))
      ? [approvalEntry(a, project, content.get(a.id), locked)]
      : [];
  });
}
