/** Turn the normalized agent event log into what the page draws: turns, each with text, reasoning, tool rows and approvals. */
import type { AgentEvent } from "./api";

export interface DiffLine {
  id: string;
  text: string;
  tone: "add" | "del" | "context";
}
export interface FileDiff {
  id: string;
  file: string;
  additions: number;
  deletions: number;
  lines: DiffLine[];
}
export interface ToolView {
  id: string;
  name: string;
  title: string;
  status: "running" | "done" | "error";
  input?: Record<string, unknown>;
  output?: string;
  diff?: string;
  file?: string;
  media?: MediaItem[];
}
export interface MediaItem {
  kind: "image" | "audio" | "video" | "file" | "link";
  mime: string;
  /** base64; absent when it was not carried (see ``note``). */
  data?: string;
  uri?: string;
  name?: string;
  note?: "too_large" | "outside";
}
export interface ApprovalView {
  id: string;
  kind: "edit" | "shell" | "other";
  title: string;
  detail?: string;
  diff?: string;
  file?: string;
  media?: MediaItem[];
  /** The tool call this approval is for, when the harness says (it folds into that row). */
  tool?: string;
  decision?: "once" | "always" | "reject";
}
export interface Turn {
  id: string;
  user: string;
  /** Files sent with the message, and whether the agent got them inside it or as a link. */
  attached?: {
    name: string;
    sent: "inline" | "link";
    mime?: string;
    /** A picture's own bytes, base64. */
    data?: string;
  }[];
  /** Pictures, sound and links in the reply. */
  media: MediaItem[];
  /** Text parts in the order they arrived. */
  text: string;
  reasoning: string;
  /** The last thing that came was a thought: it may go on. */
  thinking?: boolean;
  tools: ToolView[];
  approvals: ApprovalView[];
  /** Tool and approval rows in the order they first appeared. */
  order: Array<{ kind: "tool" | "approval"; id: string }>;
  usage?: { input?: number; output?: number };
  error?: string;
}
export interface SessionView {
  turns: Turn[];
  state: string;
  error?: string;
  lastSeq: number;
  /** The mode of the last message, from whichever device sent it. */
  mode?: "build" | "plan";
}

export const initialView = (): SessionView => ({
  turns: [],
  state: "starting",
  lastSeq: 0,
});

function current(view: SessionView): Turn {
  let turn = view.turns[view.turns.length - 1];
  if (!turn) {
    turn = emptyTurn("t0", "");
    view.turns.push(turn);
  }
  return turn;
}
const emptyTurn = (id: string, user: string): Turn => ({
  id,
  user,
  text: "",
  media: [],
  reasoning: "",
  tools: [],
  approvals: [],
  order: [],
});

/** Fold one event into the view (returns a new view; turns are copied only where they change). */
export function reduce(view: SessionView, ev: AgentEvent): SessionView {
  if (ev.seq <= view.lastSeq) return view;
  const next: SessionView = {
    ...view,
    turns: view.turns.slice(),
    lastSeq: ev.seq,
  };
  if (ev.type === "user") {
    next.turns.push({
      ...emptyTurn(`t${ev.seq}`, String(ev.text ?? "")),
      attached: ev.attachments as Turn["attached"],
    });
    if (ev.mode === "plan" || ev.mode === "build") next.mode = ev.mode;
    return next;
  }
  if (ev.type === "status") {
    next.state = String(ev.state);
    return next;
  }
  const turn = {
    ...current(next),
    tools: current(next).tools.slice(),
    approvals: current(next).approvals.slice(),
    order: current(next).order.slice(),
  };
  next.turns[next.turns.length - 1] = turn;
  if (ev.type !== "usage") turn.thinking = ev.type === "reasoning";
  switch (ev.type) {
    case "text":
      turn.text += String(ev.delta ?? "");
      break;
    case "media":
      turn.media = [...turn.media, ...((ev.items as MediaItem[]) ?? [])];
      break;
    case "reasoning":
      turn.reasoning += String(ev.delta ?? "");
      break;
    case "tool": {
      const id = String(ev.id);
      const view_: ToolView = {
        id,
        name: String(ev.name ?? ""),
        title: String(ev.title ?? ev.name ?? ""),
        status: (ev.status as ToolView["status"]) ?? "running",
        input: ev.input as Record<string, unknown> | undefined,
        output: ev.output as string | undefined,
        diff: ev.diff as string | undefined,
        file: ev.file as string | undefined,
        media: ev.media as MediaItem[] | undefined,
      };
      const at = turn.tools.findIndex((t) => t.id === id);
      if (at >= 0)
        turn.tools[at] = {
          ...turn.tools[at],
          ...view_,
          diff: view_.diff ?? turn.tools[at].diff,
        };
      else {
        turn.tools.push(view_);
        turn.order.push({ kind: "tool", id });
      }
      break;
    }
    case "approval": {
      const id = String(ev.id);
      if (!turn.approvals.some((a) => a.id === id)) {
        turn.approvals.push({
          id,
          kind: ev.kind as ApprovalView["kind"],
          title: String(ev.title ?? ""),
          detail: ev.detail as string | undefined,
          diff: ev.diff as string | undefined,
          file: ev.file as string | undefined,
          tool: ev.tool as string | undefined,
          media: ev.media as MediaItem[] | undefined,
        });
        turn.order.push({ kind: "approval", id });
      }
      break;
    }
    case "approval_done": {
      const id = String(ev.id);
      turn.approvals = turn.approvals.map((a) =>
        a.id === id
          ? { ...a, decision: ev.decision as ApprovalView["decision"] }
          : a,
      );
      break;
    }
    case "usage":
      turn.usage = {
        input: ev.input as number | undefined,
        output: ev.output as number | undefined,
      };
      break;
    case "error":
      turn.error = String(ev.message ?? "");
      next.error = turn.error;
      break;
  }
  return next;
}

export const replay = (events: readonly AgentEvent[]): SessionView =>
  events.reduce(reduce, initialView());

/** Each file of a unified diff, with headers read only outside its counted hunks. */
export function parseDiffs(diff: string, fallbackFile = ""): FileDiff[] {
  const files: FileDiff[] = [];
  let file: FileDiff | undefined;
  let oldLeft = 0;
  let newLeft = 0;
  const start = (path = fallbackFile) => {
    file = {
      id: `f${files.length}`,
      file: path,
      additions: 0,
      deletions: 0,
      lines: [],
    };
    files.push(file);
    return file;
  };
  diff.split("\n").forEach((raw, i) => {
    const hunk = raw.match(/^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/);
    if (hunk) {
      oldLeft = Number(hunk[2] ?? 1);
      newLeft = Number(hunk[4] ?? 1);
      return;
    }
    if (!oldLeft && !newLeft) {
      if (raw.startsWith("--- ")) {
        const path = raw
          .slice(4)
          .trim()
          .replace(/^[ab]\//, "");
        start(path === "/dev/null" ? fallbackFile : path);
      } else if (raw.startsWith("+++ ")) {
        const name = raw.slice(4).trim();
        const current = file ?? start();
        if (name && name !== "/dev/null")
          current.file = name.replace(/^[ab]\//, "");
      }
      return;
    }
    if (!raw) {
      // an empty line whose space was trimmed away still counts, or the next file's header would be read as a change
      oldLeft = Math.max(0, oldLeft - 1);
      newLeft = Math.max(0, newLeft - 1);
      return;
    }
    if (raw.startsWith("\\")) return;
    const current = file ?? start();
    const tone = raw.startsWith("+")
      ? "add"
      : raw.startsWith("-")
        ? "del"
        : "context";
    if (tone !== "add") oldLeft = Math.max(0, oldLeft - 1);
    if (tone !== "del") newLeft = Math.max(0, newLeft - 1);
    if (tone === "add") current.additions++;
    if (tone === "del") current.deletions++;
    current.lines.push({
      id: `l${i}`,
      text: raw.slice(tone === "context" ? 0 : 1),
      tone,
    });
  });
  return files;
}

/** The first file, for callers reading a single-file diff. */
export function parseDiff(diff: string, fallbackFile = ""): FileDiff {
  return (
    parseDiffs(diff, fallbackFile)[0] ?? {
      id: fallbackFile || "diff",
      file: fallbackFile,
      additions: 0,
      deletions: 0,
      lines: [],
    }
  );
}
