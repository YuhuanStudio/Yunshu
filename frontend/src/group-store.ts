import type { YunUIPalette } from "@yuhuanowo/yunui";
import { localStore } from "./local-store.ts";
import type { McpCall } from "./mcp-entries";

export interface GroupMember {
  id: string;
  name: string;
  role: string;
  /** A model id; "" is whichever model the engine has loaded. */
  model: string;
  color: YunUIPalette;
  notes: string;
  /** Absent is a member that talks; "image" one that draws. */
  kind?: "chat" | "image";
  /** What it may do to the work folder; absent is read only. */
  permission?: "writer" | "reviewer";
}
export interface GroupMessage {
  id: string;
  at: number;
  text: string;
  /** Members named with "@". */
  to: string[];
  /** The member who said it; absent is you. */
  from?: string;
  /** The model that answered, its thinking, the tools it used and the engine's own figures. */
  model?: string;
  reasoning?: string;
  thinkMs?: number;
  tools?: McpCall[];
  stats?: {
    tokens?: number;
    promptTokens?: number;
    ttftMs?: number;
    latencyMs: number;
  };
  /** An answer that is not whole. */
  cut?: "stopped" | "failed";
  /** Work passing from one member to another, shown as its own row. */
  handoff?: { from: string; to: string };
}
export interface Group {
  id: string;
  name: string;
  about: string;
  folder: string;
  answers: "auto" | "lead" | "all";
  approval: "risky" | "always" | "auto";
  /** "needed" is when you turn it on; "always" keeps every message going. */
  keep: "needed" | "always" | "off";
  /** The limits of a kept-on run, in dollars and hours. */
  keepCost?: number;
  keepHours?: number;
  members: GroupMember[];
  lead: string;
  messages: GroupMessage[];
  createdAt: number;
  /** The most one message may cost, in dollars; 0 is no limit. A preference until runs exist. */
  cap?: number;
  /** A chosen picture, as a small data URL. */
  picture?: string;
  /** A chosen mark; without one the group wears its members'. */
  icon?: string;
  color?: YunUIPalette;
  /** MCP servers switched on for this room. */
  connectors?: string[];
}
export const SPEND_CAPS: readonly number[] = [1, 2, 5, 10, 20, 0];
export const DEFAULT_CAP = 5;
export const KEEP_COSTS: readonly number[] = [5, 10, 20, 50];
export const KEEP_HOURS: readonly number[] = [6, 12, 24, 72, 168];

export const MEMBER_COLORS: readonly YunUIPalette[] = [
  "blue",
  "green",
  "pink",
  "violet",
  "orange",
  "teal",
  "red",
  "amber",
];

const isRecord = (v: unknown): v is Record<string, unknown> =>
  !!v && typeof v === "object";
const isGroup = (v: unknown) =>
  isRecord(v) &&
  typeof v.id === "string" &&
  typeof v.name === "string" &&
  Array.isArray(v.members) &&
  v.members.every((m) => isRecord(m) && typeof m.id === "string") &&
  Array.isArray(v.messages);

export const groupStore = localStore<Group[]>(
  "yunshu.console.groups",
  [],
  (v): v is Group[] => Array.isArray(v) && v.every(isGroup),
);

// randomUUID needs a secure context, and the console is often opened over plain http on a LAN.
export const newId = () =>
  Date.now().toString(36) + Math.random().toString(36).slice(2, 8);

/** The next colour nobody in the room has yet. */
export const freeColor = (members: readonly GroupMember[]): YunUIPalette =>
  MEMBER_COLORS.find((c) => !members.some((m) => m.color === c)) ??
  MEMBER_COLORS[members.length % MEMBER_COLORS.length]!;

export const updateGroup = (id: string, change: (g: Group) => Group) =>
  groupStore.set((all) => all.map((g) => (g.id === id ? change(g) : g)));

/** The role to say beside a name: nothing when it only says the name again. */
export const roleOf = (m: Pick<GroupMember, "name" | "role">) =>
  m.role === m.name ? "" : m.role;

/** The same on a line of its own, where a member without one is told so. */
export const roleLine = (
  m: Pick<GroupMember, "name" | "role">,
  none: string,
) => (m.role ? roleOf(m) : none);

/** A room with members always has exactly one lead. */
const withLead = (g: Group): Group =>
  g.members.some((m) => m.id === g.lead)
    ? g
    : { ...g, lead: g.members[0]?.id ?? "" };

export const saveMember = (g: Group, member: GroupMember, lead: boolean) =>
  withLead({
    ...g,
    members: g.members.some((m) => m.id === member.id)
      ? g.members.map((m) => (m.id === member.id ? member : m))
      : [...g.members, member],
    lead: lead ? member.id : g.lead,
  });

export const removeMember = (g: Group, id: string) =>
  withLead({ ...g, members: g.members.filter((m) => m.id !== id) });

/** The last thing that happened in a room: what the list sorts and dates by. */
export const touchedAt = (g: Group) => g.messages.at(-1)?.at ?? g.createdAt;
