import { useSyncExternalStore } from "react";
import { localStore } from "./local-store.ts";

const isWords = (v: unknown): v is Record<string, string> =>
  !!v &&
  typeof v === "object" &&
  !Array.isArray(v) &&
  Object.values(v).every((x) => typeof x === "string");

/** What was typed and not sent, per conversation; `NEW_CHAT` is the one that has no message yet. */
export const NEW_CHAT = "new";
const MAX_DRAFTS = 40;
const drafts = localStore<Record<string, string>>(
  "yunshu.console.drafts",
  {},
  isWords,
);
export const readDraft = (chat: string) => drafts.get()[chat] ?? "";
export function writeDraft(chat: string, text: string) {
  if (readDraft(chat) === text) return;
  drafts.set((all) => {
    const { [chat]: _, ...rest } = all;
    if (!text.trim()) return rest;
    // the newest is last; the oldest go first
    return Object.fromEntries([
      ...Object.entries(rest).slice(1 - MAX_DRAFTS),
      [chat, text],
    ]);
  });
}

/** Which project a conversation belongs to: conversation id to project id. */
export const chatProjects = localStore<Record<string, string>>(
  "yunshu.console.chat.projects",
  {},
  isWords,
);
export const setChatProject = (chat: string, project: string | null) =>
  chatProjects.set(({ [chat]: _, ...rest }) =>
    project ? { ...rest, [chat]: project } : rest,
  );

export const partOfDay = (hour: number) =>
  hour < 5
    ? "night"
    : hour < 12
      ? "morning"
      : hour < 18
        ? "afternoon"
        : "evening";

/** The conversations by name, for what stands outside the chat page (the sidebar's projects, a project's card). */
export interface ChatName {
  id: string;
  title: string;
  at: number;
  pinned?: boolean;
}
let names: readonly ChatName[] = [];
const readers = new Set<() => void>();
export const chatNames = {
  get: () => names,
  set(next: readonly ChatName[]) {
    if (
      next.length === names.length &&
      next.every(
        (c, i) =>
          c.id === names[i].id &&
          c.title === names[i].title &&
          c.at === names[i].at &&
          !!c.pinned === !!names[i].pinned,
      )
    )
      return;
    names = next.map(({ id, title, at, pinned }) => ({
      id,
      title,
      at,
      pinned,
    }));
    readers.forEach((fn) => fn());
  },
  subscribe(fn: () => void) {
    readers.add(fn);
    return () => void readers.delete(fn);
  },
};
export const useChatNames = () =>
  useSyncExternalStore(chatNames.subscribe, chatNames.get);

/** A value the parts of the page share while it is open. */
function shared<T>(value: T) {
  const watchers = new Set<() => void>();
  return {
    get: () => value,
    set(next: T) {
      if (next === value) return;
      value = next;
      watchers.forEach((fn) => fn());
    },
    subscribe(fn: () => void) {
      watchers.add(fn);
      return () => void watchers.delete(fn);
    },
  };
}
/** Choosing several conversations in the sidebar: the ids ticked, or null when not choosing. */
const chosen = shared<ReadonlySet<string> | null>(null);
export const chooseChats = chosen.set;
export const useChosenChats = () =>
  useSyncExternalStore(chosen.subscribe, chosen.get);
/** The conversation a reply is being written in. */
const running = shared<string | null>(null);
export const showRunningChat = running.set;
export const useRunningChat = () =>
  useSyncExternalStore(running.subscribe, running.get);

/** What can be done with a conversation. The chat page, which holds them, gives it; until it has been open there is none. */
export interface ChatActions {
  open: (id: string) => void;
  rename: (id: string, title: string) => void;
  pin: (id: string, pinned: boolean) => void;
  remove: (ids: string[]) => void;
  branch: (id: string) => void;
  export: (id: string, format: "md" | "json") => void;
  saveNote: (id: string) => void;
}
const actions = shared<ChatActions | null>(null);
export const giveChatActions = actions.set;
export const useChatActions = () =>
  useSyncExternalStore(actions.subscribe, actions.get);

export type Span = "today" | "week" | "older";
/** Newest first, in three runs: today, the seven days before now, older. Empty runs are left out. */
export function datedChats<T extends { at: number }>(
  all: readonly T[],
  now = Date.now(),
): { span: Span; rows: T[] }[] {
  const midnight = new Date(now).setHours(0, 0, 0, 0);
  const spanOf = (at: number): Span =>
    at >= midnight ? "today" : now - at < 7 * 86_400_000 ? "week" : "older";
  const sorted = [...all].sort((a, b) => b.at - a.at);
  return (["today", "week", "older"] as const)
    .map((span) => ({
      span,
      rows: sorted.filter((x) => spanOf(x.at) === span),
    }))
    .filter((g) => g.rows.length);
}
/** The conversation on screen, for its row in the sidebar. */
const openChat = shared<string | null>(null);
export const showOpenChat = openChat.set;
export const useOpenChat = () =>
  useSyncExternalStore(openChat.subscribe, openChat.get);

/** What the open conversation has used, for the inspector. */
export interface ChatUsage {
  used: number;
  limit?: number;
  segments: { id: string; label: string; tokens: number }[];
  rows: { label: string; value: string }[];
}
const usage = shared<ChatUsage | null>(null);
export const showChatUsage = usage.set;
export const useChatUsage = () =>
  useSyncExternalStore(usage.subscribe, usage.get);
