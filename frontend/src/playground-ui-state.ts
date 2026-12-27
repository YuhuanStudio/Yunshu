import type { Dialect } from "./stream";

export const DIALECT_LABEL: Record<Dialect, string> = {
  chat: "Chat Completions",
  responses: "Responses",
  messages: "Anthropic Messages",
};

/** Seconds the undo strip stays after clearing a conversation. */
export const UNDO_WINDOW_MS = 8000;
