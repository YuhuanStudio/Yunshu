/**
 * A result goes on to another part of the console: what is handed over waits here until the page it is for takes it.
 * Memory only: a reload forgets it, which is what a person expects of a press that has not landed.
 */
import { useEffect, useRef } from "react";

export type Handoff =
  | {
      to: "chat";
      text?: string;
      files?: File[];
      /** A picture to change: the next words go to the picture model with it as the source. */
      edit?: { url: string; name: string };
      /** Start a new conversation for it. */
      fresh?: boolean;
    }
  | { to: "image"; file: File }
  | { to: "transcribe"; file: File }
  | { to: "speech"; text: string }
  | { to: "read"; file: File }
  | { to: "group"; group: string; text?: string; file?: File }
  /** A session the chat sent words to. `stay` keeps the person where they are. */
  | { to: "agent"; session: string; stay?: boolean };

const waiting = new Map<Handoff["to"], Handoff>();
const EVENT = "yunshu-handoff";

const ROUTE: Record<Handoff["to"], (h: Handoff) => string> = {
  chat: () => "#/playground",
  image: () => "#/studio/image",
  transcribe: () => "#/studio/transcribe",
  speech: () => "#/studio/speech",
  read: () => "#/studio/read",
  agent: () => "#/agent",
  group: (h) =>
    `#/groups?action=open&id=${encodeURIComponent((h as { group: string }).group)}`,
};

export function give(h: Handoff) {
  waiting.set(h.to, h);
  const route = ROUTE[h.to](h);
  if (!("stay" in h && h.stay) && location.hash !== route)
    location.hash = route;
  dispatchEvent(new Event(EVENT));
}

/** Take what is handed to this page: on mounting, and whenever something is handed over while it is up. */
export function useHandoff<K extends Handoff["to"]>(
  to: K,
  /** Returns false to leave it for another (a room that is not the one meant). */
  take_: (h: Extract<Handoff, { to: K }>) => unknown,
  /** False while the page cannot take it yet. */
  ready = true,
) {
  const act = useRef(take_);
  act.current = take_;
  useEffect(() => {
    if (!ready) return;
    const read = () => {
      const h = waiting.get(to) as Extract<Handoff, { to: K }> | undefined;
      if (!h) return;
      // taken before it is acted on, so a second listener cannot act on it too
      waiting.delete(to);
      if (act.current(h) === false) waiting.set(to, h);
    };
    read();
    addEventListener(EVENT, read);
    return () => removeEventListener(EVENT, read);
  }, [to, ready]);
}
