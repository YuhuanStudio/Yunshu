/** What the conversation's facts look like on the orb, and how much of a long caption is given to it. */
import { callState, type OrbState } from "@yuhuanowo/yunui/voice";
import type { LiveSnapshot } from "./live-session.ts";
import type { Task } from "./task-bus.ts";

/**
 * The one state to show. The microphone, the playback and the model's activity are separate facts of the session;
 * work going on in the background shows while nobody talks, and hearing somebody always comes first.
 */
export function orbStateOf(
  now: LiveSnapshot,
  tasks: readonly Task[],
  reconnecting: boolean,
): OrbState {
  const running = tasks.find((x) => x.state === "running");
  return callState({
    connection: reconnecting
      ? "lost"
      : now.problem
        ? "failed"
        : now.state === "ended"
          ? "closed"
          : now.startedAt === null
            ? "connecting"
            : "open",
    muted: now.muted,
    userSpeaking: now.hearing,
    agentSpeaking: now.playing,
    waiting: tasks.some((x) => x.state === "waiting"),
    busy:
      now.activity === "tool"
        ? "working"
        : now.activity === "thinking"
          ? "thinking"
          : running && !now.muted && !now.idle
            ? running.kind === "search"
              ? "searching"
              : "working"
            : false,
    resting: now.idle,
  });
}

// a full-width letter takes the room of two
const wide = (c: string) => (c.codePointAt(0)! >= 0x2e80 ? 2 : 1);

/**
 * The end of a long caption, from the start of a sentence or a word where there is one: captions follow what is being
 * said, and all of it is in the transcript. `room` is in Latin letters.
 */
export function captionTail(text: string, room: number): string {
  const letters = [...text];
  let used = 0;
  let from = letters.length;
  while (from > 0 && used + wide(letters[from - 1]) <= room)
    used += wide(letters[--from]);
  if (from === 0) return text;
  const tail = letters.slice(from).join("");
  // the first break in the earlier half, so that most of the room is still used
  const head = tail.slice(0, Math.floor(tail.length / 2));
  const at = /[。！？!?；;]\s*|\.\s+/.exec(head) ?? /[，、,]\s*|\s+/.exec(head);
  return `…${at ? tail.slice(at.index + at[0].length) : tail}`;
}
