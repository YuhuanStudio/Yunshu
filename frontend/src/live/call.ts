/** The one live conversation of the console: what asked for it, and how to bring it back. No React. */
import type { LiveResult } from "./LiveCall";

export interface CallRequest {
  /** The page it was started on: it hangs up when that is left, unless it was made small. */
  page: string;
  /** The model already chosen where the button was pressed. */
  prefer?: string;
  system?: string;
  context?: readonly { role: "user" | "assistant"; text: string }[];
  onClose: (result: LiveResult) => void;
}

let now: CallRequest | null = null;
let expand: (() => void) | null = null;
const listeners = new Set<() => void>();
export const subscribe = (cb: () => void) => {
  listeners.add(cb);
  return () => void listeners.delete(cb);
};
export const currentCall = () => now;
const set = (next: CallRequest | null) => {
  now = next;
  listeners.forEach((l) => l());
};

/** One call at a time: a second press brings the running one back. */
export function startCall(request: CallRequest) {
  if (now) expand?.();
  else set(request);
}
export function endCall(result: LiveResult) {
  const was = now;
  set(null);
  was?.onClose(result);
}
export function registerCall(show: () => void) {
  expand = show;
  return () => {
    if (expand === show) expand = null;
  };
}
