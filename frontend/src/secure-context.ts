/**
 * Browser APIs that exist only in a secure context (HTTPS or localhost).
 *
 * The console is often opened over plain HTTP from another device on the LAN (http://192.168.x.x:8100), where
 * `crypto.randomUUID`, `navigator.clipboard` and `navigator.mediaDevices` are undefined. Calling them there threw
 * inside click handlers and the action silently did nothing (12-14: the Playground send button did nothing on the
 * M3 laptop). Every call site goes through these helpers instead.
 */

/** An RFC 4122 version 4 UUID; `getRandomValues` works in insecure contexts too. */
export function randomId(): string {
  const native = globalThis.crypto?.randomUUID;
  if (typeof native === "function") return native.call(globalThis.crypto);
  const b = globalThis.crypto.getRandomValues(new Uint8Array(16));
  b[6] = (b[6] & 0x0f) | 0x40;
  b[8] = (b[8] & 0x3f) | 0x80;
  const h = Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}

/** Copy text; rejects when nothing was copied, so callers can say so. */
export async function copyText(text: string): Promise<void> {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.appendChild(area);
  area.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } finally {
    area.remove();
  }
  if (!ok) throw new Error("copy failed");
}

/** Recording needs a secure context: over LAN HTTP the browser does not expose the microphone at all. */
export function microphoneAvailable(): boolean {
  return typeof navigator.mediaDevices?.getUserMedia === "function";
}
