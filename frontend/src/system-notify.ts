import { chatPrefs } from "./chat-prefs.ts";
import { t } from "./i18n/index.ts";

export type NotifyRefusal = "unsupported" | "insecure" | "denied";

/** Ask the browser, only when the person turns the switch on. `null` means it may notify. */
export async function askNotifyPermission(): Promise<NotifyRefusal | null> {
  if (typeof Notification === "undefined") return "unsupported";
  if (globalThis.isSecureContext === false) return "insecure";
  if (Notification.permission === "granted") return null;
  try {
    return (await Notification.requestPermission()) === "granted"
      ? null
      : "denied";
  } catch {
    return "denied";
  }
}

export const mayNotify = () =>
  typeof Notification !== "undefined" && Notification.permission === "granted";

/** Say that something waits, when the page is not on screen. The text never carries what was written. */
export function systemNotify(kind: "reply" | "approval"): void {
  if (!chatPrefs.get().notify || !mayNotify()) return;
  if (document.visibilityState === "visible") return;
  try {
    const n = new Notification(t("shell.brand.name"), {
      body:
        kind === "reply" ? t("work.notify.reply") : t("work.notify.approval"),
      tag: `yunshu-${kind}`,
    });
    n.onclick = () => {
      window.focus();
      n.close();
    };
  } catch {
    /* some browsers only notify through a service worker: nothing is said */
  }
}
