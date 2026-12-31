import { useEffect, useRef, useState } from "react";
import { Switch, Field } from "@yuhuanowo/yunui";
import { requestJson, setRequestClass, type Connection } from "../api";
import { t } from "../i18n/index.ts";

const POLL_MS = 2000;

/** Whether the engine holds this request back for other ones right now; false when it does not know the request (yet). */
export const standsStill = async (
  connection: Connection,
  id: string,
): Promise<boolean> => {
  try {
    const row = await requestJson<{ queue_reason?: string }>(
      connection,
      `/requests/${encodeURIComponent(id)}`,
    );
    return row.queue_reason === "background";
  } catch {
    return false;
  }
};

/**
 * "Can wait" for one section's run: chosen before it starts, and it may be changed while it runs. `headers()` gives a new request
 * its id and class; `paused` says that the engine holds it back now.
 */
export function useCanWait(connection: Connection, busy: boolean) {
  const [on, setOn] = useState(false);
  const [paused, setPaused] = useState(false);
  const [error, setError] = useState(false);
  const now = useRef(on);
  const id = useRef<string | null>(null);
  const headers = (): Record<string, string> => {
    id.current = `studio-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
    return {
      "X-Request-Id": id.current,
      ...(now.current ? { "X-Yunshu-Class": "background" } : {}),
    };
  };
  const change = (next: boolean) => {
    setOn(next);
    setError(false);
    now.current = next;
    // before the request is sent (its model still loads) there is nothing to change: it reads the choice when it goes
    if (busy && id.current)
      setRequestClass(
        connection,
        id.current,
        next ? "background" : "interactive",
      ).catch(() => setError(true));
  };
  useEffect(() => {
    if (!busy) id.current = null;
    if (!busy || !on) {
      setPaused(false);
      return;
    }
    let live = true;
    const look = async () => {
      if (!id.current) return;
      const still = await standsStill(connection, id.current);
      if (live) setPaused(still);
    };
    const timer = window.setInterval(() => void look(), POLL_MS);
    return () => {
      live = false;
      window.clearInterval(timer);
    };
  }, [busy, on, connection]);
  return { on, change, paused, error, headers };
}

/** The switch above a section's button. */
export function CanWaitSwitch({
  wait,
}: {
  wait: ReturnType<typeof useCanWait>;
}) {
  return (
    <div data-testid="can-wait">
      <Field
        layout="row"
        label={t("studio.canWait")}
        hint={
          <span className={wait.error ? "text-error" : undefined}>
            {t(wait.error ? "studio.canWaitFailed" : "studio.canWaitHint")}
          </span>
        }
      >
        <Switch checked={wait.on} onCheckedChange={wait.change} />
      </Field>
    </div>
  );
}
