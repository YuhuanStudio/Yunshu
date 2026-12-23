import { useEffect, useRef, useState } from "react";
import { Button } from "@yuhuanowo/yunui";
import type { Connection } from "./api.ts";
import { drain } from "./drain.ts";
import { t } from "./i18n/index.ts";

/** Wait for the running answers or stop them, then act. Lives in the dialog: closing it ends the wait. */
export function DrainChoice({
  connection,
  ids,
  running,
  waitLabel,
  interruptLabel,
  idleLabel,
  onReady,
}: {
  connection: Connection;
  ids: readonly string[];
  running: number;
  waitLabel: string;
  interruptLabel: string;
  /** The plain confirm, offered when nothing is running. */
  idleLabel?: string;
  onReady: () => void;
}) {
  const [left, setLeft] = useState<number | null>(null);
  const [failed, setFailed] = useState(false);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  function go(interrupt: boolean) {
    const c = new AbortController();
    controller.current = c;
    setFailed(false);
    setLeft(running);
    drain(connection, ids, interrupt, c.signal, setLeft).then(
      () => !c.signal.aborted && onReady(),
      () => {
        if (c.signal.aborted) return;
        setLeft(null);
        setFailed(true);
      },
    );
  }
  // once a wait has begun the status may show nothing running: the choice must stay to finish it
  if (!running && left == null && idleLabel)
    return <Button onClick={onReady}>{idleLabel}</Button>;
  return (
    <>
      {left != null && (
        <p role="status" className="text-sm" data-testid="drain-waiting">
          {t("models.drain.waiting", { n: left })}
        </p>
      )}
      {failed && (
        <p role="alert" className="text-sm text-error">
          {t("models.drain.failed")}
        </p>
      )}
      <Button
        variant="secondary"
        disabled={left != null}
        onClick={() => go(false)}
      >
        {waitLabel}
      </Button>
      <Button
        variant="destructive"
        disabled={left != null}
        onClick={() => go(true)}
      >
        {interruptLabel}
      </Button>
    </>
  );
}
