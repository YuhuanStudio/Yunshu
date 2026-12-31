import { useEffect, useRef, useState } from "react";
import { Button } from "@yuhuanowo/yunui";
import { StreamHealth } from "@yuhuanowo/yunui/patterns";
import type { Connection } from "./api";
import { t, useLocale } from "./i18n/index.ts";
import { formatMs } from "./duration";
import {
  IDLE_PROBE,
  probeRealtime,
  type RealtimeProbe,
} from "./realtime-probe";

/**
 * A Realtime connection test run by this browser: open the socket, wait for the engine's first
 * event, close. It measures the path from here to the engine, not the engine's speech latency.
 * Before a test there is one line that says what it does; the numbers appear once they exist.
 */
export function RealtimeHealth({ connection }: { connection: Connection }) {
  useLocale();
  const [probe, setProbe] = useState<RealtimeProbe>(IDLE_PROBE);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);
  const running = probe.state === "connecting" || probe.state === "open",
    ok = probe.firstEventMs != null;
  return (
    <div data-testid="realtime-health">
      <StreamHealth
        title={t("diagnostics.realtime.title")}
        note={t("diagnostics.realtime.note")}
        state={
          probe.state === "idle"
            ? "idle"
            : running
              ? "connecting"
              : ok
                ? "closed"
                : "error"
        }
        stateLabel={
          <span role="status">
            {probe.state === "idle"
              ? t("diagnostics.realtime.idle")
              : running
                ? t("diagnostics.realtime.running")
                : ok
                  ? t("diagnostics.realtime.ok")
                  : t("diagnostics.realtime.failed", {
                      reason: probe.error ?? "",
                    })}
          </span>
        }
        rows={
          ok
            ? [
                {
                  label: t("diagnostics.realtime.open"),
                  value: probe.openMs == null ? null : formatMs(probe.openMs),
                  source: t("diagnostics.realtime.browser"),
                },
                {
                  label: t("diagnostics.realtime.first"),
                  value: formatMs(probe.firstEventMs!),
                  source: t("diagnostics.realtime.browser"),
                },
              ]
            : []
        }
        action={
          <Button
            size="sm"
            variant="secondary"
            disabled={running}
            data-testid="realtime-test"
            onClick={() =>
              void probeRealtime(
                connection,
                (p) => alive.current && setProbe(p),
              )
            }
          >
            {t("diagnostics.realtime.run")}
          </Button>
        }
      />
    </div>
  );
}
