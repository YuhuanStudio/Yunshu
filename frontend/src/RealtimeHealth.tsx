import { useEffect, useRef, useState } from "react";
import { Button, StatusIndicator } from "@yuhuanowo/yunui";
import { DetailList, DetailRow } from "@yuhuanowo/yunui/patterns";
import { AudioLines } from "lucide-react";
import type { Connection } from "./api";
import { t, useLocale } from "./i18n/index.ts";
import { formatMs } from "./duration";
import {
  IDLE_PROBE,
  probeRealtime,
  type RealtimeProbe,
} from "./realtime-probe";
import { SectionCard } from "./ui";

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
    <SectionCard
      icon={AudioLines}
      title={t("diagnostics.realtime.title")}
      description={t("diagnostics.realtime.note")}
      bodyClassName={probe.state === "idle" ? "pb-1" : undefined}
      data-testid="realtime-health"
      action={
        <Button
          size="sm"
          variant="secondary"
          disabled={running}
          data-testid="realtime-test"
          onClick={() =>
            void probeRealtime(connection, (p) => alive.current && setProbe(p))
          }
        >
          {t("diagnostics.realtime.run")}
        </Button>
      }
    >
      {probe.state !== "idle" && (
        <div className="space-y-3" role="status">
          <StatusIndicator
            className="text-sm"
            status={running ? "neutral" : ok ? "online" : "busy"}
          >
            {running
              ? t("diagnostics.realtime.running")
              : ok
                ? t("diagnostics.realtime.ok")
                : t("diagnostics.realtime.failed", {
                    reason: probe.error ?? "",
                  })}
          </StatusIndicator>
          {ok && (
            <DetailList className="grid gap-x-8 gap-y-2 sm:grid-cols-2">
              <DetailRow
                label={t("diagnostics.realtime.open")}
                value={probe.openMs == null ? "—" : formatMs(probe.openMs)}
              />
              <DetailRow
                label={t("diagnostics.realtime.first")}
                value={formatMs(probe.firstEventMs!)}
              />
            </DetailList>
          )}
        </div>
      )}
    </SectionCard>
  );
}
