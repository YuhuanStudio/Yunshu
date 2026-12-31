import { useEffect, useMemo, useState } from "react";
import {
  Card,
  Presence,
  Switch,
  StateMessage,
  Field,
  Badge,
} from "@yuhuanowo/yunui";
import { DataTable } from "@yuhuanowo/yunui/patterns";
import { Bug } from "lucide-react";
import { t, useLocale } from "./i18n/index.ts";
import { ApiError, type Connection } from "./api";
import { requestServerJson } from "./management-api";
import type { Row } from "./RequestTrace";
import {
  anyDiffers,
  compareRequest,
  parseInFlight,
  type DebugInFlight,
} from "./observe-compare";
import { IDBadge } from "@yuhuanowo/yunui/model";
import { tableLabels } from "./data-table-labels";

const KEY = "yunshu.requests.debugData";

function stored(): boolean | null {
  try {
    const v = window.localStorage.getItem(KEY);
    return v === null ? null : v === "1";
  } catch {
    return null;
  }
}

/**
 * Debug data: for each in-flight request, what the engine's /debug/requests says (phase, prefill progress,
 * generated tokens, admit / first-token times) next to what this page displays. On by default when the
 * engine reports observe mode; the lead uses it to supervise instead of trusting either side alone.
 */
/** The comparison marks a missing value with "-" or an empty string. */
const emptyValue = (v: string) => v === "" || v === "-";

export function ObservePanel({
  rows,
  connection,
  observe,
  updatedAt,
}: {
  rows: readonly Row[];
  connection: Connection;
  observe: boolean;
  /** When the page last read /v1/yunshu/status (ms since epoch). */
  updatedAt: number | null;
}) {
  useLocale();
  const [pref, setPref] = useState<boolean | null>(stored),
    open = pref ?? observe;
  const [debug, setDebug] = useState<DebugInFlight[] | null>(null),
    [error, setError] = useState<string | null>(null),
    [sampledAt, setSampledAt] = useState<number | null>(null);
  const toggle = (value: boolean) => {
    setPref(value);
    try {
      window.localStorage.setItem(KEY, value ? "1" : "0");
    } catch {
      /* per-viewer convenience only */
    }
  };
  // Read /debug/requests right after each status update, so the two sides are one moment apart.
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    void (async () => {
      try {
        const body = await requestServerJson(connection, "/debug/requests", {
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        setDebug(parseInFlight(body));
        setSampledAt(Date.now());
        setError(null);
      } catch (e) {
        if (controller.signal.aborted) return;
        setDebug(null);
        setError(
          e instanceof ApiError && e.status === 404
            ? t("requests.debug.off")
            : e instanceof ApiError
              ? `HTTP ${e.status}`
              : t("requests.debug.failed"),
        );
      }
    })();
    return () => controller.abort();
  }, [open, connection.baseUrl, connection.token, updatedAt]);
  const live = useMemo(
    () => rows.filter((r) => r.phase !== "complete"),
    [rows],
  );
  // Nothing to compare: the header says so and the card is that one line.
  const quiet = open && !error && live.length === 0;
  const byId = useMemo(
    () => new Map((debug ?? []).map((d) => [d.request_id, d])),
    [debug],
  );
  const skewS =
    sampledAt != null && updatedAt != null
      ? Math.abs(sampledAt - updatedAt) / 1000
      : 0;
  const labels = {
    phase: t("requests.debug.col.phase"),
    prefill: t("requests.debug.col.prefill"),
    tokens: t("requests.debug.col.tokens"),
    admit: t("requests.debug.col.admit"),
    prefillStart: t("requests.debug.col.prefillStart"),
    first: t("requests.debug.col.first"),
  } as const;
  return (
    <Card data-testid="observe-panel">
      <div className="space-y-3 px-4 py-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <Bug size={16} aria-hidden />
            <h2 className="text-ui font-medium">{t("requests.debug.title")}</h2>
            {observe && (
              <Badge variant="outline" data-testid="observe-badge">
                {t("requests.debug.observe")}
              </Badge>
            )}
            {quiet && (
              <span className="text-xs text-muted-foreground max-sm:sr-only">
                {t("requests.debug.emptyTitle")}
              </span>
            )}
          </div>
          <Field
            layout="check"
            label={t("requests.debug.toggle")}
            className="w-auto"
          >
            <Switch
              checked={open}
              onCheckedChange={toggle}
              data-testid="observe-toggle"
            />
          </Field>
        </div>
        <Presence show={open && !quiet}>
          <p className="mb-2 text-xs text-muted-foreground">
            {t("requests.debug.help")}
          </p>
          {error ? (
            <StateMessage
              size="line"
              status="error"
              role="status"
              title={error}
            />
          ) : (
            <DataTable
              responsive
              label={t("requests.debug.title")}
              labels={tableLabels()}
              columnMenu={false}
              rows={live.map((row) => ({
                id: row.id,
                cells: compareRequest(row, byId.get(row.id), skewS),
              }))}
              rowId={(r) => r.id}
              rowProps={(r) => ({
                "data-testid": "observe-row",
                "data-differs": anyDiffers(r.cells) ? "true" : "false",
              })}
              columns={[
                {
                  id: "id",
                  header: t("requests.debug.col.id"),
                  minWidth: 96,
                  cell: (r) => (
                    <div className="w-0 min-w-full" title={r.id}>
                      <IDBadge text={r.id} truncate />
                    </div>
                  ),
                },
                ...(Object.keys(labels) as (keyof typeof labels)[]).map(
                  (key) => ({
                    id: key,
                    header: labels[key],
                    align: "right" as const,
                    width: "content" as const,
                    hideBelow:
                      key === "phase"
                        ? undefined
                        : key === "tokens"
                          ? 420
                          : 760,
                    cell: (r: { cells: ReturnType<typeof compareRequest> }) => {
                      const c = r.cells.find((x) => x.key === key);
                      if (!c) return null;
                      return (
                        <span
                          data-state={c.state}
                          className={`text-xs ${c.state === "differs" ? "text-destructive" : c.state === "missing" ? "text-muted-foreground" : ""}`}
                          title={`${t("requests.debug.ui")} / ${t("requests.debug.engine")}`}
                        >
                          {emptyValue(c.ui) && emptyValue(c.debug) ? (
                            // nothing on either side: one dash, the console's empty-cell convention
                            <span className="text-muted-foreground">—</span>
                          ) : (
                            <>
                              {emptyValue(c.ui) ? "—" : c.ui}
                              <span className="text-muted-foreground">
                                {" / "}
                                {emptyValue(c.debug) ? "—" : c.debug}
                              </span>
                            </>
                          )}
                        </span>
                      );
                    },
                  }),
                ),
              ]}
            />
          )}
        </Presence>
      </div>
    </Card>
  );
}
